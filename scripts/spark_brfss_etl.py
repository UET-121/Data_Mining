"""Multi-year BRFSS Gold ETL, audit, and unsupervised discovery (Spark OR pure-Python fallback).

Supports three backend modes via ``--backend``:
- ``auto`` (default): uses PySpark when Java + PySpark are available (or when ``hdfs://`` URIs
  are passed), and falls back cleanly to the pure-Python backend on machines without Spark/Java.
- ``python``: pure Python (``pandas``, ``pyarrow``, ``scikit-learn``, ``numpy``) — zero Java,
  Spark, or Hadoop required. Works identically on Windows/macOS/Linux for local Parquet files.
- ``spark``: requires Apache Spark + Java (supports both ``local[*]`` and ``hdfs://...``).

Examples::

    # Pure Python (no Spark/Java needed)
    uv run python scripts/spark_brfss_etl.py --backend python

    # Auto-detect (Spark if available, else pure Python)
    uv run python scripts/spark_brfss_etl.py

    # Spark local[*] via spark-submit
    SPARK_LOCAL_IP=127.0.0.1 \\
    PYSPARK_PYTHON=.venv/bin/python \\
    PYSPARK_DRIVER_PYTHON=.venv/bin/python \\
    spark-submit --master "local[*]" --driver-memory 8g scripts/spark_brfss_etl.py

    # Spark + HDFS
    spark-submit --master "local[*]" --driver-memory 8g scripts/spark_brfss_etl.py \\
      --backend spark \\
      --input-dir hdfs://localhost:9000/data/brfss/bronze \\
      --output-dir hdfs://localhost:9000/data/brfss/gold
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from data_mining.brfss_raw import (
    CORE_21_COLS,
    EXTENDED_DEFAULT_YEARS,
    HARMONIZED_FEATURE_COLS,
    OVERLAP_TRACK_YEARS,
    PSI_FEATURES,
    UNIVERSAL_KMEANS_COLS,
    _compute_psi_from_counts,
    assert_no_denylist_columns,
    run_python_gold_etl,
)
from data_mining.config import (
    DATA_PROCESSED_DIR,
    RANDOM_STATE,
    REPORTS_DIR,
    TARGET_COL,
)
from data_mining.paths import to_repo_relative


def normalize_spark_uri(path_or_uri: str) -> str:
    """Preserve explicit URIs (hdfs://, file://, s3a://, gs://); convert local paths to file://."""
    stripped = path_or_uri.strip()
    if stripped.startswith(("hdfs://", "file://", "s3a://", "gs://")):
        return stripped.rstrip("/")
    return Path(stripped).resolve().as_uri().rstrip("/")


def join_spark_uri(base_uri: str, child: str) -> str:
    """Join a normalized Spark URI with a child path segment."""
    return f"{base_uri.rstrip('/')}/{child.lstrip('/')}"


def _spark_available() -> bool:
    has_pyspark = importlib.util.find_spec("pyspark") is not None
    has_java = bool(shutil.which("java") or os.environ.get("JAVA_HOME"))
    return has_pyspark and has_java


def _run_spark_backend(args: argparse.Namespace) -> int:
    # Lazy PySpark imports so `--backend python` never requires pyspark/Java/Hadoop.
    from pyspark.ml import Pipeline
    from pyspark.ml.clustering import KMeans
    from pyspark.ml.feature import Imputer, StandardScaler, VectorAssembler
    from pyspark.ml.fpm import FPGrowth
    from pyspark.sql import DataFrame, SparkSession
    from pyspark.sql import functions as F

    def _build_spark_session(
        master: str, driver_memory: str, shuffle_partitions: int
    ) -> SparkSession:
        spark = (
            SparkSession.builder.appName("BRFSS-MultiYear-ETL-MLlib")
            .master(master)
            .config("spark.driver.host", "127.0.0.1")
            .config("spark.driver.bindAddress", "127.0.0.1")
            .config("spark.driver.memory", driver_memory)
            .config("spark.sql.shuffle.partitions", str(shuffle_partitions))
            .config("spark.sql.parquet.compression.codec", "zstd")
            .config("spark.ui.enabled", "false")
            .getOrCreate()
        )
        spark.sparkContext.setLogLevel("WARN")
        return spark

    def _compute_temporal_psi(df: DataFrame, years: Sequence[int]) -> pd.DataFrame:
        if 2023 not in years:
            return pd.DataFrame()
        pairs = [(b, 2023) for b in (2011, 2017) if b in years]
        if not pairs:
            return pd.DataFrame()

        bmi_bin = (
            F.when(F.col("BMI").isNull(), F.lit("MISSING"))
            .when(F.col("BMI") < 18.5, F.lit("under"))
            .when(F.col("BMI") < 25.0, F.lit("normal"))
            .when(F.col("BMI") < 30.0, F.lit("overweight"))
            .when(F.col("BMI") < 35.0, F.lit("obese_1"))
            .when(F.col("BMI") < 40.0, F.lit("obese_2"))
            .otherwise(F.lit("obese_3"))
        )

        rows: list[dict[str, Any]] = []
        for feat in PSI_FEATURES:
            bucket_expr = (
                bmi_bin
                if feat == "BMI"
                else F.coalesce(F.col(feat).cast("string"), F.lit("MISSING"))
            )
            dist_df = (
                df.select("survey_year", bucket_expr.alias("bucket"))
                .groupBy("survey_year", "bucket")
                .count()
                .toPandas()
            )
            by_year: dict[int, dict[str, float]] = {}
            for y, grp in dist_df.groupby("survey_year"):
                by_year[int(y)] = dict(zip(grp["bucket"].astype(str), grp["count"].astype(float)))

            for base_y, curr_y in pairs:
                psi = _compute_psi_from_counts(by_year.get(base_y, {}), by_year.get(curr_y, {}))
                severity = "low" if psi < 0.1 else ("moderate" if psi < 0.25 else "high")
                rows.append(
                    {
                        "feature": feat,
                        "base_year": base_y,
                        "target_year": curr_y,
                        "psi": round(psi, 6),
                        "shift_severity": severity,
                    }
                )
        return pd.DataFrame(rows)

    def _compute_yearly_class_distribution(df: DataFrame) -> pd.DataFrame:
        agg_df = (
            df.groupBy("survey_year", TARGET_COL)
            .agg(
                F.count("*").alias("n_rows"),
                F.sum(F.coalesce(F.col("survey_weight_norm"), F.lit(0.0))).alias("weighted_rows"),
            )
            .toPandas()
        )
        rows: list[dict[str, Any]] = []
        for year, grp in agg_df.groupby("survey_year"):
            total = float(grp["n_rows"].sum())
            w_total = float(grp["weighted_rows"].sum())
            entry: dict[str, Any] = {"survey_year": int(year), "total_rows": int(total)}
            for c in (0, 1, 2):
                sub = grp[grp[TARGET_COL] == c]
                n_c = float(sub["n_rows"].sum())
                w_c = float(sub["weighted_rows"].sum())
                entry[f"n_class_{c}"] = int(n_c)
                entry[f"pct_class_{c}_unweighted"] = round(100.0 * n_c / total, 4) if total else 0.0
                entry[f"pct_class_{c}_weighted"] = (
                    round(100.0 * w_c / w_total, 4) if w_total else 0.0
                )
            rows.append(entry)
        return pd.DataFrame(rows).sort_values("survey_year").reset_index(drop=True)

    def _compute_yearly_missingness(df: DataFrame) -> pd.DataFrame:
        exprs = [
            F.round(F.avg(F.when(F.col(col).isNull(), 100.0).otherwise(0.0)), 3).alias(col)
            for col in HARMONIZED_FEATURE_COLS
        ]
        return df.groupBy("survey_year").agg(*exprs).orderBy("survey_year").toPandas()

    def _run_spark_kmeans(df: DataFrame, k: int = 6) -> pd.DataFrame:
        work = df.select(*UNIVERSAL_KMEANS_COLS, TARGET_COL)
        imputed_cols = [f"{c}_imp" for c in UNIVERSAL_KMEANS_COLS]
        imputer = Imputer(
            inputCols=UNIVERSAL_KMEANS_COLS, outputCols=imputed_cols, strategy="median"
        )
        assembler = VectorAssembler(inputCols=imputed_cols, outputCol="raw_features")
        scaler = StandardScaler(
            inputCol="raw_features", outputCol="features", withMean=True, withStd=True
        )
        kmeans = KMeans(
            k=k, seed=RANDOM_STATE, maxIter=30, featuresCol="features", predictionCol="cluster_id"
        )
        model = Pipeline(stages=[imputer, assembler, scaler, kmeans]).fit(work)
        clustered = model.transform(work).select(
            "cluster_id", TARGET_COL, "BMI", "Age", "GenHlth", "HighBP", "HighChol"
        )
        prof = (
            clustered.groupBy("cluster_id")
            .agg(
                F.count("*").alias("size"),
                F.round(F.mean("BMI"), 2).alias("mean_BMI"),
                F.round(F.mean("Age"), 2).alias("mean_Age"),
                F.round(F.mean("GenHlth"), 2).alias("mean_GenHlth"),
                F.round(F.mean("HighBP") * 100.0, 2).alias("pct_HighBP"),
                F.round(F.mean("HighChol") * 100.0, 2).alias("pct_HighChol"),
                F.round(F.mean(F.when(F.col(TARGET_COL) == 0, 100.0).otherwise(0.0)), 2).alias(
                    "pct_no_diabetes"
                ),
                F.round(F.mean(F.when(F.col(TARGET_COL) == 1, 100.0).otherwise(0.0)), 2).alias(
                    "pct_prediabetes"
                ),
                F.round(F.mean(F.when(F.col(TARGET_COL) == 2, 100.0).otherwise(0.0)), 2).alias(
                    "pct_diabetes"
                ),
                F.round(
                    F.mean(F.when(F.col(TARGET_COL).isin(1, 2), 100.0).otherwise(0.0)), 2
                ).alias("pct_at_risk"),
            )
            .orderBy("pct_at_risk")
            .toPandas()
        )
        total = float(prof["size"].sum())
        prof.insert(2, "pct_total", (prof["size"] / total * 100.0).round(2))
        return prof

    def _run_spark_fpgrowth(
        df: DataFrame, min_support: float = 0.002, min_confidence: float = 0.025
    ) -> pd.DataFrame:
        total_rows = df.count()
        base_rates = {
            "Diabetes=1": df.filter(F.col(TARGET_COL) == 1).count() / max(total_rows, 1),
            "Diabetes=2": df.filter(F.col(TARGET_COL) == 2).count() / max(total_rows, 1),
        }
        item_col = F.filter(
            F.array(
                F.when(F.col("HighBP") == 1, F.lit("HighBP=1")),
                F.when(F.col("HighChol") == 1, F.lit("HighChol=1")),
                F.when(F.col("BMI") >= 30.0, F.lit("BMI_Obese")),
                F.when((F.col("BMI") >= 25.0) & (F.col("BMI") < 30.0), F.lit("BMI_Overweight")),
                F.when(F.col("Age") >= 10, F.lit("Age_65plus")),
                F.when((F.col("Age") >= 5) & (F.col("Age") <= 9), F.lit("Age_40_64")),
                F.when(F.col("GenHlth") >= 4, F.lit("GenHlth_Poor")),
                F.when(F.col("GenHlth") == 3, F.lit("GenHlth_Fair")),
                F.when(F.col("PhysActivity") == 0, F.lit("NoPhysActivity")),
                F.when(F.col("HeartDiseaseorAttack") == 1, F.lit("HeartDisease=1")),
                F.when(F.col("KidneyDisease") == 1, F.lit("KidneyDisease=1")),
                F.when(F.col("Income") <= 3, F.lit("LowIncome")),
                F.when(F.col(TARGET_COL) == 1, F.lit("Diabetes=1")),
                F.when(F.col(TARGET_COL) == 2, F.lit("Diabetes=2")),
            ),
            lambda x: x.isNotNull(),
        )
        tx_df = df.select(item_col.alias("items")).filter(F.size("items") > 0)
        model = FPGrowth(
            itemsCol="items", minSupport=min_support, minConfidence=min_confidence
        ).fit(tx_df)
        rules = (
            model.associationRules.filter(
                (F.size("consequent") == 1)
                & (F.col("consequent")[0].isin("Diabetes=1", "Diabetes=2"))
            )
            .filter(F.size("antecedent") <= 3)
            .withColumn("consequent_str", F.col("consequent")[0])
            .withColumn("antecedent_str", F.concat_ws(" + ", F.sort_array("antecedent")))
            .select("antecedent_str", "consequent_str", "support", "confidence", "lift")
            .orderBy(F.col("lift").desc())
            .toPandas()
        )
        if rules.empty:
            return rules
        rules["support"] = rules["support"].round(6)
        rules["confidence"] = rules["confidence"].round(6)
        rules["lift"] = rules["lift"].round(4)
        rules["consequent_base_rate"] = rules["consequent_str"].map(
            lambda s: round(base_rates[s], 6)
        )
        return (
            rules.groupby("consequent_str", group_keys=False)
            .head(25)
            .sort_values(["consequent_str", "lift"], ascending=[False, False])
            .reset_index(drop=True)
        )

    def _flag_label_conflicts_spark(df: DataFrame) -> tuple[DataFrame, int, int]:
        base_df = (df.drop("is_label_conflict") if "is_label_conflict" in df.columns else df).alias(
            "b"
        )
        base_cols = [c for c in df.columns if c != "is_label_conflict"]
        conflict_keys = (
            base_df.groupBy(*[F.col(f"b.{c}").alias(c) for c in HARMONIZED_FEATURE_COLS])
            .agg(F.countDistinct(F.col(f"b.{TARGET_COL}")).alias("_n_labels"))
            .filter(F.col("_n_labels") > 1)
            .drop("_n_labels")
            .withColumn("_is_conflict", F.lit(True))
            .alias("ck")
        )
        n_groups = int(conflict_keys.count())
        join_cond = [F.col(f"b.{c}").eqNullSafe(F.col(f"ck.{c}")) for c in HARMONIZED_FEATURE_COLS]
        joined = base_df.join(F.broadcast(conflict_keys), on=join_cond, how="left")
        out = joined.select(
            *[F.col(f"b.{c}").alias(c) for c in base_cols],
            F.coalesce(F.col("ck._is_conflict"), F.lit(False)).alias("is_label_conflict"),
        )
        n_rows = int(out.filter(F.col("is_label_conflict")).count())
        return out, n_groups, n_rows

    input_uri = normalize_spark_uri(args.input_dir)
    output_uri = normalize_spark_uri(args.output_dir)
    report_dir: Path = args.report_dir
    report_dir.mkdir(parents=True, exist_ok=True)

    os.environ.setdefault("SPARK_LOCAL_IP", "127.0.0.1")
    t_all = time.perf_counter()
    spark = _build_spark_session(args.master, args.driver_memory, args.shuffle_partitions)
    try:
        print(f"[spark] Spark {spark.version} | master={args.master}")
        print(f"[spark] input_uri={input_uri}")
        print(f"[spark] output_uri={output_uri}")

        t0 = time.perf_counter()
        year_paths = [join_spark_uri(input_uri, f"brfss_{y}.parquet") for y in sorted(args.years)]
        raw_df = spark.read.parquet(*year_paths)
        assert_no_denylist_columns(raw_df.columns)
        n_before = int(raw_df.count())
        t_load = time.perf_counter() - t0
        print(f"[spark] Loaded {n_before:,} rows across {len(year_paths)} years in {t_load:.2f}s")

        t0 = time.perf_counter()
        dedup_df = raw_df.dropDuplicates(HARMONIZED_FEATURE_COLS + [TARGET_COL])
        n_after = int(dedup_df.count())
        n_dups = n_before - n_after
        gold_df, n_conflict_groups, n_conflict_rows = _flag_label_conflicts_spark(dedup_df)
        gold_df = gold_df.cache()
        _ = gold_df.count()
        t_dedup = time.perf_counter() - t0
        print(
            f"[spark] Dedup: {n_before:,} -> {n_after:,} (dropped {n_dups:,}), "
            f"conflicts={n_conflict_groups:,} groups / {n_conflict_rows:,} rows in {t_dedup:.2f}s"
        )

        t0 = time.perf_counter()
        cls_df = _compute_yearly_class_distribution(gold_df)
        miss_df = _compute_yearly_missingness(gold_df)
        psi_df = _compute_temporal_psi(gold_df, sorted(args.years))
        cls_df.to_csv(report_dir / "yearly_class_distribution.csv", index=False)
        miss_df.to_csv(report_dir / "yearly_missingness.csv", index=False)
        if not psi_df.empty:
            psi_df.to_csv(report_dir / "temporal_psi.csv", index=False)
        t_audit = time.perf_counter() - t0
        print(f"[spark] Audits saved to {report_dir} in {t_audit:.2f}s")

        t0 = time.perf_counter()
        gold_out_uri = join_spark_uri(output_uri, "brfss_gold_partitioned")
        gold_df.write.mode("overwrite").partitionBy("survey_year").parquet(gold_out_uri)
        t_write = time.perf_counter() - t0
        print(f"[spark] Wrote partitioned Gold Parquet to {gold_out_uri} in {t_write:.2f}s")

        kmeans_summary: list[dict[str, Any]] | None = None
        rules_count = 0
        t_mllib = 0.0
        if not args.skip_mllib:
            t0 = time.perf_counter()
            km_df = _run_spark_kmeans(gold_df, k=6)
            km_df.to_csv(report_dir / "spark_kmeans_profiles.csv", index=False)
            kmeans_summary = km_df.to_dict(orient="records")
            print(f"[spark] Full-scale KMeans (k=6 on {n_after:,} rows) saved.")

            fp_df = _run_spark_fpgrowth(gold_df, min_support=0.002, min_confidence=0.025)
            fp_df.to_csv(report_dir / "spark_fpgrowth_rules.csv", index=False)
            rules_count = len(fp_df)
            print(f"[spark] Full-scale FPGrowth saved ({rules_count} top rules).")
            t_mllib = time.perf_counter() - t0

        summary = {
            "backend": "spark",
            "spark_version": spark.version,
            "master": args.master,
            "input_uri": to_repo_relative(input_uri),
            "gold_output_uri": to_repo_relative(gold_out_uri),
            "years": sorted(int(y) for y in args.years),
            "rows_before_cross_year_dedup": n_before,
            "rows_after_cross_year_dedup": n_after,
            "cross_year_exact_dups_dropped": n_dups,
            "conflict_groups": n_conflict_groups,
            "conflict_rows": n_conflict_rows,
            "core_21_count": len(CORE_21_COLS),
            "harmonized_feature_count": len(HARMONIZED_FEATURE_COLS),
            "kmeans_profiles": kmeans_summary,
            "fpgrowth_top_rules_saved": rules_count,
            "timings_sec": {
                "load": round(t_load, 2),
                "dedup_and_conflicts": round(t_dedup, 2),
                "audits": round(t_audit, 2),
                "write_gold_parquet": round(t_write, 2),
                "mllib": round(t_mllib, 2),
                "total": round(time.perf_counter() - t_all, 2),
            },
        }
        summary_path = report_dir / "spark_etl_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(
            f"[spark] Summary written to {summary_path} (total={summary['timings_sec']['total']}s)"
        )
        return 0
    finally:
        spark.stop()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Multi-year BRFSS Gold ETL & MLlib/Python pipeline (auto/spark/python)."
    )
    parser.add_argument(
        "--backend",
        choices=("auto", "spark", "python"),
        default="auto",
        help="Execution backend: auto (Spark if available else Python), spark, or python",
    )
    parser.add_argument("--master", default="local[*]", help="Spark master URL (default: local[*])")
    parser.add_argument(
        "--input-dir",
        default=str(DATA_PROCESSED_DIR / "brfss_staging"),
        help="Input directory or HDFS URI containing brfss_<year>.parquet",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DATA_PROCESSED_DIR / "brfss_spark_gold"),
        help="Output directory or HDFS URI for partitioned Gold Parquet",
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=REPORTS_DIR / "v2" / "spark",
        help="Local directory for CSV/JSON audit reports",
    )
    parser.add_argument(
        "--years",
        nargs="+",
        type=int,
        default=list(EXTENDED_DEFAULT_YEARS),
        help="Non-overlapping BRFSS years (default: 2011 2013 2017 2019 2023)",
    )
    parser.add_argument("--driver-memory", default="8g", help="Spark driver memory (default: 8g)")
    parser.add_argument(
        "--shuffle-partitions", type=int, default=32, help="Spark shuffle partitions"
    )
    parser.add_argument("--skip-mllib", action="store_true", help="Skip KMeans and rule mining")
    args = parser.parse_args(argv)

    overlap = sorted(set(args.years) & OVERLAP_TRACK_YEARS)
    if overlap:
        raise ValueError(
            f"Years {overlap} overlap Track A/B1 (2015) or Track B2 (2021) and are excluded."
        )

    uses_hdfs = str(args.input_dir).startswith("hdfs://") or str(args.output_dir).startswith(
        "hdfs://"
    )

    if args.backend == "python":
        run_python_gold_etl(
            input_dir=args.input_dir,
            output_dir=args.output_dir,
            report_dir=args.report_dir,
            years=args.years,
            skip_mllib=args.skip_mllib,
        )
        return 0

    if args.backend == "spark":
        return _run_spark_backend(args)

    # auto mode: use Spark when HDFS is requested or when Java + PySpark are available.
    if uses_hdfs:
        return _run_spark_backend(args)
    if not _spark_available():
        print(
            "[auto] PySpark or Java not detected on this machine; "
            "falling back to pure-Python backend (--backend python)."
        )
        run_python_gold_etl(
            input_dir=args.input_dir,
            output_dir=args.output_dir,
            report_dir=args.report_dir,
            years=args.years,
            skip_mllib=args.skip_mllib,
        )
        return 0

    try:
        return _run_spark_backend(args)
    except (ImportError, OSError, RuntimeError) as exc:
        print(
            f"[auto] Spark failed to run locally ({type(exc).__name__}: {exc}). "
            "Falling back to pure-Python backend (--backend python)."
        )
        run_python_gold_etl(
            input_dir=args.input_dir,
            output_dir=args.output_dir,
            report_dir=args.report_dir,
            years=args.years,
            skip_mllib=args.skip_mllib,
        )
        return 0


if __name__ == "__main__":
    sys.exit(main())
