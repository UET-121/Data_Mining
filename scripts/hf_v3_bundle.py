"""Upload or download the self-contained GlucoLens V3-C serving bundle on Hugging Face Hub.

Examples:
    uv run python scripts/hf_v3_bundle.py upload --repo-id Dante1802/GlucoLens --public
    uv run python scripts/hf_v3_bundle.py download --repo-id Dante1802/GlucoLens --anonymous
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from huggingface_hub import HfApi
from huggingface_hub.errors import HfHubHTTPError, LocalTokenNotFoundError

from data_mining.bundle_v3 import (
    DEFAULT_HF_V3_REPO_ID,
    V3_BUNDLE_DIR,
    V3_HF_ALLOW_PATTERNS,
    download_v3_bundle_from_hf,
    load_v3_bundle_checked,
)

DEFAULT_MODEL_CARD = Path("docs/HF_MODEL_CARD_V3_C.md")


def _set_repo_visibility(api: HfApi, repo_id: str, private: bool) -> None:
    if hasattr(api, "update_repo_settings"):
        api.update_repo_settings(repo_id=repo_id, private=private, repo_type="model")
    else:
        api.update_repo_visibility(repo_id=repo_id, private=private, repo_type="model")


def _cmd_upload(args: argparse.Namespace) -> int:
    bundle_dir = Path(args.bundle_dir)
    model_card = Path(args.model_card)
    if not model_card.is_file():
        print(f"ERROR: Model card not found: {model_card}", file=sys.stderr)
        return 1

    print(f"[1/5] Verifying local bundle integrity at {bundle_dir}...")
    bundle = load_v3_bundle_checked(bundle_dir, verify_checksums=True)
    n_boosters = int(bundle["pipeline"].n_active_boosters)
    n_manifest_files = len(bundle["bundle_manifest"]["files"])
    bundle["pipeline"].close()
    print(f"      OK: {n_manifest_files + 1} files verified, {n_boosters} active boosters.")

    api = HfApi()
    try:
        user_info = api.whoami()
    except (HfHubHTTPError, LocalTokenNotFoundError, OSError, ValueError) as exc:
        print(
            f"ERROR: Not authenticated to Hugging Face ({exc}). Run 'hf auth login' first.",
            file=sys.stderr,
        )
        return 1
    print(f"[2/5] Authenticated as Hugging Face user: {user_info.get('name', 'unknown')}")

    private = bool(args.private)
    print(f"[3/5] Ensuring model repo '{args.repo_id}' exists (private={private})...")
    api.create_repo(
        repo_id=args.repo_id,
        repo_type="model",
        private=private,
        exist_ok=True,
    )
    info = api.repo_info(args.repo_id, repo_type="model")
    if bool(info.private) != private:
        _set_repo_visibility(api, args.repo_id, private=private)
        info = api.repo_info(args.repo_id, repo_type="model")
        print(f"      Updated visibility -> private={info.private}")

    print(f"[4/5] Uploading bundle folder from {bundle_dir}...")
    folder_commit = api.upload_folder(
        repo_id=args.repo_id,
        folder_path=bundle_dir,
        repo_type="model",
        allow_patterns=list(V3_HF_ALLOW_PATTERNS),
        delete_patterns=list(V3_HF_ALLOW_PATTERNS),
        commit_message=args.commit_message,
    )

    print(f"[5/5] Uploading Model Card ({model_card} -> README.md)...")
    card_commit = api.upload_file(
        path_or_fileobj=model_card,
        path_in_repo="README.md",
        repo_id=args.repo_id,
        repo_type="model",
        commit_message="docs: add GlucoLens V3-C Model Card",
    )

    final_info = api.repo_info(args.repo_id, repo_type="model")
    n_remote = len(final_info.siblings or [])
    print("\nUPLOAD COMPLETE")
    print(f"  Repo URL:    https://huggingface.co/{final_info.id}")
    print(f"  Private:     {final_info.private}")
    print(f"  Remote files:{n_remote}")
    print(f"  Bundle rev:  {getattr(folder_commit, 'commit_url', folder_commit)}")
    print(f"  Card rev:    {getattr(card_commit, 'commit_url', card_commit)}")
    return 0


def _cmd_download(args: argparse.Namespace) -> int:
    dest_dir = Path(args.dest_dir)
    token: bool | None = False if args.anonymous else None
    print(
        f"Downloading '{args.repo_id}' (revision={args.revision or 'main'}, "
        f"anonymous={bool(args.anonymous)}) -> {dest_dir}..."
    )
    manifest_path = download_v3_bundle_from_hf(
        dest_dir=dest_dir,
        repo_id=args.repo_id,
        revision=args.revision,
        token=token,
        force_download=bool(args.force),
    )
    bundle = load_v3_bundle_checked(manifest_path, verify_checksums=False)
    try:
        n_files = len(bundle["bundle_manifest"]["files"]) + 1
        print("DOWNLOAD & SHA-256 CHECKSUMS VERIFIED")
        print(f"  Dest dir:        {dest_dir}")
        print(f"  Verified files:  {n_files}")
        print(f"  Active boosters: {bundle['pipeline'].n_active_boosters}")
        print(f"  Manifest SHA256: {bundle['manifest_sha256']}")
    finally:
        bundle["pipeline"].close()
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Manage GlucoLens V3-C bundle on Hugging Face.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_up = sub.add_parser("upload", help="Verify and upload local V3-C bundle to Hugging Face.")
    p_up.add_argument("--repo-id", default=DEFAULT_HF_V3_REPO_ID)
    p_up.add_argument("--bundle-dir", default=str(V3_BUNDLE_DIR))
    p_up.add_argument("--model-card", default=str(DEFAULT_MODEL_CARD))
    vis = p_up.add_mutually_exclusive_group()
    vis.add_argument("--public", dest="private", action="store_false", default=False)
    vis.add_argument("--private", dest="private", action="store_true")
    p_up.add_argument(
        "--commit-message",
        default="feat: upload GlucoLens V3-C pure-GBDT serving bundle (schema 3.0.0)",
    )
    p_up.set_defaults(func=_cmd_upload)

    p_dl = sub.add_parser("download", help="Download and SHA-256 verify V3-C bundle from HF.")
    p_dl.add_argument("--repo-id", default=DEFAULT_HF_V3_REPO_ID)
    p_dl.add_argument("--dest-dir", default=str(V3_BUNDLE_DIR))
    p_dl.add_argument("--revision", default=None)
    p_dl.add_argument("--force", action="store_true")
    p_dl.add_argument("--anonymous", action="store_true")
    p_dl.set_defaults(func=_cmd_download)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
