#!/usr/bin/env python3
"""Append a verified bundle to HF without modifying the original Puro release.

The manifest is uploaded last. Keep --state outside --upload-root so interrupted
uploads can resume without treating another release's prefix as ours.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upload-root", required=True, help="Contains reconstruction/v1/")
    parser.add_argument("--token-file", required=True)
    parser.add_argument("--state", required=True, help="Private local publication state file")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--stage-only", action="store_true", help="Upload completed components while remaining repairs are being exported; do not seal")
    parser.add_argument("--direct-storage", action="store_true", help="Bypass HTTP proxies for AWS LFS storage; keep the Hub API proxy configuration")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    from huggingface_hub import HfApi
    from huggingface_hub.utils import disable_progress_bars
    from puro_repro.release import verify_bundle
    from puro_repro.common import BASE_REVISION, file_sha256, write_json
    repo, prefix = "thu-pacman/Puro-2B", "reconstruction/v1"
    disable_progress_bars()
    if args.direct_storage:
        import requests
        from urllib.parse import urlsplit
        from huggingface_hub import configure_http_backend
        class StorageSession(requests.Session):
            def request(self, method, url, **kwargs):
                host = urlsplit(url).hostname or ""
                if host.endswith(".amazonaws.com"):
                    kwargs["proxies"] = {"http": "", "https": ""}
                return super().request(method, url, **kwargs)
        configure_http_backend(backend_factory=StorageSession)
    root = Path(args.upload_root).resolve()
    bundle = root / prefix
    if args.stage_only:
        exported = json.loads((bundle / "_EXPORT_COMPLETE.json").read_text())
        if exported.get("partial") or len(exported["components"]) != 125:
            raise ValueError("Staging requires the completed historical metadata export")
        if (bundle / "_METADATA_MANIFEST.json").exists():
            raise ValueError("Use final publication for an already sealed local bundle")
    else:
        verify_bundle(bundle)
    state_path = Path(args.state).resolve()
    if root == state_path or root in state_path.parents:
        raise ValueError("Publication state must be outside upload root")
    identity = dict(repo=repo, prefix=prefix, catalog_sha256=file_sha256(bundle / "catalog.json"))
    api = HfApi(token=Path(args.token_file).read_text().strip())
    if args.resume:
        state = json.loads(state_path.read_text())
        if state["identity"] != identity:
            raise ValueError("Publication state belongs to another release")
    else:
        if api.file_exists(repo, prefix + "/_METADATA_MANIFEST.json", repo_type="dataset"):
            raise FileExistsError("A sealed reconstruction/v1 release already exists")
        if any(s.path == "reconstruction" for s in api.list_repo_tree(repo, repo_type="dataset")):
            raise FileExistsError("Reconstruction prefix already exists; use a recorded publication state to resume")
        state = dict(identity=identity, base_head=api.repo_info(repo, repo_type="dataset").sha)
        write_json(state_path, state)
    # The Hub helper can make several commits. The final completion manifest is
    # excluded until all files have finished uploading.
    api.upload_large_folder(repo_id=repo, repo_type="dataset", folder_path=root,
                            allow_patterns=[prefix + "/**"],
                            ignore_patterns=[prefix + "/_METADATA_MANIFEST.json", "**/.*"],
                            num_workers=args.workers, print_report_every=60)
    if args.stage_only:
        print(json.dumps(dict(status="staged, unsealed", revision=api.repo_info(repo, repo_type="dataset").sha)), flush=True)
        return
    commit = api.upload_file(repo_id=repo, repo_type="dataset", path_or_fileobj=str(bundle / "_METADATA_MANIFEST.json"),
                             path_in_repo=prefix + "/_METADATA_MANIFEST.json",
                             commit_message="Seal Puro reconstruction v1 metadata manifest")
    revision = commit.oid
    frozen = {s.path: s for s in api.list_repo_tree(repo, repo_type="dataset", revision=BASE_REVISION, recursive=True) if hasattr(s, "size")}
    current = {s.path: s for s in api.list_repo_tree(repo, repo_type="dataset", revision=revision, recursive=True) if hasattr(s, "size")}
    def identity_of(entry):
        return entry.size, getattr(entry, "blob_id", None), getattr(entry, "lfs", None)
    for path, entry in frozen.items():
        if path not in current or identity_of(current[path]) != identity_of(entry):
            raise ValueError(f"Original release file changed: {path}")
    expected = json.loads((bundle / "_METADATA_MANIFEST.json").read_text())
    for entry in expected["files"]:
        remote = current.get(prefix + "/" + entry["path"])
        if remote is None or remote.size != entry["bytes"]:
            raise ValueError(f"Remote release file missing or wrong size: {entry['path']}")
        if remote.lfs and remote.lfs.sha256 != entry["sha256"]:
            raise ValueError(f"Remote LFS checksum differs: {entry['path']}")
        if not remote.lfs:
            import hashlib
            content = (bundle / entry["path"]).read_bytes()
            blob = hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest()
            if remote.blob_id != blob:
                raise ValueError(f"Remote Git blob differs: {entry['path']}")
    result = dict(revision=revision, manifest_sha256=file_sha256(bundle / "_METADATA_MANIFEST.json"), original_files_preserved=len(frozen))
    write_json(str(state_path) + ".complete.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
