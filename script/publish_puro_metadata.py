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


def scope_lfs_attributes(original, current, prefix):
    """Accept only SDK-appended LFS rules belonging to this release prefix."""
    if not current.startswith(original):
        raise ValueError("Original Git attributes were modified beyond appended release rules")
    suffix = " filter=lfs diff=lfs merge=lfs -text"
    scoped = []
    for line in current[len(original):].decode("utf-8").splitlines():
        if not line.strip():
            continue
        if not line.startswith(prefix + "/") or not line.endswith(suffix):
            raise ValueError("Appended Git attributes extend outside the owned release prefix")
        relative = line[len(prefix) + 1:-len(suffix)]
        if (not relative or relative.startswith("/") or ".." in Path(relative).parts
                or any(c.isspace() for c in relative)):
            raise ValueError("Unsafe path in appended Git attributes")
        scoped.append(relative + suffix)
    return (("\n".join(scoped) + "\n") if scoped else "").encode("utf-8")


def upload_patterns(root, paths):
    """Collapse complete directories to globs to avoid quadratic Hub filtering."""
    groups = {}
    for path in paths:
        groups.setdefault(str(Path(path).parent), set()).add(path)
    patterns = []
    for parent, selected in groups.items():
        children = list((root / parent).iterdir())
        visible = {p.relative_to(root).as_posix() for p in children
                   if p.is_file() and not p.name.startswith(".")}
        # Hub fnmatch globs also match '/', so only collapse leaf directories.
        collapse = visible == selected and not any(p.is_dir() for p in children)
        patterns.extend([parent + "/*"] if collapse else sorted(selected))
    return patterns


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upload-root", required=True, help="Contains reconstruction/v1/")
    parser.add_argument("--token-file", required=True)
    parser.add_argument("--state", required=True, help="Private local publication state file")
    parser.add_argument("--workers", type=int, default=32, help="Concurrent workers for files up to 256 MiB")
    parser.add_argument("--large-file-workers", type=int, default=4, help="Lower concurrency for long uploads")
    parser.add_argument("--stage-only", action="store_true", help="Upload completed components while remaining repairs are being exported; do not seal")
    parser.add_argument("--stage-max-mib", type=int, default=0,
                        help="During staging, defer files larger than this size; zero uploads all sizes")
    parser.add_argument("--direct-storage", action="store_true", help="Bypass HTTP proxies for AWS LFS storage; keep the Hub API proxy configuration")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.stage_max_mib < 0 or (args.stage_max_mib and not args.stage_only):
        parser.error("--stage-max-mib must be nonnegative and is only allowed with --stage-only")
    from huggingface_hub import HfApi, CommitOperationAdd, hf_hub_download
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
    # Long uploads can outlive proxy connections if bandwidth is divided among
    # too many files. Finish large files with low concurrency, then upload the
    # small files concurrently. Newly completed repair sources can arrive while
    # a staging upload is in progress. The completion manifest is always last.
    def eligible():
        return {p.relative_to(root).as_posix(): p.stat().st_size for p in bundle.rglob("*")
                if p.is_file() and not any(s.startswith(".") for s in p.relative_to(root).parts)
                and p.name != "_METADATA_MANIFEST.json" and "._COPYING_" not in p.name
                and (not args.stage_max_mib or p.stat().st_size <= args.stage_max_mib * 1024**2)}
    def upload(paths, workers):
        patterns = upload_patterns(root, paths)
        # Python 3.9 fnmatch caches only 256 compiled patterns. Passing thousands
        # of exact filenames makes every file recompile the entire pattern list.
        for start in range(0, len(patterns), 128):
            api.upload_large_folder(repo_id=repo, repo_type="dataset", folder_path=root,
                                    allow_patterns=patterns[start:start + 128], ignore_patterns=["**/.*"],
                                    num_workers=workers, print_report_every=60)
    threshold = 256 * 1024**2
    processed = set()
    while True:
        files = eligible()
        large = sorted(p for p, size in files.items() if size > threshold and p not in processed)
        if not large:
            break
        upload(large, args.large_file_workers)
        processed.update(large)
    small = sorted(p for p, size in eligible().items() if size <= threshold)
    if small:
        upload(small, args.workers)
    if args.stage_only:
        print(json.dumps(dict(status="staged, unsealed", revision=api.repo_info(repo, repo_type="dataset").sha)), flush=True)
        return
    # Verify the unsealed remote tree first. The final commit changes only the
    # manifest, and parent_commit prevents sealing a concurrently modified tree.
    revision = api.repo_info(repo, repo_type="dataset").sha
    # The Hub appends per-file LFS rules to the root even for prefix uploads.
    # Keep those rules within our directory and restore the original root bytes.
    original_attributes = Path(hf_hub_download(repo, ".gitattributes", repo_type="dataset",
                                              revision=BASE_REVISION, token=api.token)).read_bytes()
    current_attributes = Path(hf_hub_download(repo, ".gitattributes", repo_type="dataset",
                                             revision=revision, token=api.token)).read_bytes()
    additions = scope_lfs_attributes(original_attributes, current_attributes, prefix)
    if additions:
        scoped_path = prefix + "/.gitattributes"
        existing = b""
        if api.file_exists(repo, scoped_path, repo_type="dataset", revision=revision):
            existing = Path(hf_hub_download(repo, scoped_path, repo_type="dataset",
                                           revision=revision, token=api.token)).read_bytes()
        known = set(existing.splitlines())
        new_lines = [line for line in additions.splitlines() if line not in known]
        scoped = existing + (b"\n" if existing and not existing.endswith(b"\n") else b"")
        if new_lines:
            scoped += b"\n".join(new_lines) + b"\n"
        attributes_commit = api.create_commit(
            repo_id=repo, repo_type="dataset", parent_commit=revision,
            commit_message="Scope reconstruction LFS rules and preserve original attributes",
            operations=[CommitOperationAdd(path_in_repo=".gitattributes", path_or_fileobj=original_attributes),
                        CommitOperationAdd(path_in_repo=scoped_path, path_or_fileobj=scoped)])
        revision = attributes_commit.oid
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
    commit = api.upload_file(repo_id=repo, repo_type="dataset", path_or_fileobj=str(bundle / "_METADATA_MANIFEST.json"),
                             path_in_repo=prefix + "/_METADATA_MANIFEST.json", parent_commit=revision,
                             commit_message="Seal Puro reconstruction v1 metadata manifest")
    revision = commit.oid
    result = dict(revision=revision, manifest_sha256=file_sha256(bundle / "_METADATA_MANIFEST.json"), original_files_preserved=len(frozen))
    write_json(str(state_path) + ".complete.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
