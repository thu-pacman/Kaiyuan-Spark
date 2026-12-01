"""Content-addressed metadata bundle creation and offline verification."""
from __future__ import annotations

import json
from pathlib import Path

from .common import file_sha256, verify_file, write_json


def make_manifest(root):
    root = Path(root)
    complete = json.loads((root / "_EXPORT_COMPLETE.json").read_text())
    if complete.get("partial") or len(complete["components"]) != 125:
        raise ValueError("Expected all 18 membership, 92 progress and 15 score components")
    repairs = json.loads((root / "patches/_REPAIRS_COMPLETE.json").read_text())
    from .token_patch import CODEC
    if repairs.get("codec") != CODEC:
        raise ValueError("Unsupported token-patch codec")
    if repairs.get("partial") or len(repairs["components"]) != 102:
        raise ValueError("Expected repairs for all 102 public HF components")
    catalog = json.loads((root / "catalog.json").read_text())
    expected = {}
    expected_repairs = set()
    for source in catalog["sources"]:
        phase, cid = source["phase"], source["source_id"]
        expected[("membership" if phase == "phase1" else "progress", phase, cid)] = source["expected"]
        if phase == "phase2" and source["score_column"]:
            expected[("scores", phase, cid)] = source["expected"]
        if source["input_kind"] == "hf":
            expected_repairs.add((phase, cid))
    records = {(r["kind"], r["phase"], r["source_id"]): r for r in complete["components"]}
    if set(records) != set(expected):
        raise ValueError("Historical metadata component identities differ from catalog")
    for key, counts in expected.items():
        if {k: records[key][k] for k in ("rows", "tokens")} != counts:
            raise ValueError(f"Metadata component totals differ: {key}")
        if json.loads(root.joinpath(*key, "_COMPLETE.json").read_text()) != records[key]:
            raise ValueError(f"Metadata component marker differs: {key}")
    if {(r["phase"], r["source_id"]) for r in repairs["components"]} != expected_repairs:
        raise ValueError("Repair component identities differ from catalog")
    for record in repairs["components"]:
        if record.get("codec") != CODEC or record.get("all_rows_roundtrip_verified") is not True:
            raise ValueError("A token-patch component lacks full roundtrip verification")
        marker = root / "patches" / record["phase"] / record["source_id"] / "_COMPLETE.json"
        if json.loads(marker.read_text()) != record:
            raise ValueError(f"Repair component marker differs: {record['phase']}/{record['source_id']}")
    files = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and not path.name.startswith(".") and path.name != "_METADATA_MANIFEST.json":
            files.append(dict(path=path.relative_to(root).as_posix(), bytes=path.stat().st_size, sha256=file_sha256(path)))
    manifest = dict(version=1, status="complete", components=complete["components"],
                    repair_components=repairs["components"], files=files)
    write_json(root / "_METADATA_MANIFEST.json", manifest)
    return manifest


def verify_bundle(root):
    root = Path(root)
    manifest = json.loads((root / "_METADATA_MANIFEST.json").read_text())
    if manifest.get("version") != 1 or manifest.get("status") != "complete":
        raise ValueError("Incomplete metadata release")
    if len(manifest["components"]) != 125:
        raise ValueError("Missing metadata components")
    if len(manifest.get("repair_components", [])) != 102:
        raise ValueError("Missing repair components")
    for entry in manifest["files"]:
        relative = Path(entry["path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Unsafe path in metadata manifest")
        path = root / relative
        if path.stat().st_size != entry["bytes"]:
            raise ValueError(f"Size mismatch: {relative}")
        verify_file(path, entry["sha256"])
    return manifest
