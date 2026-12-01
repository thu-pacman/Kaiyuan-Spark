"""Verify a pinned full metadata manifest, optionally reading selected components."""
from __future__ import annotations

import json
import re
from pathlib import Path, PurePosixPath

from .common import verify_file


def manifest_index(manifest):
    entries = {}
    for e in manifest.get("files", []):
        p = PurePosixPath(e["path"])
        if p.is_absolute() or ".." in p.parts or str(p) != e["path"] or "\\" in e["path"] or not p.parts:
            raise ValueError("Unsafe manifest path")
        if e["path"] in entries or type(e["bytes"]) is not int or e["bytes"] < 0 or not re.fullmatch("[0-9a-f]{64}", e["sha256"]):
            raise ValueError("Duplicate or invalid manifest entry")
        entries[e["path"]] = e
    if not entries:
        raise ValueError("Empty metadata manifest")
    return entries


def component_prefixes(catalog, selected=None):
    sources = {(s["phase"], s["source_id"]): s for s in catalog["sources"]}
    chosen = set(sources) if selected is None else set(selected)
    if not chosen or not chosen <= set(sources):
        raise ValueError("Unknown or empty component selection")
    prefixes = []
    for phase, cid in sorted(chosen):
        source = sources[(phase, cid)]
        prefixes.append(f"{'membership' if phase == 'phase1' else 'progress'}/{phase}/{cid}/")
        if phase == "phase2" and source["score_column"]:
            prefixes.append(f"scores/{phase}/{cid}/")
        if source["input_kind"] == "hf":
            prefixes.append(f"patches/{phase}/{cid}/")
    return prefixes


def validate_manifest(manifest, catalog):
    from .token_patch import CODEC
    if manifest.get("version") != 1 or manifest.get("status") != "complete":
        raise ValueError("Incomplete metadata release")
    entries = manifest_index(manifest)
    expected, patches = {}, set()
    for s in catalog["sources"]:
        phase, cid = s["phase"], s["source_id"]
        expected[("membership" if phase == "phase1" else "progress", phase, cid)] = s["expected"]
        if phase == "phase2" and s["score_column"]:
            expected[("scores", phase, cid)] = s["expected"]
        if s["input_kind"] == "hf":
            patches.add((phase, cid))
    records = {(r["kind"], r["phase"], r["source_id"]): r for r in manifest["components"]}
    if len(records) != len(manifest["components"]) or set(records) != set(expected):
        raise ValueError("Metadata component identities differ from catalog")
    for key, counts in expected.items():
        if {k: records[key][k] for k in ("rows", "tokens")} != counts:
            raise ValueError(f"Metadata component totals differ: {key}")
    repairs = {(r["phase"], r["source_id"]): r for r in manifest["repair_components"]}
    if len(repairs) != len(manifest["repair_components"]) or set(repairs) != patches:
        raise ValueError("Patch component identities differ from catalog")
    for record in repairs.values():
        if record.get("codec") != CODEC or record.get("all_rows_roundtrip_verified") is not True:
            raise ValueError("Unverified token patch component")
    for prefix in component_prefixes(catalog):
        if prefix + "_COMPLETE.json" not in entries or not any(p.startswith(prefix + "data/") and p.endswith(".parquet") for p in entries):
            raise ValueError(f"Missing component files: {prefix}")
    for p in ["catalog.json", "hf_inventory.json", "_EXPORT_COMPLETE.json", "patches/_REPAIRS_COMPLETE.json"]:
        if p not in entries:
            raise ValueError(f"Missing release file: {p}")
    return entries


def required_files(manifest, catalog, selected=None):
    entries = validate_manifest(manifest, catalog)
    if selected is None:
        return entries
    prefixes = component_prefixes(catalog, selected)
    return {p: e for p, e in entries.items() if p in ("catalog.json", "hf_inventory.json") or any(p.startswith(a) for a in prefixes)}


def verify_bundle(root, *, expected_sha256, catalog, selected=None):
    root = Path(root)
    verify_file(root / "_METADATA_MANIFEST.json", expected_sha256)
    manifest = json.loads((root / "_METADATA_MANIFEST.json").read_text())
    entries = required_files(manifest, catalog, selected)
    for relative, entry in entries.items():
        path = root / relative
        # HF snapshots legitimately use symlinks into a sibling blobs directory.
        # Paths are validated above; pinned byte hashes authenticate the targets.
        if path.stat().st_size != entry["bytes"]:
            raise ValueError(f"Size mismatch: {relative}")
        verify_file(path, entry["sha256"])
    records = {(r["kind"], r["phase"], r["source_id"]): r for r in manifest["components"]}
    repairs = {(r["phase"], r["source_id"]): r for r in manifest["repair_components"]}
    for prefix in component_prefixes(catalog, selected):
        kind, phase, source = prefix.rstrip("/").split("/")
        record = repairs[(phase, source)] if kind == "patches" else records[(kind, phase, source)]
        if json.loads((root / prefix / "_COMPLETE.json").read_text()) != record:
            raise ValueError(f"Component marker differs: {prefix}")
    if selected is None:
        for p, key in [("_EXPORT_COMPLETE.json", "components"), ("patches/_REPAIRS_COMPLETE.json", "repair_components")]:
            marker = json.loads((root / p).read_text())
            if marker.get("partial") is not False or marker["components"] != manifest[key]:
                raise ValueError(f"Release completion marker differs: {p}")
    return manifest
