"""Pinned downloads; component selection never weakens the release identity."""
from __future__ import annotations

import json
from pathlib import Path

from .common import BASE_REVISION, MODEL_REVISION, MODEL_SHA256, verify_file, verify_tokenizer
from .release import required_files, verify_bundle


def prepare_assets(args, config, *, selected=None, model=True):
    from huggingface_hub import hf_hub_download, snapshot_download
    catalog = json.loads((Path(args.config).parent / config['catalog']).read_text())
    if selected is None:
        selected = {(s['phase'], s['source_id']) for s in catalog['sources'] if s['phase'] == config['phase']}
    spec = config['metadata']
    metadata = getattr(args, 'metadata_root', None)
    if metadata is None:
        manifest = hf_hub_download(spec['repo'], spec['prefix'] + '/_METADATA_MANIFEST.json',
            repo_type='dataset', revision=spec['revision'], cache_dir=args.hf_cache)
        verify_file(manifest, spec['manifest_sha256'])
        entries = required_files(json.loads(Path(manifest).read_text()), catalog, selected)
        snapshot = snapshot_download(spec['repo'], repo_type='dataset', revision=spec['revision'],
            allow_patterns=[spec['prefix'] + '/' + p for p in entries] + [spec['prefix'] + '/_METADATA_MANIFEST.json'],
            cache_dir=args.hf_cache, max_workers=8)
        metadata = str(Path(snapshot) / spec['prefix'])
    verify_bundle(metadata, expected_sha256=spec['manifest_sha256'], catalog=catalog, selected=selected)
    if json.loads((Path(metadata) / 'catalog.json').read_text()) != catalog:
        raise ValueError('Local catalog differs from the pinned metadata catalog')
    tokenizer = getattr(args, 'tokenizer', None)
    if not tokenizer:
        snapshot = snapshot_download('thu-pacman/Puro-2B', repo_type='dataset', revision=BASE_REVISION,
            allow_patterns=['qwen2_tokenizer/*'], cache_dir=args.hf_cache)
        tokenizer = str(Path(snapshot) / 'qwen2_tokenizer')
    verify_tokenizer(tokenizer)
    sources = [s for s in catalog['sources'] if (s['phase'], s['source_id']) in selected]
    public_paths = sorted({p for s in sources if s['input_kind'] == 'hf' for p in s['hf_paths']})
    hf_root = getattr(args, 'hf_data_root', None)
    if hf_root is None:
        hf_root = snapshot_download('thu-pacman/Puro-2B', repo_type='dataset', revision=BASE_REVISION,
            allow_patterns=public_paths, cache_dir=args.hf_cache)
    inventory = json.loads((Path(args.config).parent / config['hf_inventory']).read_text())
    for entry in inventory['files']:
        if entry['path'] in public_paths:
            verify_file(Path(hf_root) / entry['path'], entry['sha256'])
    classifier = None
    if model:
        classifier = getattr(args, 'model', None) or hf_hub_download('hkust-nlp/preselect-fasttext-classifier',
            'PreSelect-classifier.bin', revision=MODEL_REVISION, cache_dir=args.hf_cache)
        verify_file(classifier, MODEL_SHA256)
    return dict(metadata=metadata, tokenizer=tokenizer, hf_root=hf_root, model=classifier)


def raw_inventory(config, api=None):
    from huggingface_hub import HfApi, get_hf_file_metadata, hf_hub_url
    from huggingface_hub.errors import GatedRepoError
    api = api or HfApi()
    files = []
    for source, spec in config['nemotron'].items():
        repo, revision, subset = spec['upstream_repo'], spec['observed_revision'], spec['subset']
        entries = [e for e in api.list_repo_tree(repo, repo_type='dataset', revision=revision,
            path_in_repo=subset, recursive=True) if getattr(e, 'size', None) is not None and e.path.endswith('.parquet')]
        if not entries:
            raise ValueError(f'No raw Parquet files: {repo}@{revision}/{subset}')
        try:
            get_hf_file_metadata(hf_hub_url(repo, entries[0].path, repo_type='dataset', revision=revision), token=api.token)
        except GatedRepoError:
            raise ValueError(f'Access denied: {repo}. Accept/request upstream access and authenticate HF_TOKEN or huggingface-cli login.') from None
        for entry in sorted(entries, key=lambda e: e.path):
            digest = entry.lfs.sha256 if entry.lfs else None
            import re
            if not digest or not re.fullmatch('[0-9a-f]{64}', digest):
                raise ValueError(f'Upstream SHA-256 unavailable: {repo}/{entry.path}; check access permission')
            files.append(dict(source_id=source, repo=repo, revision=revision, upstream_path=entry.path,
                path=repo.split('/')[-1] + '/' + entry.path, bytes=entry.size, sha256=digest))
    return dict(version=1, snapshots={k: dict(repo=s['upstream_repo'], revision=s['observed_revision'], subset=s['subset'])
                                    for k, s in config['nemotron'].items()}, files=files)


def download_raw(config, root, *, dry_run=False):
    from huggingface_hub import hf_hub_download
    from .common import write_json
    inventory = raw_inventory(config)
    if dry_run:
        return dict(files=len(inventory['files']), bytes=sum(e['bytes'] for e in inventory['files']),
                    snapshots=inventory['snapshots'], access_checked=True)
    root = Path(root)
    destination = root / '_RAW_MANIFEST.json'
    if destination.exists() and json.loads(destination.read_text()) != inventory:
        raise ValueError('Existing raw manifest differs; use a new raw root')
    for entry in inventory['files']:
        path = hf_hub_download(entry['repo'], entry['upstream_path'], repo_type='dataset', revision=entry['revision'],
                               local_dir=str(root / entry['repo'].split('/')[-1]))
        verify_file(path, entry['sha256'])
    if not destination.exists():
        write_json(destination, inventory)
    return dict(files=len(inventory['files']), bytes=sum(e['bytes'] for e in inventory['files']), manifest=str(destination))
