"""File identity and checksums over local, HDFS and configured Hadoop filesystems."""
from __future__ import annotations

import json
import platform
from .spark import hadoop_fs, read_json, token_metrics


def file_record(spark, path, relative):
    fs, jp = hadoop_fs(spark, path)
    status = fs.getFileStatus(jp)
    stream = fs.open(jp)
    try:
        digest = str(spark._jvm.org.apache.commons.codec.digest.DigestUtils.sha256Hex(stream))
    finally:
        stream.close()
    return dict(path=relative, bytes=int(status.getLen()), sha256=digest)


def data_records(spark, root):
    fs, jp = hadoop_fs(spark, root + '/data')
    names = sorted(str(s.getPath().getName()) for s in fs.listStatus(jp) if str(s.getPath().getName()).endswith('.parquet'))
    if not names:
        raise ValueError(f'No output Parquet: {root}')
    return [file_record(spark, root + '/data/' + name, 'data/' + name) for name in names]


def verify_materialized(spark, root, *, expected=None, ordered=False):
    done = read_json(spark, root + '/_COMPLETE.json')
    if data_records(spark, root) != done.get('files'):
        raise ValueError(f'Output files/checksums differ: {root}')
    metrics = token_metrics(spark.read.parquet(root + '/data'))
    if metrics != {k: done[k] for k in ('rows', 'tokens')} or expected is not None and metrics != expected:
        raise ValueError(f'Output counts differ: {root}')
    if ordered:
        manifest = read_json(spark, root + '/_READ_ORDER.json')
        if manifest['files'] != [e['path'] for e in done['files']]:
            raise ValueError(f'Read-order file list differs: {root}')
        actual = file_record(spark, root + '/_READ_ORDER.json', '_READ_ORDER.json')['sha256']
        if actual != done.get('read_order_sha256'):
            raise ValueError(f'Read-order manifest checksum differs: {root}')
    return done


def verify_phase1(spark, root, config, catalog):
    from .common import implementation_identity
    done = read_json(spark, root.rstrip('/') + '/_COMPLETE.json')
    plan = read_json(spark, root.rstrip('/') + '/_BUILD_PLAN.json')
    c = plan['config']
    if done.get('status') != 'complete' or done.get('phase') != 'phase1' or plan['catalog'] != catalog:
        raise ValueError('Phase1 is incomplete or belongs to another catalog')
    if c['metadata'] != config['metadata'] or plan.get('implementation_sha256') != implementation_identity():
        raise ValueError('Phase1 release or implementation differs; use the matching phase1 reconstruction')
    expected_sources = [s for s in catalog['sources'] if s['phase'] == 'phase1']
    for source in expected_sources:
        verify_materialized(spark, root.rstrip('/') + '/components/' + source['source_id'], expected=source['expected'])
    verify_materialized(spark, root.rstrip('/') + '/uniform',
                        expected=dict(rows=catalog['expected_phase1_rows'], tokens=catalog['expected_phase1_tokens']), ordered=True)
    return done


def preflight(spark, config, catalog, args):
    """Runs before public/metadata downloads. Streams each raw file once to bind its bytes."""
    from .build import NEMOTRON_PATHS
    from .spark import has_column
    if config['phase'] == 'phase2':
        if not args.phase1_root:
            raise ValueError('--phase1-root is required before phase2 assets are downloaded')
        verify_phase1(spark, args.phase1_root, config, catalog)
    base = args.raw_nemotron_root.rstrip('/')
    fs, marker = hadoop_fs(spark, base + '/_RAW_MANIFEST.json')
    manifest = read_json(spark, base + '/_RAW_MANIFEST.json') if fs.exists(marker) else None
    expected = {k: dict(repo=s['upstream_repo'], revision=s['observed_revision'], subset=s['subset']) for k,s in config['nemotron'].items()}
    if manifest and manifest.get('snapshots') != expected:
        raise ValueError('Raw snapshot identities differ from the configured release')
    actual = []
    for cid, suffix in NEMOTRON_PATHS.items():
        path = base + '/' + suffix
        frame = spark.read.option('recursiveFileLookup', 'true').parquet(path)
        if not has_column(frame, 'text') or frame.schema['text'].dataType.simpleString() != 'string':
            raise ValueError(f'Raw schema requires text:string: {cid}')
        # Historical restoration uses saved scores; independent recipe audit additionally needs Math provider scores.
        if cid == 'nemotron-cc-math-v1-4plus' and not has_column(frame, 'metadata.nemocurator_scores'):
            raise ValueError(f'Raw Math field missing: metadata.nemocurator_scores ({cid})')
        entries = []
        for uri in sorted(frame.inputFiles()):
            relative = suffix + '/' + uri.split('/' + suffix + '/', 1)[-1]
            record = file_record(spark, uri, relative)
            entries.append(record)
        if not entries:
            raise ValueError(f'Empty raw subset: {cid}')
        actual.extend(entries)
    if manifest:
        recorded = sorted([{k:e[k] for k in ('path','bytes','sha256')} for e in manifest['files']], key=lambda e:e['path'])
        if recorded != sorted(actual, key=lambda e:e['path']):
            raise ValueError('Raw files differ from _RAW_MANIFEST.json')
    from importlib.metadata import version
    environment = dict(python=platform.python_version(), spark=spark.version)
    for package in ['pyarrow', 'transformers', 'tokenizers', 'fasttext', 'numpy', 'zstandard']:
        environment[package] = version(package)
    return dict(files=sorted(actual, key=lambda e:e['path']), snapshots=expected if manifest else None,
                upstream_snapshot_verified=manifest is not None, environment=environment)
