"""Independent validation of a completed reconstruction and its logical read order."""
from __future__ import annotations

import hashlib
import json
from .spark import read_json, token_metrics, hadoop_fs
from .integrity import verify_materialized


def verify_order(spark, root):
    manifest = read_json(spark, root + '/_READ_ORDER.json')
    columns = manifest['sort_columns']
    # Validate every row and every file boundary in explicit manifest order.
    def inspect(item):
        import pyarrow.fs as pafs
        import pyarrow.parquet as pq
        path = item[1]
        fs, relative = pafs.FileSystem.from_uri(path)
        first = last = None
        digest = hashlib.sha256()
        count = 0
        with fs.open_input_file(relative) as stream:
            parquet = pq.ParquetFile(stream)
            for batch in parquet.iter_batches(columns=columns, batch_size=8192):
                data = batch.to_pydict()
                for values in zip(*(data[c] for c in columns)):
                    if any(v is None for v in values) or last is not None and values < last:
                        raise ValueError('Unsorted/null ordering keys: ' + path)
                    if first is None:
                        first = values
                    last = values
                    count += 1
                    digest.update((json.dumps(values, separators=(',', ':')) + '\n').encode())
        return item[0], first, last, count, digest.hexdigest()
    fs, jp = hadoop_fs(spark, root)
    qualified = str(fs.makeQualified(jp).toString()).rstrip('/')
    jobs = list(enumerate([qualified + '/' + f for f in manifest['files']]))
    if qualified.startswith('file:'):
        stats = sorted(spark.sparkContext.parallelize(jobs, min(len(jobs), max(1, spark.sparkContext.defaultParallelism))).map(inspect).collect())
    else:
        # Hadoop connectors (including OBS) need not have a matching Arrow connector.
        # Copy one shard at a time through the configured JVM filesystem; bound disk use.
        import tempfile
        from pathlib import Path
        stats = []
        for index, uri in jobs:
            source_fs, source_path = hadoop_fs(spark, uri)
            with tempfile.TemporaryDirectory(prefix='puro-verify-') as temporary:
                local = Path(temporary) / 'part.parquet'
                copied = spark._jvm.org.apache.hadoop.fs.FileUtil.copy(source_fs, source_path,
                    spark._jvm.java.io.File(str(local)), False, spark._jsc.hadoopConfiguration())
                if not copied:
                    raise IOError('Cannot stage output shard for validation: ' + uri)
                stats.append(inspect((index, local.as_uri())))
    last = None
    for _, first, end, count, _ in stats:
        if count:
            if last is not None and first < last:
                raise ValueError('Read-order file boundaries are unsorted: ' + root)
            last = end
    # File-layout digest is reproducible for these files; ordering correctness is checked independently of partition count.
    return dict(rows=sum(x[3] for x in stats), file_order_sha256=hashlib.sha256(json.dumps(stats, separators=(',', ':')).encode()).hexdigest())


def verify_pair(left, right, *, ignore_order_key=True):
    ignored = {'order_key'} if ignore_order_key else set()
    if set(left.columns) - ignored != set(right.columns) - ignored:
        raise ValueError('Document payload schemas differ')
    common = sorted(set(left.columns) - ignored)
    if left.select(*common).exceptAll(right.select(*common)).limit(1).count() or right.select(*common).exceptAll(left.select(*common)).limit(1).count():
        raise ValueError('Uniform/curriculum document payload multisets differ')
    return True


def verify_stage(spark, root, config, catalog):
    from .common import implementation_identity
    done = read_json(spark, root + '/_COMPLETE.json')
    plan = read_json(spark, root + '/_BUILD_PLAN.json')
    if done.get('status') != 'complete' or done.get('phase') != config['phase'] or plan['config'] != config or plan['catalog'] != catalog:
        raise ValueError('Build identity differs from the configured release')
    if plan.get('implementation_sha256') != implementation_identity():
        raise ValueError('Output was built by a different implementation')
    components = [s for s in catalog['sources'] if s['phase'] == config['phase']]
    from pyspark.sql import functions as F
    from .spark import add_hash
    for source in components:
        path = root + '/components/' + source['source_id']
        verify_materialized(spark, path, expected=source['expected'])
        frame = spark.read.parquet(path + '/data')
        if frame.filter(F.col('source_id') != source['source_id']).limit(1).count() or frame.select('document_id').distinct().count() != source['expected']['rows']:
            raise ValueError('Invalid component identity/document multiplicity: ' + path)
        checked = add_hash(frame.withColumnRenamed('token_sha256', 'expected_token_sha256'))
        if checked.filter(F.col('token_sha256') != F.col('expected_token_sha256')).limit(1).count():
            raise ValueError('Original token fingerprint differs: ' + path)
        if source['score_column'] and frame.filter(F.col('score').isNull() | F.isnan('score') | (F.abs('score') == float('inf'))).limit(1).count():
            raise ValueError('Missing/non-finite quality scores: ' + path)
    expected = dict(rows=catalog['expected_phase1_rows'], tokens=catalog['expected_phase1_tokens']) if config['phase'] == 'phase1' else dict(
        rows=catalog['expected_phase2_rows'] + catalog['expected_replay_rows'], tokens=catalog['expected_phase2_tokens'] + catalog['expected_replay_tokens'])
    orderings = ['uniform'] if config['phase'] == 'phase1' else ['uniform', 'curriculum']
    summaries = {}
    for name in orderings:
        verify_materialized(spark, root + '/' + name, expected=expected, ordered=True)
        summaries[name] = verify_order(spark, root + '/' + name)
    uniform = spark.read.parquet(root + '/uniform/data')
    if config['phase'] == 'phase2':
        curriculum = spark.read.parquet(root + '/curriculum/data')
        verify_pair(uniform, curriculum)
        from .integrity import verify_phase1
        from .build import schedule
        phase1_root = plan['phase1_root']
        verify_phase1(spark, phase1_root, config, catalog)
        pool = spark.read.parquet(*[root + '/components/' + s['source_id'] + '/data' for s in components])
        replay = spark.read.parquet(phase1_root.rstrip('/') + '/components/*/data')
        expected_schedule, _ = schedule(pool, replay, catalog)
        verify_pair(expected_schedule, curriculum, ignore_order_key=False)
    else:
        pool = spark.read.parquet(*[root + '/components/' + s['source_id'] + '/data' for s in components])
        verify_pair(pool, uniform)
    return dict(status='passed', phase=config['phase'], metadata_revision=config['metadata']['revision'], **expected, orderings=summaries)
