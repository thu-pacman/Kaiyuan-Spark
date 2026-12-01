#!/usr/bin/env python3
"""Validate a completed phase output independently of completion markers."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', required=True)
    p.add_argument('--output-root', required=True)
    args = p.parse_args()
    from puro_repro.common import checked_config
    from puro_repro.verify import verify_stage
    from pyspark.sql import SparkSession
    config = checked_config(args.config)
    catalog = json.loads((Path(args.config).parent / config['catalog']).read_text())
    spark = SparkSession.builder.appName('puro-output-validation').getOrCreate()
    spark.sparkContext.setLogLevel('WARN')
    try:
        print(json.dumps(verify_stage(spark, args.output_root.rstrip('/'), config, catalog)), flush=True)
    finally:
        spark.stop()


if __name__ == '__main__':
    main()
