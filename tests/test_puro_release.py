import copy
import hashlib
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from puro_repro.common import checked_config, file_sha256
from puro_repro.release import validate_manifest, verify_bundle


class ReleaseTests(unittest.TestCase):
    def fixture(self, root):
        from puro_repro.token_patch import CODEC
        catalog = {'sources': [dict(phase='phase1', source_id='x', input_kind='hf', score_column='', expected=dict(rows=2, tokens=4))]}
        component = dict(kind='membership', phase='phase1', source_id='x', rows=2, tokens=4)
        repair = dict(phase='phase1', source_id='x', codec=CODEC, all_rows_roundtrip_verified=True)
        payloads = {
            'catalog.json': catalog, 'hf_inventory.json': {'files': []},
            '_EXPORT_COMPLETE.json': dict(partial=False, components=[component]),
            'patches/_REPAIRS_COMPLETE.json': dict(partial=False, components=[repair]),
            'membership/phase1/x/_COMPLETE.json': component,
            'membership/phase1/x/data/part.parquet': 'membership-fixture',
            'patches/phase1/x/_COMPLETE.json': repair,
            'patches/phase1/x/data/part.parquet': 'patch-fixture',
        }
        files = []
        for name, value in payloads.items():
            p = root / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(value))
            files.append(dict(path=name, bytes=p.stat().st_size, sha256=file_sha256(p)))
        manifest = dict(version=1, status='complete', components=[component], repair_components=[repair], files=files)
        (root / '_METADATA_MANIFEST.json').write_text(json.dumps(manifest))
        return catalog, manifest

    def test_pinned_bundle_checks_identity_and_content(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            catalog, _ = self.fixture(root)
            digest = file_sha256(root / '_METADATA_MANIFEST.json')
            verify_bundle(root, expected_sha256=digest, catalog=catalog)
            with self.assertRaises(ValueError):
                verify_bundle(root, expected_sha256='0' * 64, catalog=catalog)
            path = root / 'membership/phase1/x/data/part.parquet'
            path.write_bytes(b'x' * path.stat().st_size)
            with self.assertRaises(ValueError):
                verify_bundle(root, expected_sha256=digest, catalog=catalog)

    def test_empty_forged_components_and_incomplete_files_are_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            catalog, original = self.fixture(Path(d))
            broken = []
            m=copy.deepcopy(original); m['files']=[]; broken.append(m)
            m=copy.deepcopy(original); m['components']=[dict(kind='membership',phase='phase1',source_id='placeholder',rows=2,tokens=4)]; broken.append(m)
            m=copy.deepcopy(original); m['components'][0]['rows']=1; broken.append(m)
            m=copy.deepcopy(original); m['files']=[e for e in m['files'] if '/data/' not in e['path']]; broken.append(m)
            m=copy.deepcopy(original); m['files'].append(m['files'][0]); broken.append(m)
            m=copy.deepcopy(original); m['files'][0]['path']='../escape'; broken.append(m)
            for m in broken:
                with self.subTest(m=m), self.assertRaises(ValueError):
                    validate_manifest(m,catalog)

    def test_scoped_verification_cannot_certify_missing_global_files(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); catalog,_=self.fixture(root)
            digest=file_sha256(root/'_METADATA_MANIFEST.json')
            (root/'_EXPORT_COMPLETE.json').unlink()
            verify_bundle(root,expected_sha256=digest,catalog=catalog,selected={('phase1','x')})
            with self.assertRaises(FileNotFoundError):
                verify_bundle(root,expected_sha256=digest,catalog=catalog)
            with self.assertRaises(ValueError):
                verify_bundle(root,expected_sha256=digest,catalog=catalog,selected={('phase1','unknown')})

    def test_config_rejects_ignored_options_and_wrong_release(self):
        import yaml
        source=Path(__file__).resolve().parents[1]/'configs/Puro_2B/reconstruction'
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            for name in ['catalog.json','hf_inventory.json','release.json','raw_provenance.json','reproducibility_scope.json','phase2.yaml']:
                shutil.copyfile(source/name,root/name)
            p=root/'phase2.yaml'; original=yaml.safe_load(p.read_text())
            checked_config(p)
            for field,value in [('selection_mode','unknown'),('curriculum',dict(original['curriculum'],replay_fraction=.2)),('metadata',dict(original['metadata'],manifest_sha256='0'*64)),('extra_option',True),('quantile',dict(original['quantile'],inclusive_bounds=False))]:
                modified=copy.deepcopy(original); modified[field]=value
                p.write_text(yaml.safe_dump(modified))
                with self.subTest(field=field),self.assertRaises(ValueError): checked_config(p)
            p.write_text(yaml.safe_dump(original))
            (root/'catalog.json').write_text('{}')
            with self.assertRaises(ValueError): checked_config(p)

    def test_raw_access_error_is_actionable_without_downloading_data(self):
        from types import SimpleNamespace
        from huggingface_hub.errors import GatedRepoError
        from puro_repro.download import raw_inventory
        config={'nemotron':{'x':dict(upstream_repo='nvidia/test',observed_revision='a'*40,subset='High-Quality')}}
        api=SimpleNamespace(token=None,list_repo_tree=lambda *a,**k:[SimpleNamespace(size=1,path='High-Quality/part.parquet')])
        with patch('huggingface_hub.get_hf_file_metadata',side_effect=GatedRepoError('denied')):
            with self.assertRaisesRegex(ValueError,'Access denied.*authenticate'):
                raw_inventory(config,api=api)


if __name__ == '__main__':
    unittest.main()
