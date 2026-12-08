"""Offline publication checks: deterministic packaging, tampering, and accidental extra files."""

import argparse
import contextlib
import copy
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location('rebuild', Path(__file__).with_name('rebuild.py'))
rebuild = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rebuild)


class PackagingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.lock = copy.deepcopy(json.loads((rebuild.HERE / 'sources.json').read_text()))
        self.tool = self.root / 'tool'
        self.tool.mkdir()
        (self.tool / 'Apache-2.0.txt').write_bytes((rebuild.HERE / 'Apache-2.0.txt').read_bytes())
        for model in self.lock['models'].values():
            for name, item in model['files'].items():
                path = self.root / 'sources' / model['source_repo'] / model['source_revision'] / item['source_path']
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(('fixture ' + item['source_path']).encode())
                item.update(rebuild.digest(path))
        (self.tool / 'sources.json').write_text(json.dumps(self.lock))
        self.args = argparse.Namespace(output=self.root / 'staging', cache_dir=self.root / 'cache',
                                       source_cache=self.root / 'sources', offline=True, verify_only=False)

    def run_builder(self):
        with patch.object(rebuild, 'HERE', self.tool), contextlib.redirect_stdout(io.StringIO()):
            rebuild.rebuild(self.args)

    def test_rebuild_is_byte_identical_and_verifies_exact_inventory(self):
        self.run_builder()
        first = {p.relative_to(self.args.output): p.read_bytes()
                 for p in self.args.output.rglob('*') if p.is_file()}
        self.run_builder()
        self.assertEqual(first, {p.relative_to(self.args.output): p.read_bytes()
                                 for p in self.args.output.rglob('*') if p.is_file()})
        self.args.verify_only = True
        self.run_builder()
        manifest = json.loads(first[Path('manifest.json')])
        for model in manifest['models'].values():
            self.assertEqual(model['total_bytes'], sum(f['size'] for f in model['files'].values()))
        for path, data in first.items():
            if path.name == 'README.md':
                self.assertIn(b'license_link: https://', data)
        (self.args.output / 'unreviewed-weights.bin').write_bytes(b'unknown')
        with self.assertRaisesRegex(ValueError, 'Unexpected staging files'):
            self.run_builder()

    def test_corrupt_source_never_downloads_a_replacement(self):
        model = self.lock['models']['julia-1']
        path = self.args.source_cache / model['source_repo'] / model['source_revision'] / 'model.safetensors'
        path.write_bytes(b'wrong weights')
        with patch.object(rebuild.urllib.request, 'urlopen') as network:
            with self.assertRaisesRegex(ValueError, 'Integrity mismatch'):
                self.run_builder()
            network.assert_not_called()

    def test_staged_metadata_and_weights_cannot_be_silently_modified(self):
        self.run_builder()
        self.args.verify_only = True
        weights = self.args.output / 'julia-1/model.safetensors'
        original = weights.read_bytes()
        weights.write_bytes(bytes([original[0] ^ 1]) + original[1:])
        with self.assertRaisesRegex(ValueError, 'Integrity mismatch'):
            self.run_builder()
        weights.write_bytes(original)
        (self.args.output / 'julia-1/NOTICE').write_text('missing attribution')
        with self.assertRaisesRegex(ValueError, 'Generated file differs'):
            self.run_builder()

    def test_staging_inside_repository_is_rejected(self):
        self.args.output = rebuild.REPO / 'accidental-weight-staging'
        with self.assertRaisesRegex(ValueError, 'outside the source repository'):
            self.run_builder()

    def test_unreviewed_model_and_moving_revision_are_rejected(self):
        self.lock['models']['julia-1-q8'] = self.lock['models']['julia-1']
        (self.tool / 'sources.json').write_text(json.dumps(self.lock))
        with self.assertRaisesRegex(ValueError, 'three approved unquantized'):
            self.run_builder()
        del self.lock['models']['julia-1-q8']
        self.lock['models']['julia-1']['source_revision'] = 'main'
        (self.tool / 'sources.json').write_text(json.dumps(self.lock))
        with self.assertRaisesRegex(ValueError, 'pinned commit'):
            self.run_builder()


if __name__ == '__main__':
    unittest.main()
