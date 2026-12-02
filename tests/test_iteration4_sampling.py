import tempfile
import unittest
from pathlib import Path

import pandas as pd


class SamplingTests(unittest.TestCase):
    def test_dev_roundtrip_and_reproducibility(self):
        from src.sampling import generate_sample, verify_sample
        with tempfile.TemporaryDirectory(dir='/Users/chubi/.hermes/cache/scratch') as d:
            d = Path(d)
            raw, sample, manifest = (d / x for x in ('raw.csv', 'sample.csv', 'manifest.json'))
            pd.DataFrame({' shares ': [100, 1400] * 20, ' text ': [f'x{i}' for i in range(40)]}).to_csv(raw, index=False)
            result = generate_sample(raw, sample, manifest, mode='DEV', seed=7319)
            frame = verify_sample(raw, sample, manifest, expected_mode='DEV', expected_seed=7319)
            self.assertEqual(frame.index.name, 'source_row_id')
            self.assertEqual(frame.index.tolist(), result['source_row_ids'])
            before = sample.read_bytes(), manifest.read_bytes()
            generate_sample(raw, sample, manifest, mode='DEV', seed=7319)
            self.assertEqual(before, (sample.read_bytes(), manifest.read_bytes()))

    def test_official_group_confirmation_and_dev_relabel(self):
        from src.sampling import generate_sample, verify_sample
        with tempfile.TemporaryDirectory(dir='/Users/chubi/.hermes/cache/scratch') as tmp:
            d = Path(tmp)
            raw, sample, manifest = (d / x for x in ('raw.csv', 'sample.csv', 'manifest.json'))
            pd.DataFrame({'shares': [0, 1400] * 30}).to_csv(raw, index=False)
            for group, seed, confirmed in [(20, 20, False), (20, 7319, True), (None, 20, True)]:
                with self.subTest(group=group, seed=seed, confirmed=confirmed), self.assertRaises(ValueError):
                    generate_sample(raw, sample, manifest, mode='OFFICIAL', seed=seed, group_number=group, group_confirmed=confirmed)
            generate_sample(raw, sample, manifest, mode='DEV', seed=20)
            with self.assertRaises(ValueError):
                verify_sample(raw, sample, manifest, expected_mode='OFFICIAL', expected_seed=20, expected_group_number=20, group_confirmed=True)
            sample.unlink(); manifest.unlink()
            generate_sample(raw, sample, manifest, mode='OFFICIAL', seed=20, group_number=20, group_confirmed=True)
            with self.assertRaises(ValueError):
                verify_sample(raw, sample, manifest, expected_mode='OFFICIAL', expected_seed=20, expected_group_number=20)
            self.assertEqual(len(verify_sample(raw, sample, manifest, expected_mode='OFFICIAL', expected_seed=20, expected_group_number=20, group_confirmed=True)), 48)

    def test_manifest_and_sample_tampering(self):
        import json
        from src.sampling import generate_sample, verify_sample
        with tempfile.TemporaryDirectory(dir='/Users/chubi/.hermes/cache/scratch') as tmp:
            d = Path(tmp)
            raw, sample, manifest = (d / x for x in ('raw.csv', 'sample.csv', 'manifest.json'))
            pd.DataFrame({'shares': [10, 1400] * 30, 'text': [str(i) for i in range(60)]}).to_csv(raw, index=False)
            generate_sample(raw, sample, manifest, mode='DEV', seed=7319)
            original, original_sample = manifest.read_bytes(), sample.read_bytes()
            for key in json.loads(original):
                data = json.loads(original); del data[key]
                manifest.write_text(json.dumps(data))
                with self.subTest(missing=key), self.assertRaises(ValueError):
                    verify_sample(raw, sample, manifest, expected_mode='DEV', expected_seed=7319)
            for key, value in [('source_row_ids', [0]), ('seed', 20), ('mode', 'OFFICIAL'), ('sample_size', 1), ('extra', 'x')]:
                data = json.loads(original); data[key] = value
                manifest.write_text(json.dumps(data))
                with self.subTest(changed=key), self.assertRaises(ValueError):
                    verify_sample(raw, sample, manifest, expected_mode='DEV', expected_seed=7319)
            manifest.write_bytes(original)
            with self.assertRaises(ValueError):
                verify_sample(raw, sample, manifest, expected_mode='DEV', expected_seed=20)
            sample.write_bytes(original_sample.replace(b'1400', b'1401', 1))
            with self.assertRaises(ValueError):
                verify_sample(raw, sample, manifest, expected_mode='DEV', expected_seed=7319)
            sample.write_bytes(original_sample)
            raw.write_bytes(raw.read_bytes() + b'\n')
            with self.assertRaises(ValueError):
                verify_sample(raw, sample, manifest, expected_mode='DEV', expected_seed=7319)

    def test_existing_files_are_not_overwritten(self):
        from src.sampling import generate_sample
        with tempfile.TemporaryDirectory(dir='/Users/chubi/.hermes/cache/scratch') as tmp:
            d = Path(tmp)
            raw, sample, manifest = (d / x for x in ('raw.csv', 'sample.csv', 'manifest.json'))
            pd.DataFrame({'shares': [0, 1400] * 20}).to_csv(raw, index=False)
            sample.write_bytes(b'keep')
            with self.assertRaises(FileExistsError):
                generate_sample(raw, sample, manifest, mode='DEV', seed=7319)
            self.assertEqual(sample.read_bytes(), b'keep')
            self.assertFalse(manifest.exists())
            sample.unlink(); manifest.write_bytes(b'keep manifest')
            with self.assertRaises(FileExistsError):
                generate_sample(raw, sample, manifest, mode='DEV', seed=7319)
            self.assertFalse(sample.exists())
            self.assertEqual(manifest.read_bytes(), b'keep manifest')

    def test_official_rejects_wrong_seed_and_forged_row_ids(self):
        import hashlib
        import json
        from src.sampling import generate_sample, verify_sample
        with tempfile.TemporaryDirectory(dir='/Users/chubi/.hermes/cache/scratch') as tmp:
            d = Path(tmp)
            raw, sample, manifest = (d / x for x in ('raw.csv', 'sample.csv', 'manifest.json'))
            pd.DataFrame({'shares': [0, 1400] * 30}).to_csv(raw, index=False)
            generate_sample(raw, sample, manifest, mode='OFFICIAL', seed=20, group_number=20, group_confirmed=True)
            with self.assertRaises(ValueError):
                verify_sample(raw, sample, manifest, expected_mode='OFFICIAL', expected_seed=21,
                              expected_group_number=20, group_confirmed=True)
            frame = pd.read_csv(sample)
            replacement = next(i for i in range(60) if i not in set(frame.source_row_id))
            frame.loc[0, 'source_row_id'] = replacement
            frame.to_csv(sample, index=False)
            altered = json.loads(manifest.read_text())
            altered['source_row_ids'][0] = replacement
            altered['sample_sha256'] = hashlib.sha256(sample.read_bytes()).hexdigest()
            manifest.write_text(json.dumps(altered))
            with self.assertRaises(ValueError):
                verify_sample(raw, sample, manifest, expected_mode='OFFICIAL', expected_seed=20,
                              expected_group_number=20, group_confirmed=True)

    def test_invalid_source_and_split_order(self):
        from sklearn.model_selection import train_test_split
        from src.sampling import generate_sample, verify_sample
        with tempfile.TemporaryDirectory(dir='/Users/chubi/.hermes/cache/scratch') as tmp:
            d = Path(tmp)
            raw, sample, manifest = (d / x for x in ('raw.csv', 'sample.csv', 'manifest.json'))
            for bad in (-1, float('inf'), float('nan'), 'invalid'):
                pd.DataFrame({'shares': [0, 1400] * 20 + [bad]}).to_csv(raw, index=False)
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    generate_sample(raw, sample, manifest, mode='DEV', seed=7319)
            pd.DataFrame({'shares': [0, 1400] * 20, 'source_row_id': range(40)}).to_csv(raw, index=False)
            with self.assertRaises(ValueError):
                generate_sample(raw, sample, manifest, mode='DEV', seed=7319)
            source = pd.DataFrame({'shares': [0, 1399, 1400, 1401] * 10})
            source.to_csv(raw, index=False)
            generate_sample(raw, sample, manifest, mode='DEV', seed=7319)
            result = verify_sample(raw, sample, manifest, expected_mode='DEV', expected_seed=7319)
            expected, _ = train_test_split(source, train_size=.8, stratify=source.shares >= 1400, random_state=7319)
            self.assertEqual(result.index.tolist(), expected.index.tolist())
            self.assertEqual(result.is_popular.tolist(), (expected.shares >= 1400).astype(int).tolist())


if __name__ == '__main__':
    unittest.main()
