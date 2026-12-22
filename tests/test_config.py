"""Configuration checks for Ahmad Ismail and Omar Beainy."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from src.config import load_config


class ConfigTests(unittest.TestCase):
    def test_defaults(self):
        for name in ('original', 'sliding', 'mixed'):
            self.assertEqual(load_config(name), dict(experiment=name, epochs=15,
                             batch_size=32, learning_rate=.025, seeds=[1, 2, 3]))

    def test_variants(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)/'variant.json'
            data = dict(load_config('sliding'), epochs=5, seeds=[7])
            path.write_text(json.dumps(data))
            self.assertEqual(load_config(None, path), data)
            self.assertRaises(ValueError, load_config, 'mixed', path)
            self.assertEqual(load_config('sliding')['epochs'], 15)

    def test_invalid_values(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)/'invalid.json'
            for update in [dict(epochs=0), dict(batch_size=True), dict(seeds=[]),
                           dict(seeds=[1, 1]), dict(learning_rate=-1), dict(typo=3)]:
                path.write_text(json.dumps(dict(load_config('original'), **update)))
                self.assertRaises(ValueError, load_config, None, path)
