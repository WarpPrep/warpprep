import json
from pathlib import Path
import tempfile
import unittest

from warpprep.runtime.calibration import lookup, select_slots


class TestCalibration(unittest.TestCase):
    def test_select(self):
        self.assertEqual(select_slots({1: [4, 4], 2: [3, 5], 4: [3.9, 3.95]}), 1)
        self.assertEqual(select_slots({1: [4, 4], 2: [3, 3.1], 4: [2.98, 3]}), 2)
        with self.assertRaises(ValueError):
            select_slots({1: [3, 4], 2: [2]})

    def test_mismatch(self):
        key = dict(verify=False, output_gz=True)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "profile.json"
            p.write_text(json.dumps(dict(key=key, seconds={1: [4, 4], 2: [3, 3]})))
            self.assertEqual(lookup(p, key), 2)
            for k in key:
                self.assertEqual(lookup(p, {**key, k: not key[k]}), 1)
