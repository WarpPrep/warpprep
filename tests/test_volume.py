import importlib.util
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import nibabel as nb
import numpy as np


@unittest.skipUnless(importlib.util.find_spec("fmriprep"), "fMRIPrep not installed")
class TestVolume(unittest.TestCase):
    def test_entry(self):
        from warpprep.adapters.fmriprep import _series, _settings
        with patch.dict(os.environ, {"WARPPREP_MOTION": "stock", "WARPPREP_VOLUME": "cuda"},
                        clear=True):
            with self.assertRaises(RuntimeError):
                _settings()
            os.environ["WARPPREP_VOLUME_UUID"] = "placeholder"
            self.assertEqual(_settings(), ("stock", "cuda"))
            obj = _series(jacobian=False)
            self.assertFalse(obj.inputs.warp_verify)
            self.assertEqual(obj.inputs.warp_slots, 4)
            os.environ["WARPPREP_VERIFY"] = "1"
            self.assertTrue(_series(jacobian=False).inputs.warp_verify)
            os.environ["WARPPREP_VOLUME"] = "invalid"
            with self.assertRaises(ValueError):
                _settings()

    def test_reject_unsupported(self):
        from warpprep.adapters.volume import eligibility
        with tempfile.TemporaryDirectory() as d:
            path = str(Path(d) / "ref.nii")
            nb.save(nb.Nifti1Image(np.eye(3)[:, :, None], np.eye(4)), path)
            self.assertIsNotNone(eligibility({"in_file": path}))
            self.assertEqual(eligibility(dict(transforms=["identity"], in_file=path,
                                              ref_file=path)), "unsupported dimensions")
            self.assertEqual(eligibility(dict(transforms=["identity"], inverse=[True])),
                             "inverse requested")

    def test_execution_record_survives_node_cleanup(self):
        import json
        from types import SimpleNamespace
        from nipype.pipeline.engine.utils import clean_working_directory
        from warpprep.adapters.volume import StreamingSeries, _save_receipt

        with tempfile.TemporaryDirectory() as d:
            series = StreamingSeries()
            outputs = series._outputs()
            keep = Path(d) / "out.nii"
            keep.touch()
            outputs.out_file = str(keep)
            discard = Path(d) / "unlisted.json"
            discard.touch()
            stats = dict(backend="cuda", nframes=2)
            _save_receipt(SimpleNamespace(cwd=d), stats)
            config = {"execution": dict(remove_unnecessary_outputs=True, keep_inputs=False)}
            clean_working_directory(outputs, d, series.inputs, ["out_file"], config)
            self.assertTrue(keep.exists())
            self.assertFalse(discard.exists())
            receipt = Path(d) / "_report" / "warpprep-volume.json"
            self.assertEqual(json.loads(receipt.read_text()), stats)
