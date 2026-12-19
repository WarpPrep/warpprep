from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import nibabel as nb
import numpy as np

from warpprep.adapters.reference import MaskBinding, attach_native_mask


class GraphMaskTest(unittest.TestCase):
    def setUp(self):
        try:
            from nipype.interfaces.utility import IdentityInterface
            from nipype.pipeline.engine import Node, Workflow
        except ImportError:
            self.skipTest("Nipype is optional")
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name).resolve()
        self.source = base / "scan_bold.nii.gz"
        self.ref = base / "scan_desc-coreg_boldref.nii.gz"
        self.mask = base / "scan_desc-brain_mask.nii.gz"
        self.voxels = np.zeros((3, 4, 5), np.uint8)
        self.voxels[1] = 1
        nb.save(nb.Nifti1Image(self.voxels[..., None], np.eye(4)), self.source)
        nb.save(nb.Nifti1Image(self.voxels, np.eye(4)), self.mask)
        nb.save(nb.Nifti1Image(self.voxels * 3, np.eye(4)), self.ref)
        self.graph = Workflow(name="fit")
        self.branch = Workflow(name="skullstrip_precomp_ref_wf")
        self.branch.add_nodes([Node(IdentityInterface(fields=["mask_file"]), name="outputnode")])
        self.sink = Node(IdentityInterface(fields=["boldref", "boldmask"]), name="regref_buffer")
        self.sink.inputs.boldref = str(self.ref)
        self.graph.connect(self.branch, "outputnode.mask_file", self.sink, "boldmask")

    def binding(self):
        return MaskBinding(*(sha256(p.read_bytes()).hexdigest()
                             for p in (self.source, self.ref, self.mask)))

    def apply(self, **overrides):
        args = dict(bold_series=[self.source], fieldmap_id=None, mask=self.mask,
                    binding=self.binding())
        return attach_native_mask(self.graph, **{**args, **overrides})

    def test_one_use(self):
        self.assertIs(self.apply(), self.graph)
        self.assertEqual(self.sink.inputs.boldmask, str(self.mask))
        self.assertNotIn(self.branch, self.graph._graph)
        with self.assertRaises(ValueError):
            self.apply()

    def test_reject_before_edit(self):
        for changes in (dict(fieldmap_id="encoding"), dict(bold_series=[]),
                        dict(bold_series=[self.source] * 2), dict(mask=self.ref),
                        dict(binding=MaskBinding(*(["0" * 64] * 3)))):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.apply(**changes)
            self.assertIn(self.branch, self.graph._graph)

    def test_corrupt_file(self):
        for path in (self.ref, self.mask, self.source):
            with self.subTest(name=path.name):
                original = path.read_bytes()
                binding = self.binding()
                path.write_bytes(original + b"mismatch")
                with self.assertRaisesRegex(ValueError, "input bytes"):
                    self.apply(binding=binding)
                self.assertIn(self.branch, self.graph._graph)
                path.write_bytes(original)

    def test_reject_incompatible_data(self):
        for voxels, affine in ((self.voxels, np.diag([2, 1, 1, 1])),
                               (self.voxels[..., None], np.eye(4)),
                               (self.voxels * 2, np.eye(4)), (self.voxels * 0, np.eye(4))):
            nb.save(nb.Nifti1Image(voxels, affine), self.mask)
            with self.assertRaises(ValueError):
                self.apply()
            self.assertIn(self.branch, self.graph._graph)

    def test_branch_is_shared(self):
        from nipype.interfaces.utility import IdentityInterface
        from nipype.pipeline.engine import Node
        other = Node(IdentityInterface(fields=["mask"]), name="consumer")
        self.graph.connect(self.branch, "outputnode.mask_file", other, "mask")
        with self.assertRaisesRegex(ValueError, "wiring"):
            self.apply()
        self.assertIn(self.branch, self.graph._graph)


class TestBinding(unittest.TestCase):
    def test_bad_digest(self):
        for bad in ("", "x" * 64, "0" * 63, None):
            with self.assertRaises(ValueError):
                MaskBinding(bad, "0" * 64, "0" * 64)
