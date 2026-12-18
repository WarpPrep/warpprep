"""Optional Nipype interface for a trusted, separately provisioned CUDA queue."""
import json
import os
from pathlib import Path
import tempfile
import time

import nibabel as nib
from nipype.interfaces.base import (
    BaseInterfaceInputSpec, File, SimpleInterface, TraitedSpec, traits,
)

from ..core.geometry import Grid
from ..runtime.exchange import submit_shared
from .itk import serialize_pulls


class _Inputs(BaseInterfaceInputSpec):
    bold_file = File(exists=True, mandatory=True, copyfile=False)
    raw_ref_image = File(exists=True, mandatory=True, copyfile=False)
    exchange = traits.Str(mandatory=True)
    expected_uuid = traits.Str(mandatory=True)


class _Outputs(TraitedSpec):
    transforms = File(exists=True)


class SharedMotion(SimpleInterface):
    """Use a workflow-provided reference, before STC. Export no corrected series."""

    input_spec = _Inputs
    output_spec = _Outputs

    def _run_interface(self, runtime):
        started = time.monotonic()
        image = nib.load(self.inputs.bold_file)
        grid = Grid(image.shape[:3], image.affine)
        root = Path(self.inputs.exchange)
        output = Path(runtime.cwd) / "motion.txt"
        with tempfile.TemporaryDirectory(dir=runtime.cwd) as work:
            dest = Path(work) / "motion"
            ack = submit_shared(root, self.inputs.bold_file, self.inputs.raw_ref_image,
                                dest, expected_uuid=self.inputs.expected_uuid)
            stage = Path(work) / "motion.txt"
            error = serialize_pulls(dest / "poses.npz", stage, image.shape[3], grid)
            stage.replace(output)
            record = dict(worker=ack, export_corner_mm=error, node_pid=os.getpid(),
                          elapsed=time.monotonic() - started, cwd=str(runtime.cwd),
                          interface=type(self).__name__, source=self.inputs.bold_file,
                          reference=self.inputs.raw_ref_image)
            (root / ack["job"] / "export.json").write_text(json.dumps(record, indent=2))
        self._results["transforms"] = str(output)
        return runtime
