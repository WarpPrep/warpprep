"""Explicit native-mask routing for a fresh, precomputed fit graph."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import re

import nibabel as nb
import numpy as np


@dataclass(frozen=True)
class MaskBinding:
    """Digests for one acquisition from its trusted original receipts.

    The caller must separately check configuration, metadata, transforms,
    ancillary inputs and acquisition identity before permitting reuse.
    """

    source_sha256: str
    reference_sha256: str
    mask_sha256: str

    def __post_init__(self):
        for value in (self.source_sha256, self.reference_sha256, self.mask_sha256):
            if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
                raise ValueError("Expected lower-case SHA-256 digests")


def _verify(path, digest):
    if not path.is_absolute() or path.is_symlink() or not path.is_file():
        raise ValueError("Expected an absolute path to a regular file")
    h = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    if h.hexdigest() != digest:
        raise ValueError("Native mask binding does not match input bytes")


def attach_native_mask(workflow, *, bold_series, fieldmap_id, mask, binding):
    """Supply a native mask in an unexecuted fMRIPrep 25.2.5 fit graph.

    For one compressed single-echo run without fieldmap correction.
    Provide immutable files and an isolated graph. Discard the graph on error.
    """
    if not isinstance(binding, MaskBinding):
        raise TypeError("A verified mask binding is required")
    if fieldmap_id is not None or len(bold_series) != 1:
        raise ValueError("Only one echo without fieldmap correction is supported")
    source, mask = Path(bold_series[0]), Path(mask)
    prefix, sep, rest = source.name.rpartition("_bold.nii.gz")
    if not prefix or not sep or rest:
        raise ValueError("Expected a compressed BOLD source")
    branch = workflow.get_node("skullstrip_precomp_ref_wf")
    sink = workflow.get_node("regref_buffer")
    graph = workflow._graph
    if branch is None or sink is None or branch not in graph or sink not in graph:
        raise ValueError("Missing precomputed reference branch")
    edge = graph.get_edge_data(branch, sink) or {}
    if (graph.in_degree(branch) or graph.out_degree(branch) != 1 or
            edge.get("connect") != [("outputnode.mask_file", "boldmask")]):
        raise ValueError("Unexpected upstream graph wiring")
    for parent in graph.predecessors(sink):
        if parent is not branch:
            if any(dest == "boldmask" for _, dest in graph[parent][sink]["connect"]):
                raise ValueError("Another branch already supplies the mask")

    reference = Path(sink.inputs.boldref)
    if (reference.name != prefix + "_desc-coreg_boldref.nii.gz" or
            mask != reference.with_name(prefix + "_desc-brain_mask.nii.gz")):
        raise ValueError("Mask and reference must belong to the source run")
    _verify(source, binding.source_sha256)
    _verify(reference, binding.reference_sha256)
    _verify(mask, binding.mask_sha256)
    ref_image, mask_image = nb.load(reference), nb.load(mask)
    if (len(mask_image.shape) != 3 or mask_image.shape != ref_image.shape or
            not np.isfinite(ref_image.affine).all() or
            not np.allclose(mask_image.affine, ref_image.affine, rtol=0, atol=1e-5)):
        raise ValueError("Incompatible reference and mask grids")
    if not np.array_equal(np.unique(np.asanyarray(mask_image.dataobj)), [0, 1]):
        raise ValueError("Expected a nontrivial binary mask")

    workflow.remove_nodes([branch])
    sink.inputs.boldmask = str(mask)
    if branch in graph or sink.inputs.boldmask != str(mask):
        raise RuntimeError("Failed to bind the requested native mask")
    return workflow
