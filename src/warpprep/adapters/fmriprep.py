"""Opt-in research entry point. The stock executable and installation stay unchanged."""
from importlib.metadata import version
import os
from pathlib import Path

from fmriprep import config  # Initialize the upstream multiprocess context first.
from fmriprep.cli import workflow as upstream

_build_stock = upstream.build_workflow


def _motion_workflow(mem_gb, omp_nthreads, name="bold_hmc_wf"):
    from nipype.interfaces.utility import IdentityInterface
    from nipype.pipeline.engine import Node
    from niworkflows.engine.workflows import LiterateWorkflow

    from .nipype import SharedMotion

    wf = LiterateWorkflow(name=name)
    wf.__desc__ = (
        "Rigid motion was estimated relative to the original BOLD reference "
        "using the experimental two-scale WarpPrep solver. "
    )
    inputs = ("bold_file", "raw_ref_image")
    source = Node(IdentityInterface(fields=list(inputs)), name="inputnode")
    result = Node(IdentityInterface(fields=["xforms"]), name="outputnode")
    solver = Node(SharedMotion(
        exchange=str(Path(os.environ["WARPPREP_QUEUE"]).resolve(strict=True)),
        expected_uuid=os.environ["WARPPREP_DEVICE_UUID"],
    ), name="warp_motion", mem_gb=max(0.3, mem_gb), n_procs=1)
    for field in inputs:
        wf.connect(source, field, solver, field)
    wf.connect(solver, "transforms", result, "xforms")
    return wf


def build_workflow(config_file, retval):
    """This importable target executes inside the actual workflow-building process."""
    from fmriprep.workflows.bold import fit

    from .nipype import SharedMotion

    stock = fit.init_bold_hmc_wf
    try:
        fit.init_bold_hmc_wf = _motion_workflow
        result = _build_stock(config_file, retval)
    finally:
        fit.init_bold_hmc_wf = stock
    if not retval.get("return_code") and retval.get("workflow") is not None:
        nodes = retval["workflow"]._get_all_nodes()
        count = sum(isinstance(node.interface, SharedMotion) for node in nodes)
        if not count or any(node.name == "mcflirt" for node in nodes):
            retval["return_code"] = 1
            raise RuntimeError("Expected fresh WarpPrep motion nodes, without stock HMC")
        config.loggers.workflow.info("WarpPrep graph contains %d motion nodes", count)
    return result


def main():
    from fmriprep.cli.run import main as run

    if version("fmriprep") != "25.2.5":
        raise RuntimeError("This experimental adapter requires fMRIPrep 25.2.5")
    if not os.environ.get("WARPPREP_QUEUE") or not os.environ.get("WARPPREP_DEVICE_UUID"):
        raise RuntimeError("Set WARPPREP_QUEUE and WARPPREP_DEVICE_UUID")
    original = upstream.build_workflow
    try:
        upstream.build_workflow = build_workflow
        return run()
    finally:
        upstream.build_workflow = original


if __name__ == "__main__":
    from warpprep.adapters.fmriprep import main as start

    start()
