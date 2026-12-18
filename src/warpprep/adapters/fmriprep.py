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


def _settings():
    motion = os.environ.get("WARPPREP_MOTION", "stock")
    volume = os.environ.get("WARPPREP_VOLUME", "stock")
    if {motion, volume} - {"stock", "cuda"}:
        raise ValueError("Backends must be stock or cuda")
    if motion == "cuda" and not all(os.environ.get(k) for k in (
            "WARPPREP_QUEUE", "WARPPREP_DEVICE_UUID")):
        raise RuntimeError("Set WARPPREP_QUEUE and WARPPREP_DEVICE_UUID")
    if volume == "cuda" and not os.environ.get("WARPPREP_VOLUME_UUID"):
        raise RuntimeError("Set WARPPREP_VOLUME_UUID for local volume processing")
    if os.environ.get("WARPPREP_VERIFY", "0") not in ("0", "1"):
        raise ValueError("WARPPREP_VERIFY must be 0 or 1")
    return motion, volume


def _series(**kwargs):
    from .volume import StreamingSeries
    if os.environ.get("WARPPREP_PIGZ"):
        kwargs["warp_pigz"] = str(Path(os.environ["WARPPREP_PIGZ"]).resolve(strict=True))
    if os.environ.get("WARPPREP_PROFILE") and not os.environ.get("WARPPREP_SLOTS"):
        kwargs["warp_profile"] = str(Path(os.environ["WARPPREP_PROFILE"]).resolve(strict=True))
    return StreamingSeries(
        warp_slots=int(os.environ.get("WARPPREP_SLOTS", "4")),
        warp_threads=int(os.environ.get("WARPPREP_THREADS", "4")),
        warp_uuid=os.environ["WARPPREP_VOLUME_UUID"],
        warp_verify=os.environ.get("WARPPREP_VERIFY", "0") == "1",
        **kwargs,
    )


def build_workflow(config_file, retval):
    """Install adapters during construction of single-echo nodes only."""
    from contextlib import ExitStack
    from unittest.mock import patch
    from fmriprep.workflows.bold import apply, base, fit

    from .nipype import SharedMotion
    from .volume import StreamingSeries

    motion, volume = _settings()
    original = base.init_bold_wf
    native = base.init_bold_native_wf
    skipped = 0
    eligible = 0

    def stream_native(*args, **kwargs):
        # Leave reference-image unwarping in the upstream fitting workflow.
        with patch.object(fit, "ResampleSeries", _series):
            return native(*args, **kwargs)

    def single_echo(*, bold_series, **kwargs):
        nonlocal skipped, eligible
        if len(bold_series) != 1:
            skipped += 1
            config.loggers.workflow.info("WarpPrep keeps multi-echo runs on stock backends")
            return original(bold_series=bold_series, **kwargs)
        with ExitStack() as scope:
            if motion == "cuda":
                scope.enter_context(patch.object(fit, "init_bold_hmc_wf", _motion_workflow))
            if volume == "cuda":
                scope.enter_context(patch.object(base, "init_bold_native_wf", stream_native))
                scope.enter_context(patch.object(apply, "ResampleSeries", _series))
            result = original(bold_series=bold_series, **kwargs)
            if result is not None:
                eligible += 1
            return result

    with patch.object(base, "init_bold_wf", single_echo):
        result = _build_stock(config_file, retval)
    if not retval.get("return_code") and retval.get("workflow") is not None:
        nodes = retval["workflow"]._get_all_nodes()
        count = sum(isinstance(node.interface, SharedMotion) for node in nodes)
        volumes = sum(isinstance(node.interface, StreamingSeries) for node in nodes)
        if eligible and motion == "cuda" and count != eligible:
            retval["return_code"] = 1
            raise RuntimeError("Expected a fresh motion node for every eligible run")
        if eligible and volume == "cuda" and not volumes:
            retval["return_code"] = 1
            raise RuntimeError("No volume nodes for requested streaming backend")
        if not skipped and not eligible and "cuda" in (volume, motion):
            retval["return_code"] = 1
            raise RuntimeError("No recognized BOLD workflow for requested backend")
        config.loggers.workflow.info(
            "WarpPrep graph contains %d motion and %d volume nodes, %d multi-echo bypasses",
            count, volumes, skipped,
        )
    return result


def main():
    from fmriprep.cli.run import main as run

    if version("fmriprep") != "25.2.5":
        raise RuntimeError("This experimental adapter requires fMRIPrep 25.2.5")
    _settings()
    original = upstream.build_workflow
    try:
        upstream.build_workflow = build_workflow
        return run()
    finally:
        upstream.build_workflow = original


if __name__ == "__main__":
    from warpprep.adapters.fmriprep import main as start

    start()
