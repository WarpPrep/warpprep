# WarpPrep

WarpPrep is research software for MRI preprocessing. The first component estimates
a six-degree-of-freedom rigid transform for each fMRI volume on its native grid.
It uses precomputed reference gradients and a fused CUDA solver at two scales.

## Build

The geometry types and CPU-only tests require Python 3.10 or later.

```sh
python -m pip install .
python -m unittest discover -s tests -v
```

Motion estimation additionally requires an NVIDIA GPU, a compatible CUDA-enabled
PyTorch installation and nvcc. Install PyTorch for the target driver first.
Build with an architecture supported by the local toolkit, such as 89 for Ada.

```sh
WARPPREP_CUDA=1 WARPPREP_CUDA_ARCH=89 python -m pip install --no-cache-dir .
WARPPREP_TEST_CUDA=1 python -m unittest discover -s tests -v
```

The CUDA build contains a native shared library. The pure Python build supports
geometry and I/O only. An unavailable backend raises an error. Use full FP32
matrix multiplication when preparing the reference.

## Estimate motion

```sh
warpprep motion input.nii.gz outputs --reference-index 8 --batch 24
warpprep motion input.nii.gz alternative --reference reference.nii.gz --write-corrected
```

The output directory must be new. Input is one 4D NIfTI with an orthogonal,
nonsingular spatial grid. Image units should be millimeters. Unspecified spatial
units are assumed to be millimeters and recorded in the receipt. A reference
image must share the input grid. Indexing starts at zero, with the ninth frame
used by default. Only an internal reference receives an exact identity transform.

- `poses.npz` contains numeric arrays and strings readable with `allow_pickle=False`.
  `pull_ras[t]` maps a reference point in scanner RAS millimeters to its sampling
  location in moving frame `t`. With source and target voxel-to-RAS affines
  `A_src` and `A_dst`, the sampling matrix is `inv(A_src) @ pull_ras[t] @ A_dst`.
- `receipt.json` describes the grid, reference, backend and sampling convention.
- `corrected.nii` is an optional trilinear native-space preview. Downstream
  resampling should consume the original frames and their transforms.

The default sampling phase anchors the stride to anatomical LAS directions.
`--sampling stored` anchors it to file indices for legacy comparisons.
`--mode base` uses two coarse and two fine updates. The experimental `gate`
option recomputes limit-reaching frames with a larger motion budget.
A limit flag does not establish a physical motion ground truth.

## Python

```python
from warpprep.api import register
from warpprep.runtime import Runtime

with Runtime(workers=1, max_pending=2) as runtime:
    future = runtime.submit(register, "input.nii.gz", "outputs", batch=24)
    poses = future.result()
```

Execution is bounded by the number of pending jobs. The current reader decodes a
full scan into host memory and stages batches on the device. Size jobs accordingly.
The tests generate temporary synthetic inputs. No study data are distributed.
This is an experimental motion component. Full preprocessing, clinical suitability
and generalization across scanners require separate evaluation.

## Experimental workflow adapter

The optional command `warpprep-fmriprep` is limited to the fMRIPrep 25.2.5
workflow interface. It requires the upstream distribution, its dependencies,
templates and valid licenses, installed separately. Use a fresh work directory
and do not supply existing motion derivatives. The wrapper substitutes a Nipype
motion node inside the workflow-building process. Standard `fmriprep` is unchanged.
The workflow reference and frame order are preserved. Each run exports one ITK
transform list in reference-to-moving sampling convention. Downstream corrections
stay with the original workflow. This is a research integration. Relative image
scores can change sign with interpolation order. No clinical validation is implied.

For two trusted Linux workers, use the same package version and a new restricted
shared directory per run. A plain Python wheel suffices on the workflow host.
Build the CUDA wheel on the worker. Set CUDA_VISIBLE_DEVICES to one full device
UUID. Provide WARPPREP_QUEUE on both hosts and set WARPPREP_DEVICE_UUID on the
workflow host to the same UUID. For a single BOLD run, start the worker with

```sh
python -c 'import os; from warpprep.runtime.exchange import serve; serve(os.environ["WARPPREP_QUEUE"], limit=1, idle_timeout=7200)'
```

Then launch `warpprep-fmriprep` with the usual participant arguments. Set the
worker limit to the number of expected motion nodes. Each exchange temporarily
copies the source and reference. Matrices, receipts and failed inputs remain
private to this directory. A timeout or mismatched receipt fails the job. Review
failed work and use a fresh queue for a retry. Run the original executable with
separate work and output directories to use the unmodified backend.
