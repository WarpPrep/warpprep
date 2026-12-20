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

Set `WARPPREP_MOTION=cuda` and launch `warpprep-fmriprep` with the usual participant arguments. Set the
worker limit to the number of expected motion nodes. Each exchange temporarily
copies the source and reference. Matrices, receipts and failed inputs remain
private to this directory. A timeout or mismatched receipt fails the job. Review
failed work and use a fresh queue for a retry. Run the original executable with
separate work and output directories to use the unmodified backend.

### Volume resampling

Both backends in the experimental wrapper default to `stock`. To keep
MCFLIRT and enable local CUDA volume resampling, install matching CuPy and
CUDA libraries alongside fMRIPrep 25.2.5. Set `WARPPREP_VOLUME=cuda` and
`WARPPREP_VOLUME_UUID` to the full GPU UUID. Start `warpprep-fmriprep` with
fresh work and output directories. Check the graph counts, eligible volume
node receipts (`_report/warpprep-volume.json`), stage logs and derivative grids.
Changing either backend requires a fresh work directory. Do not share
Nipype caches across versions.

This adapter targets single-echo 4D runs with an ordered rigid series.
The upstream workflow constructs the reference, STC and reconstructed field.
Each target uses a separate composed pull from the source frames.
Multi-echo workflows stay with fMRIPrep. Unsupported interpolation options
return to the original sampler. A missing device, inconsistent transform
series or invalid target field fails the run. Keep the unmodified executable
available for rollback. File outputs are published atomically on Linux
filesystems supporting hard links and directory fsync.

- `WARPPREP_SLOTS` sets 1–8 lanes, default 4. Each lane reuses its own
  pinned buffers and CUDA stream. A fixed per-device pool limit and a
  conservative lane-size admission check bound in-flight allocations.
  Reserve extra host memory for the fixed coordinate transform and reader.
- Make the matching CUDA runtime, NVRTC, cuBLAS and cuBLASLt libraries
  visible inside the workflow environment. Test a matrix multiplication
  and a cubic interpolation there before running a full subject. Device
  selection compares the complete binary driver UUID, including zero bytes.
- `WARPPREP_PIGZ` specifies a local executable for piped gzip. Set
  `WARPPREP_THREADS` for that subprocess, default 4. With no executable
  the writer uses Python gzip. Uncompressed filenames bypass compression.
- `WARPPREP_VERIFY=1` enables a full output readback. By default no
  second output pass runs. The input stream is always read through its end.
- `warpprep.runtime.calibration.calibrate` takes an explicit development
  request, output format, scratch directory, device and compression settings.
  Save its return value as JSON. `WARPPREP_PROFILE` reads that file when
  a manual slot count is absent. Mismatched hardware, code, grid, readback
  or format settings select one lane. No implicit calibration uses study data.
- For multiple independent requests on one host, use
  `warpprep.runtime.series.SeriesPool` under a guarded Python main function.
  Its device indices follow the visible CUDA set. Use one pool per allocation.
  Each process handles a single series at a time. An incomplete batch can
  leave completed files, so validate those before resubmitting remaining
  requests to new output paths.

This is an experimental numerical interface. No performance or interchangeability
claim extends to untested workflows, datasets or software versions.

## Experimental series I/O

The Python series adapter and worker pool accept `decoder="gzip"` and
`prefetch=0` by default. Install the `fast-gzip` extra for
`decoder="isal"`. A positive prefetch depth permits that many queued
frames in addition to active work. Account for the source frame and queue
storage in the host budget. Use the same decoder and depth for calibration.
Changing either invalidates the profile. An unavailable requested decoder or
an invalid gzip trailer on a completed stream fails the request. These options
do not enable a second read of delivered files.

`runtime.fanout.share_frames` hands read-only views to consumers that are
ready together. Supply a fresh buffer per frame and consume each iterator
fully. A slow consumer limits the group. Keep earlier prerequisites on their
own schedule. Consumers are responsible for separate transforms, temporary
files and group publication. Never resample the result of another consumer
to generate a second target.

`io.delivery.derivative_writer` prepares an unscaled little-endian
float32 NIfTI-1 header for a specified output space and repetition time.
Use it only with a known output grid and independently established timing
and unit conventions. After successful close, `publish_compressed` can use
the writer's in-memory receipt to copy the same gzip bytes to a fresh path.
Use a private, single-writer directory and an unchanged file. Receipts do
not validate untrusted inputs or replace a cross-run cache manifest.
The caller remains responsible for comparing all required header fields,
constructing derivative paths and sidecars, and committing the complete
result. Keep the workflow's original writer for unsupported cases.
The workflow adapter does not enable this experimental delivery path.

## Anatomy and surface diagnostics

These optional tools consume completed outputs. They do not launch
reconstruction, infer anatomical ground truth, or alter the workflow.
Provide your own models, templates, software licenses and atlas dictionary.

- `warpprep.core.displacement.Displacement.load(path, source_space="native",
  target_space="template", convention="LPS")` reads a displacement on
  its source grid. Use millimetres. The convention selects vector components.
  Point coordinates always use physical RAS. A point map from native to
  template and a pull map for sampling the native image on a template grid
  have opposite directions. Supply an independently computed reverse field
  for `roundtrip_error`. Do not negate a nonlinear field to invert it.
  The input must already include every transform that the point test needs.
- `warpprep.adapters.anatomy.Parcellation.restore(seg, ref, dictionary)`
  takes a discrete volume in the same scanner coordinate system as a 3D
  reference NIfTI. Supply integer keys including zero. The method maps
  the reference voxel centres into source voxels and uses nearest neighbours.
  Use `check_pairs` for lateralization and `dice` only for homologous
  definitions. Empty pairs return `None`. Keep distinct atlases separate.
- `warpprep.core.surface.Hemisphere` expects matched white and pial
  vertices with common face indices, plus a boolean cortex mask. Run
  `validate()` before using `midpoints(mesh_to_ras)`. A FreeSurfer surface
  may require a surface-RAS to scanner-RAS conversion and an additional
  registration to the required image. Supply these explicitly. Use
  `sample_frame` with the inverse target affine and inspect its support
  mask. This samples single midpoints. It does not perform ribbon averaging.
  Edge incidence, topology and orientation checks do not certify local
  surface accuracy or detect every self-intersection.

### Experimental planar chart diagnostics

`warpprep.core.planar.relax_chart(vertices, faces, initial, iterations=12)`
accepts a triangular disk with a convex boundary. Use the same vertex
order in the native 3D coordinates and the initial planar coordinates
in `[-1,1]^2`. The boundary stays fixed. Either global orientation is
allowed. A folded initialization or disconnected mesh raises an error.

The energy averages half the squared log area ratio and the shape
penalty `s1/s2 + s2/s1 - 2` over native surface area. Here `s1` and
`s2` are the principal stretches after matching total areas. The solver
reuses one sparse factorization and backtracks to keep oriented areas
positive. Inspect the returned coordinates, area ratios, stretch ratios,
energy history and step sizes. A lower objective can coexist with local
distortion. Verify feature recovery, coverage, and geometric quality on
each chart. This optional research helper does not run in the fMRIPrep
adapter or estimate cross-subject correspondence.

### Reference gradient for local squared correlation

`warpprep.core.local_cc.local_squared_correlation(fixed, moving, radius=4)`
expects finite real 3D intensities on a common grid, scaled to [-1, 1].
This CPU reference returns the score at each center, an active mask and
both intensity gradients of the sum of scores. Derivatives include every
overlapping window containing the voxel. Windows stop at the image edge.
A population variance at or below 1e-10 on either side disables a window.
The derivative holds this decision fixed. The objective may jump at that
threshold. Use a consistent intensity scale throughout an experiment.

Set `bounded=True` to restrict work to the current nonzero extent of the
fixed input plus two window radii. The first radius includes all centers
that can see the signal. The second includes every sample needed by those
centers. The returned arrays retain the complete input shape. Recompute
the extent whenever the input changes. Low-variance windows near the
cutoff undergo direct numerical centering in batches.

This is an experimental CPU reference. It does not compute a spatial
warp, field gradient or optimizer update. The workflow and its motion
metric are unchanged.

### Precomputed reference masks

The optional Python helper
`warpprep.adapters.reference.attach_native_mask` connects an existing native
mask to a fresh fMRIPrep 25.2.5 fit graph. It is intended for a single
compressed echo without fieldmap correction. The default CLI is unchanged.

Before calling the helper, verify the original acquisition, configuration,
metadata, transforms and immutable cache. Supply a `MaskBinding` with the
original SHA-256 digests of the source BOLD, coregistration reference and
native mask. The helper checks those bytes, the expected graph edge, file
stems, grids and binary mask. Discard the graph on failure. A consumer
still needs the referenced derivatives and metadata for a complete output.

### Differentiable pull maps

The optional torch modules `warpprep.core.velocity` and
`warpprep.core.tensor_cc` expose physical pull maps, stationary velocity
integration, and a squared local correlation objective with explicit
intensity gradients. They do not load a trained model. Array order is XYZ,
with a trailing vector dimension for displacements in RAS millimeters.
For each output world position x, `Pull(source, target, A)` samples the input
at A(x + d(x)). Matrix A is a physical map from the output space into the
input space. Supply the correct grid convention of the image reader.

`padding="zeros"` uses zero extension before trilinear interpolation.
`padding="half_voxel"` replicates the outer samples within a half voxel
and returns zero outside. Select explicitly when comparing implementations.
Velocity integration uses zero extension for the displacements. A field
from negative time approximates the inverse. Validate support, determinants,
and round trips on the actual grids. Torch CUDA backward accumulation may
vary across executions. These research components require separate geometric
and anatomical validation before any workflow use.

`tensor_local_cc` returns derivatives of the sum over overlapping windows
for the given active set. Pass the two intensity gradients as the upstream
vectors to `torch.autograd.grad` on the sampled images. The score is detached.
Both images must be finite with absolute intensities at most one.
`bounded=True` recomputes the nonzero extent of the fixed image on each
call. Bounds narrow only the statistics. Full output shapes are preserved.

### Single-level velocity refinement

The optional torch function `warpprep.core.refinement.refine_velocity`
takes two prepared XYZ images on separate physical grids. Supply
float64 image tensors in [-1, 1] and a fixed-to-moving RAS affine.
Choose the pyramid, intensity normalization and antialiasing externally.

```python
from warpprep.core.refinement import refine_velocity
from warpprep.core.velocity import Pull, exponentiate

fit = refine_velocity(fixed, moving, fixed_grid, moving_grid, affine,
                      iterations=iterations, max_step_mm=max_step_mm)
shift = exponentiate(fit.velocity, fixed_grid)
plan = Pull(moving_grid, fixed_grid, affine, device=fixed.device)
result = plan(moving, shift)
```

Each accepted halfway evaluation supplies the forward pass for the next
gradient. Rejected trials are discarded. The trace reports every trial
score and the accepted step fraction, with zero denoting rejection.
An optional initial velocity uses RAS millimeters on the fixed grid.
A pyramid should interpolate those components in physical space.
The smoothing kernel uses voxel units. Prefer isotropic fixed grids.
The estimated velocity is detached. Evaluate both transform directions,
overlap and anatomy separately. An improvement in the objective alone
does not establish anatomical correspondence. No workflow default uses
this experimental solver.

### Inspect a sparse set of sampling locations

For a prepared volume request, check a few points before processing a long
time series. The points are in target voxel indices and the returned
locations are in the original source scanner RAS coordinates (millimeters).

```python
from warpprep.adapters.series import prepare
from warpprep.core.geometry import Grid
from warpprep.ops.probes import probe_locations

source, flips, header, plan = prepare(**request)
grid = Grid(source.shape[:3], source.affine)
for frame, ras in probe_locations(plan, grid, flips, sites, frames):
    compare_to_reference(frame, ras)
```

Supply integer XYZ triples in `sites` and zero-based indices in `frames`.
The iterator uses the CPU coordinate composition on just the selected
sites. It shares the static terms across frames and keeps out-of-field
positions. This check requires a prepared plan and an independent reference.
It does not validate the original inputs, the interpolation kernel, or the
Jacobian intensity correction. It leaves the normal write path unchanged.

### Check a field at off-grid points

Choose the interpolation convention that produced the reference positions.
The default for `Displacement.apply(points)` is linear interpolation of
displacements followed by addition to the physical input points. Use
`field.apply(points, interpolation="cubic_coordinates")` for cubic
B-spline interpolation of the full coordinate map. The two operations can
disagree between samples, even for identical displacements at voxel centers.
Both require in-domain scanner RAS positions. This optional point diagnostic
does not change volume resampling, perform grid snapping or extrapolate a
field beyond its domain.

A type-1 LTA stores an affine in physical coordinates. When checking the
direction of a transform loaded by nitransforms, account for the inverse
relationship between the stored matrix and the sampling matrix. The
synthetic regression test checks this direction using a nontrivial rotation
and translation.

### Check injectivity and query an inverse

Call the optional check on a `Displacement` to bind a separate float64
snapshot. Its map is defined by trilinear interpolation of the displacement
on the closed source grid. No other interpolation, extrapolation, resampling
or saved reverse field inherits the result. The check runs only on request.

```python
from warpprep.core.trilinear import verify_trilinear

checked = verify_trilinear(field)
if checked.report.certified:
    answer = checked.inverse(target_ras_mm, tolerance_mm=1e-6)
    valid = answer.converged
    source_ras_mm = answer.points[valid]
```

For source index $i$, physical coordinate $x=o+Li$, and displacement $u$,
the map is $F(x)=x+u(i)$. Inside a cell its physical derivative is
$J=(L+D_i u)L^{-1}$. A single constant matrix $P$ with positive determinant
defines the test. For each cell and each of its eight one-sided corner
derivatives, the check uses the leading principal minors of

$$
L^T \left(\tfrac12(PJ+J^TP^T)-10^{-5}I\right)L .
$$

This symmetric matrix is multi-affine on the cell. It interpolates its
corner matrices by convex combinations, which preserve positive definiteness.
Integration along any segment of the convex grid box gives a strictly
positive inner product between $P(F(x)-F(y))$ and $x-y$ whenever $x\ne y$.
Thus the map is injective there and has positive physical determinant
in each cell interior. Face derivatives may differ across cells.
A left-handed storage grid is valid. Testing only the eight determinants
would miss some folds.

The implementation uses float64 with roundoff margins and no interval
arithmetic. `certified` means the numerical sufficient condition passed.
`reversed` means a negative physical corner determinant beyond the guard
band was found. `inconclusive` covers all other failures, including some
valid maps. The latter two outcomes disable inverse queries.
`min_corner_det` summarizes incident corners only. The three reported
minor minima refer to the congruence in the displayed formula.

The default seed is an affine least-squares fit on a regular subsample,
with translation fallback. An optional `initial` supplies an explicit
source-to-target 4 by 4 affine. The first check uses its inverse linear
part or a supplied 3 by 3 `preconditioner`. A bounded search may change
the test matrix using weak eigenvectors of failed cells. Each proposal
requires a new full scan. This search leaves the point map unchanged.
Set `refine=False` to disable it.

`inverse` solves for each point with damped Newton steps in the source
box. Tolerance applies to the forward residual in mm. At a box face the
solver also requires agreement within a roundoff guard. `InverseStatus`
distinguishes convergence, exclusion by the axis-aligned bounds of the
image, stalled steps and iteration limits. The last two leave image
membership unresolved. Missing points are NaN. Residuals are NaN for
exclusions and describe the last iterate otherwise. A small residual
alone provides no measure of anatomical accuracy.

The implementation requires at least two grid points per axis, grid
extent at most $10^7$ mm per physical axis, affine entries and displacements
up to $10^6$ in magnitude and query coordinates up to $10^9$ mm. Linear
parts and test matrices require singular values in $[10^{-4},10^4]$ and
condition number at most $10^4$. Poor scaling can still be inconclusive.
Use `backend="numpy"` for the reference implementation or build on Linux
with `WARPPREP_FIELD=1` for the optional C++17 kernels and select
`backend="native"`. The default `auto` uses those kernels if present.
`block_size` bounds NumPy scan batches and `chunk_size` controls point
batches. The native scan works one cell at a time. Both paths keep the
same full snapshot in memory.

### Evaluate a separable scalar field on the CPU

An experimental C++17 operator evaluates float32 tensor products without
forming a three-dimensional sparse interpolation matrix. On Linux, enable
it with `WARPPREP_FIELD=1` when building the wheel. This option is independent
of CUDA. Existing workflows do not call the operator automatically.

```python
from warpprep.ops.field import evaluate_field

volume = evaluate_field([(coefficients, (wx, wy, wz))])
```

Supply a finite float32 coefficient volume and three float32 CSR matrices
with strictly increasing column indices in each row. Each matrix maps the
coefficients along one axis to samples on that output axis. Provide additional
levels in accumulation order. Their output grids must match. The caller
defines the physical axes and all boundary conditions. Projection into an
oblique or distorted target grid remains a separate operation.

The loop preserves the order of the tensor factors, columns and levels.
It disables fused multiply-add for this operator. Verify numerical equivalence
against the required reference implementation on the intended platform.

## Fixed native-surface sampling

`warpprep.ops.projection` is an experimental CPU component for a fixed
trilinear sampler. The caller supplies the volume geometry and the independent
surface-to-volume registration. The component has no default workflow hooks.

```python
from warpprep.ops.projection import probe_frames, projection_matrix, project_series

probes = probe_frames(grid)  # (18, Z, Y, X)
# sample_at_depth is the caller's trilinear reference operator.
# Use a fixed vertex order. Each call returns (vertices, channels).
samples = (sample_at_depth(probes, depth) for depth in fractions)
matrix = projection_matrix(grid, samples)
for block in source_blocks:  # (frames, Z, Y, X)
    consume(project_series(grid, matrix, block))  # (frames, vertices)
```

The eight corners of any voxel cell have different XYZ parity triples.
Sampling each parity indicator recovers that corner's interpolation weight.
Three centered ramps locate the cell, a constant channel checks support,
and six signed parity indicators resolve offsets near integer sites. The
matrix averages the separate stencils over equally weighted depths. Keep
all channels in floating point. Provide each depth separately.

Use only with an intensity-independent, trilinear sampling operation. A
successful probe check cannot establish which vertices or transform were
used. Verify coordinates against the source anatomy, check every frame
against the original operator, and fall back on unexpected support or
numerical differences. The sparse representation changes summation order.
Registration, mesh validity, masks, timing metadata and surface file output
remain the caller's responsibility.

Only reuse trusted matrices with identical grid shape, affine, surfaces,
vertex order, thickness, mask policy, registration, depth settings and
sampler build. Invalidate a cache on any change. For very large inputs pass
bounded time blocks, since the application step allocates float64 workspace.

## Contractive displacement chains

A chain retains small displacement fields in evaluation order. Use this
representation when those steps are available and the map between grid points
matters. Evaluating the final positions on a grid and fitting one new field
through them can change both the map and its orientation.

~~~python
import numpy as np
from warpprep import Grid
from warpprep.core.displacement import Displacement
from warpprep.core.layers import ContractiveChain, ContractiveStep

grid = Grid((8, 8, 8), np.eye(4))
u = np.zeros((*grid.shape, 3))
u[..., 0] = np.arange(8)[:, None, None] * 0.02
step = ContractiveStep(Displacement(grid, u, "local", "local"), repetitions=4)
chain = ContractiveChain([step])
sample = chain.apply([[2., 3., 4.]])
back = chain.inverse(sample.points)
usable = back.converged & ~back.extrapolated & ~sample.extrapolated
~~~

- Coordinates and displacement components are RAS millimetres. Consecutive
  named spaces must match. Supply steps in point application order. A
  repeated step stores one immutable field snapshot. Repetition composes
  the function with itself and changes the result.
- The evaluator linearly interpolates the displacement along each axis.
  It clamps the field lookup to the grid box and adds the displacement
  to the original position. The per-point flag records any out-of-grid
  lookup along the forward path. Image support needs its own check.
- The constructor rejects a step unless it can bound the displacement's
  Lipschitz constant below one with a numerical margin. This is sufficient.
  A rejected field may still be injective. The API never shrinks a field
  or splits it into smaller steps.
- The inverse iterates each step in reverse order and then verifies the
  entire forward residual. Check the per-point status before using a row.
  Failed points are NaN. The residual tolerance is measured in the target
  space. Source-coordinate error can be larger.
- Use backend="numpy" for the array implementation. With WARPPREP_FIELD=1
  during installation, backend="native" runs the ordered steps in C++.
  The default "auto" uses the native kernel when available. Both routes
  use double precision for the stored fields and query arithmetic.

For a grid basis B and maximum lengths b of parallel displacement differences,
each directional derivative in a unit physical direction t is bounded by
the sum of b_i times the magnitude of component i of inverse(B) t. This
follows from the convex weights on the four parallel edges in each cell.
The same bound holds under clamping. Maximizing over t gives the maximum
of the norms of inverse(B).T times (sign * b) over the eight sign triples.
The implementation pads edge magnitudes for double precision and checks
both the basis and the stored inverse.

For a bound k < 1, any two points remain at least (1-k) times their
original distance apart. The inverse step solves x = y - u(x) by contraction.
At differentiable points, scaling the displacement continuously from zero
to its final value keeps the Jacobian nonsingular, hence orientation is
positive. Use one-sided derivatives at grid interfaces. This statement
concerns the continuous real-valued representation. Finite precision,
downstream regridding, field-of-view coverage and anatomical accuracy are
separate concerns.

## Monotone trilinear pull maps

`MonotonePull` reads a trilinear grid of **absolute target voxel indices**.
The input array has dtype float32 and shape (X, Y, Z, 3) in domain grid order.
Both grid affines map voxel indices to physical RAS coordinates in millimetres.

~~~python
import numpy as np
from warpprep.core.geometry import Grid
from warpprep.core.monotone import MonotonePull

shape = (5, 6, 7)
domain = Grid(shape, np.eye(4))
target = Grid(shape, np.eye(4))
indices = np.moveaxis(np.indices(shape, dtype=np.float32), 0, -1)
pull = MonotonePull(domain, target, indices,
                    domain_space="template", target_space="acquisition")
sample = pull.apply(np.array([[1.25, 2., 4.]]))
assert pull.report.preserved and sample.supported.all()
np.testing.assert_allclose(sample.points, [[1.25, 2., 4.]])
~~~

The constructor copies the array. By default it returns only if it can
certify the original trilinear function. An inconclusive valid test raises
`AdjustmentRequired` with the report attached. Invalid inputs, an invalid
starting basis and unsupported ranges raise `ValueError`. Set
`coordinate_basis` to propose a 3 by 3 witness in index coordinates.
The default tries a sparse affine fit. Up to four further proposals can
follow unless `refine=False`. The search is heuristic. Every accepted
proposal passes the same integer checks. A failed proof can occur even
for a globally invertible map.

With `allow_adjustment=True`, inspect `report.fraction` and
`report.max_node_change_mm`. For a basis C, grid centre c and input q,
the adjusted function is the convex combination with weight alpha on q
and weight 1 - alpha on q(c) + inv(C)(x - c). This changes the transform
when alpha is below one. The report estimates the largest displacement
change over the box from the grid nodes. A convex combination of node
differences bounds every trilinear difference in each cell.

For each cell corner the algorithm requires the symmetric part of
(1 - alpha) I + alpha C Dq to exceed 2^-16 I in the positive definite
order. Quantization at scale 2^20 includes an extra guard of 6 units for
rounding. The Jacobian in a trilinear cell is a convex combination of its
one-sided corner values. Integrating the lower bound along each segment
in the box proves injectivity. The straight line from the identity to a
matrix with positive definite symmetric part stays nonsingular. The
orientation of C also accounts for both voxel bases so the physical
Jacobian is positive inside each cell. On shared faces use the one-sided
limits. This result covers the specified continuous map on its closed
domain, with no claim of surjectivity onto a target field of view.

Points outside the domain are rejected apart from roundoff near a face.
Target support is reported separately. No guarantee transfers to a new
interpolant, a rasterized composition, rounded output coordinates, or
anatomical correspondence. Use `backend="python"` for the small-grid
reference. For large grids use the optional C++17 CPU implementation
with 128-bit integer support and `WARPPREP_FIELD=1` during build.

## Single-scale symmetric registration

The optional solver refines two maps to a common halfway space. It reuses
the same local statistics in both directions, smooths the increments,
composes each update, then refines the inverse maps. The CPU implementation
uses C++17 and OpenMP. The CUDA implementation keeps all four fields on the
selected device for the duration of a scale.

Build a wheel from a clean source tree on Linux. Set
`WARPPREP_SYMMETRIC=cpu`, `cuda`, or `both` before building. The default
is `off`. CUDA builds require nvcc and accept `WARPPREP_CUDA_ARCH` as a
numeric compute capability. These switches are independent of
`WARPPREP_FIELD` and `WARPPREP_CUDA`. Rebuild without a cached wheel when
changing build options. The backend must be selected on each call.

~~~sh
WARPPREP_SYMMETRIC=cpu python -m pip install --no-cache-dir .
~~~

~~~python
import numpy as np
from warpprep import Grid
from warpprep.ops.symmetric import solve_level

grid = Grid((19, 17, 15), np.eye(4))
z, y, x = np.indices(grid.shape[::-1], dtype=np.float32)
fixed = np.exp(-((x - 8)**2 + (y - 7)**2 + (z - 6)**2) / 30)
moving = np.roll(fixed, 1, axis=2)
result = solve_level(
    fixed, moving, fixed_grid=grid, moving_grid=grid, domain=grid,
    backend="cpu", threads=2, iterations=4, work_units=8,
    stop=lambda step: step.number == 3,
)
assert result.stopped and len(result.history) == 3
~~~

Grids describe voxel indices in XYZ order and map them into RAS millimeters.
Images have float32 storage in ZYX order. Each field has shape (Z, Y, X, 3)
with physical XYZ components in millimeters. The domain must have a signed
diagonal basis. Each source image can have its own oblique grid. Pass
`linear_queue=(A, B, C)` to sample the moving image at `A(B(C(p)))` after
applying its inverse half field. Use homogeneous RAS matrices and preserve
their order. Up to four orientation-preserving linear components are
supported. Inputs must stay unchanged throughout a call.

A host with precomputed inverse bases can pass
`world_to_index_bases=(domain_inverse, fixed_inverse, moving_inverse)`.
Each optional entry is a float64 3 by 3 matrix mapping RAS displacements
to continuous XYZ index offsets. Use `None` to derive an entry from its
grid. Both matrix products with the grid basis must agree with the
identity to within 5e-13 per element. Translation comes from the grid
origin. Reusing the original inverse can preserve exact sample locations
on oblique images where a second inversion introduces rounding.

The host supplies already smoothed images and optional initial half fields.
The operator uses a dense single channel, a radius-four local correlation
window, a discrete Gaussian of variance three in voxel units for updates,
zero field boundary values and no total-field smoothing. A degenerate
covariance receives the unit correlation fallback. Two directional scores
are returned as negative local squared correlation means. The callback
sees scores evaluated before each update and runs after that update.
Returning true ends the scale. Omitting the callback runs the requested
number of steps. The reduction order depends on `work_units`, which controls
the number of z slabs independently of CPU threads. Small floating-point
differences can change the stopping step. Reported workspace bytes cover
the native temporary buffers on the selected backend. Callers must budget
separately for host inputs, output copies and runtime overhead.

The four returned arrays are the fixed and moving maps to the middle and
their respective inverses. The moving map uses the prealigned coordinates.
For a fixed-to-moving pull, apply the fixed map, then the inverse moving
map, then the linear queue. The caller is responsible for preprocessing,
initialization, multiscale adaptation, convergence monitoring, final map
composition and checks of geometric validity. No topology guarantee follows
from convergence. This module is experimental and has no automatic dispatch
from either command-line workflow.
