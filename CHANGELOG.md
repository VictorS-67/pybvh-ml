# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Breaking changes

- **Python 3.9 is no longer supported; the minimum is now Python 3.10.** Python 3.9 reached its end of life in October 2025. `requires-python` is now `>=3.10`, the 3.9 classifier is gone, and the test matrix starts at 3.10.

## [0.6.0] - 2026-08-06

Per-joint and per-node **position streams**. Until now pybvh-ml transformed rotations only — `joint_rot` was always a rotation array and `root_pos` the single positional array anywhere in the library, which excluded most of skeleton action recognition (ST-GCN, CTR-GCN, PySKL consume joint *positions* almost exclusively) and half of motion generation. `MotionArrays` now carries `joint_pos` and `node_pos` beside `joint_rot`, every augmentation transforms them, `preprocess_directory` stores them, and the packers take a `streams=` that names what goes into the tensor — so `pack_to_ctv(arrays, streams=("joint_pos",))` is `(3, T, J)`, the canonical ST-GCN input, with `skeleton_info["edges"]` indexing its vertices one-to-one. This is purely additive: the default `streams` is byte-identical to 0.5.0's output, and no existing call site changes.

### Added

- **`MotionArrays.joint_pos` / `.node_pos` / `.position_centering`.** `joint_pos` is `(F, J, 3)`, index-aligned with `joint_rot`; `node_pos` is `(F, N, 3)` and includes end sites — fingertips, toe tips, head top — so it pairs with `get_edge_list(bvh, include_end_sites=True)`, which we already shipped and previously had no data to feed. Carrying both is redundant (`node_pos[:, joint_idx >= 0]` *is* `joint_pos`) and only `joint_pos` shares a vertex axis with `joint_rot`; the docstring says pick one. Validation gained shared-`J` between `joint_rot` and `joint_pos`, `N >= J` when both spaces are present, and the new `present_streams` property.
  - **`position_centering` is the frame the positions are in** — `"world"` (same frame as `root_pos`), `"skeleton"` (root at the origin every frame, what NTU-style pipelines feed a model), or `"first"` (pybvh's ground-plane centering) — and it travels **with the arrays**, not only with the dataset, because at least one step's correctness depends on it. Under `"world"`, jittering `root_pos` while leaving the positions alone leaves the two streams inconsistent, and under `streams=("joint_pos",)` — where `root_pos` is not packed at all — it degrades into a silent no-op augmentation the model never sees.
  - **`None` is legal and fails at use, not at construction.** The two directions are not symmetric: a centering with no positions to describe raises, but positions with an undeclared frame are an honest state, and most of the surface (mirror, speed perturbation, dropout, keypoint jitter, `rotate_vertical`, `pack_to_*(center_root=False)`) is correct without knowing it. Only `add_root_position_noise`, the FK refresh, and `pack_to_*(center_root=True)` raise. Requiring a declaration up front would make those raises dead code and invite a guessed `"world"` from someone who does not know. Everything *this library* writes records it.
  - **`MotionArrays.from_bvh` gained `include_positions` / `position_space` / `position_centering`**, and `representation` is now optional (`None` for a positions-only clip), so the standalone extract → augment → pack journey never hand-assembles the container.
- **Stream declarations, and the coherence rule they enforce.** *A step must handle every stream the sample carries, or refuse it; a pipeline never carries a stream a step left behind.* New public `@handles_streams(...)` decorator and `stream_support(fn)` reader. All four geometric steps plus both noise functions handle every stream; only the two keypoint-jitter functions decline anything, and they decline `joint_rot` for the governing reason — positions are derived from rotations, so rotation → position is forward kinematics while position → rotation is inverse kinematics. Undeclared custom steps default to `{"root_pos", "joint_rot"}`, exactly the capability of every step written against 0.5, so no existing pipeline changes behaviour and the first positions-carrying sample raises a message naming the decorator. The check — along with `add_joint_rotation_noise`'s `fk_topology` / `joint_rot` / centering preconditions — runs **once at `AugmentationPipeline.__call__` entry, before any step fires**, so a `p=0.1` step's configuration error cannot surface on one sample in ten.
- **Position branches in the four geometric steps.** `rotate_vertical` rotates every position vertex (the one place the rotation and position analogs differ structurally — rotations touch joint 0 only, since non-root joints are parent-local); `mirror` negates the lateral component and swaps the paired vertices, gaining `lr_node_pairs=` alongside `lr_joint_pairs=`; `speed_perturbation_arrays` and `dropout_arrays` interpolate positions linearly on the same stencil the rotations are slerped on.
- **`add_joint_position_noise` / `add_node_position_noise`** — per-vertex keypoint jitter, the ST-GCN-world augmentation. Two names rather than one `streams=` kwarg so the index space is visible at the call site.
- **`add_joint_rotation_noise` refreshes the position streams by forward kinematics** rather than transforming them, so the two come out of it as genuine FK partners. Needs `fk_topology=` (from `build_fk_topology(skeleton_info)`; `AugmentationPipeline.standard` wires it) and, under `"first"` centering, `world_up=`. Roughly 0.9 ms per sample at `F=64` on a 31-joint rig; it fires only when a rotation-space step actually meets a position stream.
- **`add_root_position_noise` is centering-aware**, which makes it exactly correct in every mode rather than merely permitted: under `"world"` / `"first"` the same per-frame offset is added to every position vertex, under `"skeleton"` the root-relative positions genuinely do not move, and with `position_centering=None` it raises.
- **`streams=` on `pack_to_ctv` / `pack_to_tvc` / `pack_to_flat` and `describe_features`.** Names what is packed and in what order — channel order in the graph layouts, column order in flat. `"root_pos"` in the list adds the root as vertex 0 (`V = 1 + J`); omit it and `V = J`, which is what removes the documented off-by-one between packed vertices and `skeleton_info["edges"]`. `node_pos` cannot share a vertex axis with a joint-space stream and raises naming the mismatch. `center_root=True` now also shifts the position vertices (under `"world"` / `"first"`), since centering only the root would move vertex 0 away from a body that stayed put. `describe_features` gained `joint_positions` / `node_positions` blocks and a `num_nodes=` parameter.
- **`describe_graph_features` / `GraphDescriptor`** — the `(C, T, V)` counterpart to `describe_features`. Answers "given these `streams`, what will `pack_to_ctv` produce?" without building an array: `num_channels`, `num_vertices`, `shape(num_frames, layout)`, per-stream channel ranges, and `first_vertex` (the offset an edge list needs). Added because a downstream consumer was hand-maintaining a `{representation: channels}` table and re-implementing the packer's vertex rules to predict shapes in a config check — our rules, restated where they can drift. The three it encodes are the three that get lost: `"root_pos"` adds a **vertex** and never a channel block, `C` is the per-vertex widths *floored* by the root's 3 rather than summed with it (so `("root_pos", "joint_pos")` is `C = 3`), and derived streams are always 3 wide. It shares `_validate_stream_list` / `_split_root` / `channel_count` with `_resolve_streams`, so its refusals are the packer's refusals rather than a copy of them.
- **Derived temporal streams: `joint_vel` / `joint_acc` / `node_vel` / `node_acc`.** Temporal differences of the matching position stream, accepted by all three packers, by `describe_features` and by both Dataset classes' `streams=` — so `streams=("joint_pos", "joint_vel", "joint_acc")` is `(9, T, J)` and `streams=("joint_vel",)` alone is 2s-AGCN's motion stream. Requesting one needs its base stream present, not packed. They are **not** `MotionArrays` fields and cannot be augmented: `@handles_streams("joint_vel")` raises with a message saying so, because they are computed after every step has run.
  - **Derived, not carried, for a reason that also makes them correct.** A velocity array looks like another `(F, J, 3)` stream and is not one: under `speed_perturbation_arrays` a carried velocity must be *rescaled by the factor*, not merely resampled, and every geometric step would need its own rule. Differencing the already-augmented positions makes the rescale fall out of the arithmetic — measured 1.92× at `factor=2.0` — with no rescale rule anywhere in the code.
  - **The Dataset classes derive before temporal standardization**, which is the placement no `collate_fn` can reach, since one necessarily runs on `__getitem__`'s output. Differencing after `temporal="pad"` puts an unbounded phantom spike at the boundary — its size is `|p[length-1]|`, so it scales with how far the last frame sits from the centering origin, not with the motion: 3.9× the clip's largest real velocity on a test rig, 6.7× on a real corpus; after `temporal="resample"` it multiplies every value by a random sampling gap, since `uniform_temporal_sample` picks one frame per segment rather than interpolating. Deriving first and subsampling gives the true per-frame velocity at the sampled instants — `GenSkeFeat` before `UniformSample`, as PYSKL orders it. A consequence worth knowing: under `resample` the packed velocity is deliberately **not** `diff` of the packed positions; under `pad` / `crop` the two agree on frames `k..length-1`.
  - **Conventions, each over a named alternative.** Raw per-frame differences with no `dt` (2s-AGCN / CTR-GCN / PYSKL; multiply by fps for physical units). An order-`k` stream zeroes its first `k` frames, so `joint_acc[1]` is not left holding `joint_vel[1]` — the alternative, central differences, is non-causal. Meaning follows `position_centering`: differencing `"skeleton"` positions gives HumanML3D's root-relative `local_velocity`, differencing `"world"` positions gives world velocity, so an undeclared centering is refused. `center_root` provably cannot change them — it is a shift constant in time.
- **Node-space metadata in `get_skeleton_info`**: `num_nodes`, `node_names`, `node_edges`, `node_lr_pairs`, `end_site_indices`, `fk_topology` and `mismatched_end_site_pairs`, all pass-throughs of pybvh 0.8.2's identity-resolved properties and all JSON-serializable. New `get_node_lr_pairs`, `get_fk_topology_dict`, `build_fk_topology` and `find_mismatched_end_site_pairs` helpers. Persisting the topology is what makes the train-time FK refresh possible with the source `.bvh` long closed.
  - **The end-site pairing check earns its own function.** `Bvh.node_lr_pairs` *drops* a pair's end sites when the two sides carry different numbers of them — deliberate upstream, since a property filters rather than raises. Right for pybvh, wrong for us if unchecked: we persist the pair list and mirror at train time, so a dropped tip silently produces exactly the half-swapped skeleton `pybvh.transforms.mirror` refuses to emit. Detected while the `Bvh` is still open and recorded in `skeleton_info`.
- **`preprocess_directory(include_positions=, position_space=, position_centering=)`**, with on-disk keys `joint_pos` / `node_pos`. The two settings land in different places for a reason: `position_space` is a topology fact and goes into `skeleton_info` (beside `num_joints` / `edges`, the `foot_joints` precedent), while `position_centering` is a statement about the values and goes into dataset metadata beside `center_root`. `center_root=True` with `position_centering="first"` is **rejected** — ground-plane centering shifts positions only in the two non-up axes, so a recorded `center_root=True` would suggest a coherence with `root_pos` that was never established. Positions get their **own** `position_stats` block rather than widening `mean` / `std`, whose `D = 3 + J*C` layout is a public contract; `load_preprocessed` surfaces both (`None` for older files).
  - **The returned summary now reports `center_root` and `position_centering`.** It previously described a positions dataset's *topology* — `skeleton_info["position_space"]` rides along inside `skeleton_info` — while silently omitting which frame its values were in, so a caller reading the summary saw half the configuration. The summary stays a report on the run and deliberately carries none of the arrays: `mean` / `std` / `position_stats` and the clips come from `load_preprocessed`, which is the one place they should be read from.
- **`streams=` on `MotionDataset` and `OnTheFlyDataset`**, threaded into the packer. Still one `data` tensor with explicit streams rather than a second tensor, so the batch contract does not depend on preprocessing flags. `from_preprocessed` threads the stored `position_centering` onto every container it mints and raises when a requested stream is absent, naming `include_positions=True`. `OnTheFlyDataset` gained its own `include_positions` / `position_space` / `position_centering`, since it extracts per clip rather than reading preprocessed arrays.
- **`EpochState.is_set`, plus `dataset.epoch` / `dataset.epoch_is_set` on both Dataset classes.** `current` reports `0` for a dataset whose epoch was never set — the epoch it will augment as, and the right answer to "which epoch am I" — but that made "never set" and "epoch 0" indistinguishable through the public surface, leaving the private `_raw()` as the only way to tell. The question is real: a training framework that builds its DataLoader (and forks its workers) before the hook you put `set_epoch` in leaves those workers holding the unset state, each emitting its own "set_epoch() was never called" warning, and the fix is an earlier hook that claims epoch 0 *only if nothing else has*. `if not dataset.epoch_is_set: dataset.set_epoch(0)` now expresses that without touching a private name. All three read the shared counter, so the answer is worker-visible — unlike a plain `self._epoch_was_set` flag, which lives in whichever process wrote it and reads `False` in every fork. The PyTorch guide documents the ordering trap. (Written during the 0.5.0 cycle and briefly filed under it, but it landed after the `v0.5.0` tag and so ships here — `pip install pybvh-ml==0.5.0` does not have it.)
- **`AugmentationPipeline.standard` gained `position_noise_sigma=` and `position_space=`**, and `representation=None` builds a positions-only pipeline. Two things are resolved at construction because the pipeline is built before any sample is seen: joint-space and node-space jitter are *different functions* with different stream declarations, so the index space comes from `position_space` or `skeleton_info`; and `representation=None` **skips the rotation-noise step**, which would otherwise be configured by default and refuse every sample. (A direct `add_joint_rotation_noise` call on a rotation-free sample still raises — a factory declining to configure a meaningless step and a function refusing a meaningless call are different questions.)

### Changed

- **`representation=` is optional on every augmentation that takes one**, required only when the sample carries `joint_rot`. A positions-only clip has no rotation array for the token to describe. `AugmentationPipeline` likewise only demands a declared representation when the sample has rotations, so the check moved from a hard requirement to a data-dependent one at call entry.
- **`mirror`'s `lr_joint_pairs` is now keyword-with-default rather than required**, so a node-space-only call need not pass an irrelevant list. It is still refused (`None`, with a message) whenever the sample carries a joint-space stream — an explicit `[]` remains the way to say "entirely midline", and the two are not the same statement.
- **A pipeline step may no longer add or drop a stream.** `AugmentationPipeline` compares each step's output streams against its input and raises naming the step, rather than letting a stream vanish mid-run.
- `_StagingState` (internal) now carries every stream, and the staged-variant convention became `(state, **kwargs) -> None`. Positions carry no cache — there is only one representation of a position — and the single owner is where the "speed perturbation changes `F` for every stream at once" invariant is asserted.
- `MotionArrays.__iter__`'s migration message no longer describes the position streams as future work.
- **`MotionDataset` / `OnTheFlyDataset` reject a path or a `load_preprocessed` result** with a `TypeError` naming `from_preprocessed`, instead of iterating the string and dying four frames down on `clip["root_pos"]` with `TypeError: string indices must be integers`.
- **The keypoint-only convention is documented on `MotionArrays`.** "Positions-only" means rotation-free, not root-free: `representation=None` with a bare `joint_pos` is supported, but `root_pos` stays mandatory, so a pose-estimator source must supply `np.zeros((F, 3))`. The docstring now names the two things that go quietly wrong if that array reaches a tensor — `center_root=True` becomes a no-op that looks like it worked, and any packing including `"root_pos"` adds a zero vertex 0 that shifts every real joint out of step with `skeleton_info["edges"]` — plus the two ways out: pack `streams=("joint_pos",)`, or use a pelvis keypoint as a real root. Making `root_pos` genuinely optional is coherent and large (it is the container's frame count and the reference every centering convention is stated against); it is scoped for a later release.

### Not in this release

HumanML3D's 263-dimensional frame vector motivates this work but is not fully served by it: **foot contacts and the 4 root channels stay deferred.** Foot contacts `preprocess_directory` can store, but as a static feature augmentation does not refresh. The root channels differ in kind — HumanML3D's are angular velocity about the up axis, linear velocity in the ground plane, and root height, in a per-frame body-facing frame, which is a canonicalization rather than a derivative of `root_pos`; `root_vel` is deliberately absent rather than half-delivering it, and the root's channels on vertex 0 have no unambiguous home in the graph layouts anyway. Bone streams (2s-AGCN's other pair) and bone-length augmentation are natural next steps now that the topology is stored and the derived-stream seam exists, and are scoped separately. The **unpackers keep their 0.5.0 signature** and invert only the default streams; a streams-aware `unpack_from_*` is additive whenever it lands.

## [0.5.0] - 2026-07-30

Coordinated release with pybvh 0.8 (atomic migration, no shims). First, the migration itself: pybvh-ml adopts pybvh's short representation tokens and radians-first API in the same release and absorbs the normalization trio pybvh removed. Second, a full-codebase audit fix-up: euler joint data is now genuinely radians end to end (the conversion sites silently spoke degrees — shipped-0.4.0 corruption), rotmat augmentation works, the two pipeline dispatch paths agree for custom steps, `harmonize=True` stops silently retargeting bone offsets (new `retarget` opt-in), `set_epoch` reaches DataLoader workers via shared memory, and a wide set of fail-loud validation, collate/packing/sequence fixes, and dataset-metadata additions (persisted uniformity audit, skeleton axis strings) land alongside. Third, the gaps a real downstream migration hit: frame-rate control (`target_fps`), `temporal=` / `layout=` / representation conversion on the Dataset classes, public seeding primitives, and per-call augmentation records (`return_params`, `explain_augmentation`). A documentation site and a feature gallery ship with it.

### Breaking changes & migration at a glance

| Change | Migration |
|---|---|
| **Array functions take and return a `MotionArrays`** instead of loose `(root_pos=, joint_data=)` / a 2-tuple | Build it once — `arrays = MotionArrays(root_pos=rp, joint_rot=jd)` — and pass it positionally to every augmentation, the pipeline, the packers and `convert_arrays`; read `out.root_pos` / `out.joint_rot` back. `rp, jd = pipeline(...)` no longer unpacks and fails with a message naming the fields. |
| `convert_arrays(joint_data, …) -> ndarray` → `convert_arrays(arrays, …) -> MotionArrays` | Pass the container and keep it: `arrays = convert_arrays(arrays, "euler", "6d", euler_orders=…)`. Holding a bare rotation array with no root stream? Rename the call to `convert_rotations(joint_rot, …)` — same semantics, same return. |
| `MotionArrays` fields are read-only views and keep their dtype | Nothing to change unless you wrote through a field (`out.joint_rot[:] = …`) — take `np.array(out.joint_rot)` first — or relied on a `float32` input coming back as `float64`. |
| `joint_data` → `joint_rot` as the name of the rotation stream | Rename the clip-dict key you read; `load_preprocessed` still loads files written with the old on-disk key. |
| Custom augmentation steps: `fn(*, root_pos, joint_data) -> tuple` → `fn(arrays, **kw) -> MotionArrays` | Read `arrays.root_pos` / `arrays.joint_rot` inside; return `arrays.replace(joint_rot=...)`. Both halves of the old contract are detected and reported as a migration rather than failing three frames later. |
| `add_joint_noise(sigma, sigma_pos)` → `add_joint_rotation_noise(sigma)` + `add_root_position_noise(sigma)` | Chain them with the **same** generator, rotation first, to reproduce a fused call exactly. |
| Requires **pybvh >= 0.8.2, < 0.9** | Upgrade pybvh first; pybvh 0.8.0 ships its own consolidated migration table in its CHANGELOG. |
| Representation token `"quaternion"` → `"quat"` | Pass `representation="quat"` at every call site; stored dataset metadata now reads back as `"quat"`. |
| `bvh.to_quaternions()` / `bvh.from_quaternions()` → `bvh.to_quat()` / `bvh.from_quat()` (via pybvh 0.8.0) | Rename the method calls in your own pipeline code — no dual names. |
| Angles are radians: `rotate_vertical(angle_deg=…)` → `angle=…`, `add_joint_rotation_noise(sigma_deg=…)` → `sigma=…`, `AugmentationPipeline.standard(noise_sigma_deg=…)` → `noise_sigma=…` | Rename the kwarg and wrap old degree values in `np.radians(...)`; `rotate_angle_range` defaults to `(-np.pi, np.pi)`. |
| Dataset `length` / batch `lengths` now mean valid frames in the returned tensor | Cropped clips report `target_length`, not the original clip length; recover original lengths from your clip arrays before the dataset if you need them. |
| Invalid augmentation inputs raise `ValueError` (negative `sigma` on either noise function; `drop_rate` outside `[0, 1)`; mismatched `root_pos` / `joint_rot` frame counts; empty joint arrays in `rotate_vertical`; zero-norm quaternions in `add_joint_rotation_noise`) | Fix the offending values — they were silent no-ops or opaque errors before. |
| `AugmentationPipeline(cache_quats=True)` (the default) requires a `representation=` declaration | Pass `representation=...` to the pipeline, declare it on at least one step, or pass `cache_quats=False`. |
| `AugmentationPipeline` rejects built-in steps declaring **different** `representation` tokens | Declare one representation for the pipeline. If a mid-pipeline conversion was intended, put a custom step between them to do it explicitly. |
| `standardize_length(method="pad"/"crop")` returns the input dtype instead of always `float64` | Nothing to change unless you relied on the promotion; cast explicitly (`.astype(np.float64)`) if a downstream step needs it. |
| `uniform_temporal_sample(mode="test")` now honors a caller-supplied `rng` instead of discarding it | Pass `rng=None` in test mode (the default) to keep the old fixed-offset output. A generator shared across train and test calls used to be ignored here and now drives the sampling, so repeated reads of one validation clip return different frames. |
| `harmonize=True` no longer retargets bone offsets to the first clip | Per-actor bone proportions are preserved by default; pass `retarget=True` to restore the 0.4.0 retarget-to-first behavior. |
| Normalization trio moved here from pybvh | `from pybvh_ml import compute_normalization_stats, normalize_array, denormalize_array` (was `from pybvh import ...`). |
| `center_root` recorded in preprocessed dataset metadata | New `.npz` key / HDF5 root attribute; older files load with `center_root=None`. Preprocessed arrays saved with `center_root=True` are already centered — don't re-center via `pack_to_*(center_root=True)`. |

### Breaking changes

- **`MotionArrays` is the container every array-level function takes and returns.** One clip's `root_pos` plus `joint_rot`, passed positionally — it is a distinct type, so a swapped call is not expressible, which is what the old keyword-only `(root_pos=, joint_data=)` pair was defending against. Every other parameter stays keyword-only. It replaces the loose pair across all six augmentation functions, `AugmentationPipeline.__call__`, the three packers, the three unpackers, `convert_arrays`, the custom-step contract, and the PyTorch datasets' internals — with no exceptions, so a conversion drops into an extract → convert → augment → pack chain without breaking the container open.
  - **Deliberately not a tuple and not unpackable.** A tuple's arity is part of its contract, and this container is expected to grow: the per-joint position streams planned for 0.6.0 would turn every `root_pos, joint_data = ...` into a "too many values" error, while a tuple that silently yielded its first two fields would drop a stream instead. Attribute access does neither, which is what makes 0.6.0 purely additive. `rp, jd = pipeline(...)` — the pre-0.5.0 shape — raises a migration message naming the two fields rather than a bare "cannot unpack non-iterable".
  - **Frozen, and it validates once.** Frame counts and shapes are checked in the constructor; fields cannot be reassigned afterwards, and `replace()` is the mutation path and revalidates. This deleted the six `_validate_frame_counts` call sites — the type now carries the guarantee instead of every function re-checking it.
  - **The arrays are read-only, and shared.** Fields are read-only *views*: writing through one (`arrays.root_pos[0] = ...`) raises, so nothing — this package included — can modify a clip through the container, and a container built over a Dataset's cached arrays cannot rewrite the cache. They are views rather than copies, so construction and `replace()` allocate nothing (copying in the constructor would copy every clip on every pipeline step) and the storage stays shared with the caller's arrays: mutating the *original* array still changes what the container reads. Take `np.array(arrays.joint_rot)` for a writable working array, and prefer `torch.tensor(...)` over `torch.from_numpy(...)`, which warns on read-only input. For a whole container detached from the caller's storage — the one thing read-only views cannot express — `copy.deepcopy` works: instances rebuild through the constructor rather than through `setattr`, which also makes them picklable across a DataLoader boundary instead of tripping the frozen guard.
  - **dtype is preserved, not promoted.** `float32` in, `float32` out; non-floating input (integer arrays) is promoted to `float64`. The container is what a per-sample Dataset holds, so silently doubling a cached clip's memory and bandwidth is not a choice to make for the caller. Each stream follows its own input, so `float32` positions beside `float64` rotations is legal.
  - **Augmentation preserves it without computing in it.** Every augmentation function and `AugmentationPipeline` run the math in `float64` — pybvh's dtype, and the only one its conversions are exact in — then return each stream in the dtype it arrived as; widening is lossless, so the `float32` result is exactly the `float64` result narrowed. Letting the input dtype flow through the arithmetic instead would have made the output dtype depend on *which steps a sample's probability draws happened to fire* (`float32` when nothing fired, `float64` when something did), and would have broken `cache_quats=True` / `False` bit-identity for `float32` input, since the staged `6d` fast path writes rotated columns into a copy of its input and would have computed that step in single precision. Preservation stops at the packers and `standardize_length(method="resample_linear")`, which produce `float64` regardless — so the array a model receives is `float64` either way, and the PyTorch datasets still emit `torch.float32`.
  - **`MotionArrays.from_bvh(bvh, representation, center_root=False)`** is the producer edge, so the extract → augment → pack journey never hand-assembles the container.
  - **Migration**: `arrays = MotionArrays(root_pos=rp, joint_rot=jd)`, then `out = pipeline(arrays, rng=rng)` and `out.root_pos` / `out.joint_rot`. `return_params=True` still returns a 2-tuple `(arrays, params)` and remains the only thing that changes the return arity.

- **`convert_arrays` takes and returns a `MotionArrays`; the rotation-array form is `convert_rotations`.** The signature was `convert_arrays(joint_data, from_repr, to_repr, euler_orders=None) -> ndarray` — the one array-level surface still speaking loose arrays, and the one place a caller had to take the container apart and reassemble it (`arrays.replace(joint_rot=convert_arrays(arrays.joint_rot, ...))`). Representation conversion is the natural neighbour of augment-and-pack, so it now works at that level: `convert_arrays(arrays, "euler", "6d", euler_orders=...) -> MotionArrays`, with `root_pos` carried through unchanged (no rotation representation applies to a translation). The rotation-level primitive stays public as **`convert_rotations(joint_rot, from_repr, to_repr, euler_orders=None) -> ndarray`**, for data with no root stream to carry — a model's rotation output, a cached quaternion array — and it owns the flat-`(F, J, 9)` rotmat layout that `MotionArrays` requires. `MotionDataset(target_repr=...)` uses the container form internally.
  - **Migration**: with a clip in hand, `arrays = convert_arrays(arrays, from_repr, to_repr, euler_orders=...)`; with a bare rotation array, rename the call to `convert_rotations` (identical semantics, and the parameter is now `joint_rot`, matching the rest of the release's rename). Passing an ndarray to `convert_arrays` raises a `TypeError` naming both options rather than an `AttributeError` from inside.

- **`add_joint_noise(sigma, sigma_pos)` split into `add_joint_rotation_noise(sigma)` and `add_root_position_noise(sigma)`.** The two sigmas were in different units — radians for the rotations, the data's length unit for the root — so a single `degrees=` flag could only ever have applied to one of them. pybvh made the same split for the same reason in 0.8.1 (`add_noise` → `add_rotation_noise` + `add_position_noise`); this aligns pybvh-ml with it rather than inventing a local convention. The split also lets positional jitter skip the quaternion materialization it never needed: `add_root_position_noise` is the one staged augmentation that leaves the cache untouched.
  - **Migration**: to reproduce a fused call exactly, chain them with the **same** generator, rotation first — `add_joint_rotation_noise(arrays, sigma=s, rng=rng, representation=…)` then `add_root_position_noise(out, sigma=p, rng=rng)`.
  - Behavioural note carried over deliberately: `sigma=0` still *draws* from the generator in the rotation form (so a seeded pipeline's stream does not depend on the sigma it was configured with), while it draws nothing in the position form, matching pybvh.

- **`degrees=` on every angle-taking surface.** `rotate_vertical(angle, degrees=False)`, `add_joint_rotation_noise(sigma, degrees=False)`, and `AugmentationPipeline.standard(degrees=False)`, which governs both `rotate_angle_range` and `noise_sigma`. Radians remain the default throughout, matching pybvh's opt-in convention; the flag exists so a project whose configs are written in degrees converts at the boundary instead of at every call site. These are the only angle-valued parameters in the package, so the flag is complete rather than partial — and one flag can serve `standard()` precisely because root-position noise is no longer bundled into the same call.

- **`joint_data` → `joint_rot`** as the name of the rotation stream, everywhere it is a named field or key: the `MotionArrays` field, `load_preprocessed`'s clip dicts, and the on-disk key written by `preprocess_directory`. The old name meant "the rotations" while sitting next to a `joint_pos` that 0.6.0 adds; renaming now avoids a permanent wart or a second migration.
  - **Migration**: rename the clip-dict key you read. Datasets written by earlier versions still load — both loaders accept the legacy on-disk key, which is how this format has always handled version drift (there is no version field).

- **Custom augmentation steps take a `MotionArrays` and return one.** The documented extension point was `fn(*, root_pos, joint_data) -> (root_pos, joint_data)`; it is now `fn(arrays, **kwargs) -> MotionArrays`. This is the one break aimed squarely at code the library does not own, so both halves of the old contract are detected: a step declaring `root_pos` / `joint_data`, and a step returning a tuple, each raise naming the new signature rather than surfacing as an `AttributeError` several frames away.
  - **Migration**: read `arrays.root_pos` / `arrays.joint_rot` inside the step and return `arrays.replace(joint_rot=...)`.

- **Minimum pybvh version: `>=0.8.2,<0.9`.** Raised from `0.8.1` for a correctness reason rather than version hygiene: `get_edge_list` is public pybvh-ml API that returns pybvh's `edges` / `node_edges` verbatim, and before 0.8.2 those resolved each node's parent *by name* — so on a skeleton with a repeated node name (the parser derives end-site display names from the parent joint, so two end sites under one joint collide outright) our own surface returned a graph of the right length describing the wrong skeleton. 0.8.2 resolves them by node identity, and also fixes `mirror` leaving end sites unswapped on any joint carrying more than one.

- **Representation surface adopted from pybvh 0.8.0.** pybvh 0.8.0 renames the representation surface; pybvh-ml adopts the new names atomically with no dual-name support. The floor is 0.8.1 rather than 0.8.0 because the augmentation axis parsing now calls `pybvh.parse_axis`, which 0.8.1 promoted to the public surface.
- **Representation string `"quaternion"` → `"quat"`** everywhere a representation token is accepted or reported: `extract_repr`, `describe_features`, `convert_arrays` / `convert_rotations`, all augmentation functions and `AugmentationPipeline` step kwargs, and `preprocess_directory(representation=...)`. Follows pybvh 0.8.0's short-token convention (`quat` / `6d` / `axisangle` / `rotmat` / `euler`), including the keys of `pybvh.rotations.REPRESENTATION_CHANNELS`, which pybvh-ml re-exports as `REPR_CHANNELS`.
  - **Migration**: replace `representation="quaternion"` with `representation="quat"` at every call site; datasets preprocessed with the old token name need their stored `representation` metadata read as `"quat"` going forward (re-preprocess or rename the metadata field value).
- **`bvh.to_quaternions()` / `bvh.from_quaternions()` call sites migrated to `bvh.to_quat()` / `bvh.from_quat()`** (silent breaking via pybvh 0.8.0). Affects any user code calling these pybvh methods around pybvh-ml pipelines; pybvh-ml's own internals are updated.
- **`pybvh_ml.augmentation` no longer imports `pybvh.tools.rotX/rotY/rotZ`** (removed in pybvh 0.8.0). The internal cardinal-axis rotation matrix is now built via the public `pybvh.rotations.quat_to_rotmat`; results are identical up to float rounding (~1e-16).
- **Signed-axis strings are parsed by `pybvh.parse_axis`** (public in pybvh 0.8.1) instead of pybvh-ml's private copy — the same "downstream reimplemented it, so pybvh published it" move as `quat_multiply`. The accepted values (`'+x'` … `'-z'`) are unchanged and a bare letter is still rejected; two details differ for code that asserted on them: the axis letter is now case-insensitive (`'+Y'` is accepted), and the `ValueError` text comes from pybvh (`"Axis must be one of [...]"`).
- **Radians everywhere in augmentation parameters.** `rotate_vertical(angle_deg=...)` → `rotate_vertical(angle=...)` and `add_joint_noise(sigma_deg=...)` → `add_joint_rotation_noise(sigma=...)`, both in radians; `AugmentationPipeline.standard(noise_sigma_deg=...)` → `noise_sigma=` (radians, default one degree) and `rotate_angle_range` defaults to `(-np.pi, np.pi)`. Pass `degrees=True` on any of the three to keep writing degrees. Matches pybvh 0.8.0's radians-first API — the pybvh ecosystem now speaks radians end to end.
  - **Migration**: rename the kwarg and wrap old degree values in `np.radians(...)` — `rotate_vertical(..., angle_deg=90)` becomes `rotate_vertical(..., angle=np.radians(90))`; same for `sigma` and the `standard()` kwargs.
- **Invalid augmentation inputs now raise `ValueError` instead of silently misbehaving.** the noise functions reject a negative `sigma`, and `add_joint_rotation_noise` rejects zero-norm input quaternions (previously silent NaN output); `dropout_arrays` rejects `drop_rate` outside the documented `[0, 1)`; all five augmentation functions (and the pipeline) reject `root_pos` / `joint_data` arrays that disagree on frame count (previously silently interpolated or indexed the wrong frames); `rotate_vertical` rejects empty joint arrays (previously an opaque `IndexError`); `representation="rotmat"` rejects a nested `(F, J, 3, 3)` array, naming the flat `(F, J, 9)` layout the library documents and returns (it used to be accepted and silently reshaped on output). All checks apply to both the public functions and the staged pipeline variants, and `AugmentationPipeline.__call__` validates frame counts at entry on **both** dispatch paths — with `cache_quats=False` a mismatch used to raise only if some step happened to fire, so it was stochastic under `p < 1` steps and silent when nothing fired. Previously a negative `sigma_pos` or `drop_rate` was a silent no-op and a negative `sigma` surfaced as an opaque NumPy error.
- **`AugmentationPipeline` rejects built-in steps that disagree about `representation`.** Two steps in pybvh-ml's staging table declaring different representation tokens, with no custom step between them to convert, now raise at construction naming both indices. The configuration was always a bug and a silent one: the staged path converted through its quat cache while the direct path reinterpreted the previous step's output under the new token, so `cache_quats` — documented as an optimization — changed the arrays. A custom step in between still lifts the restriction, since it may legitimately convert.
- **`harmonize=True` no longer retargets bone offsets to the first clip by default.** Previously the alphabetically first file was silently pinned as the harmonize reference, overwriting every actor's bone proportions with the first actor's (and FK-derived `include_velocities` / `include_foot_contacts` features were computed on the retargeted skeletons). Harmonization is now pure reorientation/resampling; the new `retarget=True` opt-in restores reference pinning for datasets that should share one skeleton geometry. Hierarchy mismatches still raise either way — from the skeleton-compatibility check by default, or from the harmonize drop report under `retarget=True`.
- **`AugmentationPipeline` with `cache_quats=True` (the default) raises `ValueError` when nothing declares a `representation`** instead of silently assuming `"quat"` — the quat-caching path cannot know what representation `joint_data` is in, and guessing would corrupt non-quat inputs run through representation-less custom steps. Pass `representation=...` to the pipeline, declare it on at least one step, or pass `cache_quats=False`. Empty pipelines remain valid no-ops.
- **`uniform_temporal_sample(mode="test")` honors a caller-supplied `rng`.** Test mode used to overwrite whatever generator it was given with a fixed `default_rng(0)`, so `rng=` was silently inert there; it now drives the sampling in both modes, with `rng=None` keeping the fixed default. This is a **silent behavior change for callers that passed one shared generator for both modes** — harmless before precisely *because* test mode ignored it, and now a source of non-reproducible evaluation, since a shared generator has advanced by the next call and repeated reads of the same validation clip return different frames. Nothing raises; the symptom is a determinism check failing. Pass `rng=None` in test mode, or a generator freshly seeded per call. `mode="test"` fixes the offset *policy*, not the generator — the docstrings now say so, and `sample_temporal` carries the same caveat.

### Added

- **Normalization trio moved here from pybvh** — `compute_normalization_stats`, `normalize_array`, and `denormalize_array` are now pybvh-ml public API (pybvh 0.8.0 removed them from `pybvh.batch`; dataset z-score normalization is an ML-pipeline concern). Same signatures and `Mean.npy` / `Std.npy`-compatible output as the pybvh originals: `{"mean", "std", "constant_channels"}` with zero-std channels guarded to `1.0`. The Bvh-list entry point extracts through pybvh-ml's own `extract_repr` and uses the representation-aware loose skeleton check (bone-length variation across actors is accepted), so supported representations are `"euler"` / `"quat"` / `"6d"` / `"axisangle"` — `"rotmat"` is not part of pybvh-ml's extraction surface. `preprocess_directory`'s stored stats share the same array-level core.
  - **Migration**: one line — `from pybvh import compute_normalization_stats, normalize_array, denormalize_array` becomes `from pybvh_ml import compute_normalization_stats, normalize_array, denormalize_array`.
- **`preprocess_directory(retarget=...)`** — opt-in bone-offset retargeting under `harmonize=True` (see the breaking entry above). The choice and the pinned reference stem are recorded in `uniformity["harmonized_to"]`.
- **`preprocess_directory(foot_joints=...)`** — explicit foot joint names for contact detection, bypassing auto-detection. Required for footless or nonstandard rigs, where auto-detection finds nothing and contact extraction previously had no recovery path through this API.
- **`preprocess_directory(target_fps=...)`** — resample every clip to a target frame rate, applied **before extraction** via `pybvh.Bvh.resample` (SLERP for rotations). Datasets captured at 120 Hz that train at 30 Hz previously had no frame-rate control here at all, leaving callers to reopen the finished `.npz` and slice every frame-indexed key by name — a hand-maintained list that silently misses whatever it doesn't know about. Resampling first is also the only *correct* order: `include_velocities` and `include_foot_contacts` are derived from the resampled clip, and velocities in particular are finite differences whose stencil baseline is the original `frame_time`, so decimating a saved velocity array cannot reproduce a genuine resample. Same dual semantics as `target_world_up` — an explicit `pybvh.harmonize` target under `harmonize=True`, a direct per-clip resample otherwise.
- **The uniformity audit covers frame rate.** `uniformity["fps"]` groups clips by rate alongside the three axis categories, a mixed-rate directory now emits the same style of aggregated warning (naming `target_fps` as the fix), and `harmonize=True` resolves a majority frame rate the way it already resolves a majority world-up — closing the gap where `pybvh.harmonize`'s `target_fps` stage was unreachable through this API. A dataset mixing 30 Hz and 120 Hz clips used to pass through silently, with every frame-indexed feature sampled at its own clip's rate.
- **`AugmentationPipeline(steps, representation=..., euler_orders=...)`** — pipeline-level defaults for the two kwargs that are homogeneous across a pipeline in practice. Declaring `representation="quat"` five times, once per step, is a copy-paste surface where one step in five ends up disagreeing with the rest; the default fills in for any step that doesn't declare its own, and only for functions that accept the parameter, so custom steps taking neither are still called with exactly their own kwargs. A pipeline-level `representation` also satisfies the `cache_quats=True` requirement on its own. `AugmentationPipeline.standard` now uses these instead of threading both tokens into all four step dicts.
- **`AugmentationStep`** — pipeline steps are now `(fn, prob, kwargs)` named tuples, so introspecting a pipeline reads `pipeline.augmentations[0].kwargs["drop_rate"]` rather than `pipeline.augmentations[0][2]["drop_rate"]`. A `NamedTuple` is a `tuple`, so positional access and unpacking are unchanged. The constructor coerces and validates entries, turning a malformed step (wrong arity, non-callable, a probability outside `[0, 1]`, non-dict kwargs) into a `ValueError` naming the index — previously an opaque unpacking error deep inside `__getitem__`, or a step that silently always fired. An already-built `AugmentationStep` goes through the same checks as a plain tuple: the named-tuple constructor validates nothing itself, so trusting it would have made the two ways of spelling a step disagree about what a valid step is.
- **`pybvh_ml.torch.rng_for(seed, epoch, idx)` and `pybvh_ml.torch.EpochState`** — the `SeedSequence([seed, epoch, idx])` scheme and the shared-memory epoch counter are public. They are what makes seeded augmentation order-independent, worker-independent and reproducible per sample, and any Dataset needs them — not only subclasses of the two shipped here. A Dataset that composes pybvh-ml primitives itself (`convert_arrays` → `pack_to_ctv` → `uniform_temporal_sample`) previously had to copy ~30 lines of library code to honor the `set_epoch` contract.
- **`MotionDataset(temporal=...)` and `OnTheFlyDataset(temporal=...)`** — `{"pad", "crop", "resample", "resample_deterministic"}`. `target_length` previously only ever truncated-from-the-end or zero-padded, even though `uniform_temporal_sample` ships in the same package. These are genuinely different operations: crop/pad keeps a fixed *window*, resampling keeps the whole *arc* of a clip at a fixed frame budget — which is what PYSKL-style skeleton action recognition does, and what any task where the shape of the whole clip carries the signal needs. `"resample"` draws random per-segment offsets (a temporal augmentation, seeded off the same per-sample rng); `"resample_deterministic"` is the evaluation counterpart. Both report `length == target_length`: every returned frame is real data.
- **`MotionDataset(layout=...)` and `OnTheFlyDataset(layout=...)`** — `{"flat", "ctv", "tvc"}`, reaching the `(C, T, V)` / `(T, V, C)` packers the library already shipped but the Dataset classes never called. Only `"flat"` pairs with `collate_motion_batch`, which pads a time-major axis 0; the graph layouts are fixed-size by construction and stack with `torch.utils.data.default_collate`. `collate_motion_batch` now raises a `ValueError` naming the layout mismatch when handed non-2-D data, rather than padding and masking along the channel axis.
- **`MotionDataset(source_repr=..., target_repr=..., euler_orders=...)`** — convert each clip's `joint_data` between representations in `__getitem__`, so a dataset stored in one representation can train in another without a second preprocessing pass. Conversion runs before augmentation (so the pipeline's declared `representation` is `target_repr`) and inside `_clip_arrays`, so `explain_augmentation` replays remain exact.
- **`MotionDataset.from_preprocessed(loaded, **kwargs)`** — builds a Dataset from a `load_preprocessed` dict, wiring the clips, labels, `filenames` (as `names`), stored `representation` (as `source_repr`) and `skeleton_info["euler_orders"]` from the file instead of having them restated at the call site, which is how they end up wrong. `center_root` defaults to `False`: the stored arrays already reflect the choice made at preprocessing time.
- **Per-clip identity survives the Dataset: `MotionDataset(names=...)`, `item["name"]`, `batch["names"]`.** The clip's name was the one thing that went in and never came back out — `load_preprocessed` returns `filenames`, `from_preprocessed` dropped them, and `__getitem__` returned only `data` / `length` / `label`. That is fine for reporting a dataset-level mean and useless for everything else: writing one output row per clip, routing a clip to the fold whose model never saw its performer, keying saved activations by file. `OnTheFlyDataset` reports `name` unconditionally (it has the paths, so identity is never a guess); `MotionDataset` reports it when given `names=`, which `from_preprocessed` now fills from the stored `filenames`. Both use the **filename stem**, the identity `preprocess_directory` records, so a clip keeps its name whether it is read from a preprocessed file or straight from BVH — the trade-off being that two identically named files in different directories collide, so pass disambiguated strings if a corpus does that. `collate_motion_batch` adds `names` as a plain list of `B` strings in batch order (strings have no tensor form, and `default_collate` treats them the same way, so the graph-layout path agrees), all-or-none like `label`. Absent when no names are available rather than substituted with indices, so a downstream can distinguish "no identity provided" from a real name.
- **`labels` and `names` must cover every clip.** Both constructors reject a per-clip sequence whose length disagrees with the number of clips. A short `labels` raised `IndexError` from inside `__getitem__` on some later sample; a long one silently paired every clip with the wrong entry — correctly shaped output attributed to the wrong file, which is worse than a crash.
- **`compute_normalization_stats(center_root=...)`** — centers each clip's root before the stats pass, reproducing exactly the `mean` / `std` that `preprocess_directory` stores under its default `center_root=True`. Previously the two could never agree on the root channels.
- **`get_skeleton_info` carries `world_up`, `rest_forward`, and `rest_up`.** The saved `skeleton_info` now includes the axis strings runtime augmentation needs (`up_axis` for `rotate_vertical` / `AugmentationPipeline.standard`), so a preprocessed dataset is self-sufficient — no reopening source BVHs to configure augmentation. `load_preprocessed` guarantees the full key set whatever version wrote the file: keys an older dataset never recorded read back as `None` rather than being absent, so consumers index them directly instead of doing a `.get()` dance. Keys that signal a preprocessing *choice* (`foot_joints`, `body_partitions`) stay absent when not requested — a `None` there would make "not requested" indistinguishable from "requested and empty".
- **`AugmentationPipeline(..., return_params=True)`** — returns a third value describing what the call drew: one record per configured step, in pipeline order, as `{"name": str, "applied": bool, "params": dict}`. `applied` is the step's probability draw (so a `p=0.5` mirror reports which samples it actually flipped) and `params` carries the kwargs sampled that call — the callable specs, resolved to the values the augmentation received. Static kwargs stay out (they are pipeline configuration, readable from `augmentations`) and so does `rng`. The records are plain dicts — JSON-native for every built-in step, so per-sample draws log straight alongside training metrics, or replay one sample's augmentation. Opt-in and stream-neutral: the same `rng` produces bit-identical arrays with or without the flag. Previously the sampled angle / factor / mirror decision existed only inside the call and was unrecoverable afterwards.
- **`MotionDataset.explain_augmentation(idx, epoch=…)` / `OnTheFlyDataset.explain_augmentation(...)`** — answers "what did the augmentation do to this sample?" after the fact, returning the same per-step records as the pipeline's `return_params`. Nothing is recorded during training and batches are unchanged: the sample's augmentation is re-run on the same `(seed, epoch, idx)` generator the loader used, which reproduces the loader's tensor bit for bit. `epoch` defaults to the dataset's current one, so a past epoch is asked about explicitly. **Raises on an unseeded dataset** instead of answering — unseeded draws come from fresh OS entropy, and a new draw would be indistinguishable from the real one while describing an augmentation that never ran. Returns `[]` when the dataset has no augmentation.
- **`__all__` on `pybvh_ml` and `pybvh_ml.torch`** — one machine-checkable statement of the public API; `from pybvh_ml import *` no longer leaks submodule names.
- **Dataset ergonomics.** Both Dataset classes support Python negative indexing (`ds[-1]` matches `ds[len(ds)-1]` on the same rng stream — previously it crashed `SeedSequence`, but only when seeded augmentation was on) and raise a clean `IndexError` out of range. `OnTheFlyDataset` coerces `str` paths to `Path` (a `str` entry used to crash only at `label_fn` time) and gains `world_up=` / `lr_mapping=` passthrough to `pybvh.read_bvh_file`, matching `preprocess_directory`. `MotionDataset` gains `center_root=False` for hand-built raw clip dicts, mirroring `OnTheFlyDataset` (clips from `load_preprocessed` are typically already centered — check the loaded `center_root` metadata).
- **The uniformity audit is persisted in the saved dataset.** `preprocess_directory` writes the axis-uniformity audit as `uniformity_json` in both output formats, and `load_preprocessed` surfaces it under `"uniformity"` (`None` for files written by older versions). The per-axis distributions are the *pre-transform* snapshot; what was then done to the dataset is recorded alongside them, so the transformation trail is auditable from the dataset file itself: `harmonized_to` (resolved targets, `retarget` choice, per-stage counts, and the full JSON-native `HarmonizeReport`) when harmonizing, or `applied_targets` — the `target_fps` / `target_world_up` / `target_rest_forward` / `target_rest_up` this call applied, under the same names — when not. Without the latter, a corpus resampled with `target_fps=30, harmonize=False` stored an audit reporting the *source* frame rates and nothing to say every clip was now 30 Hz, leaving the time base of the saved velocities unrecoverable from the file. `target_euler_order` is deliberately absent from `applied_targets`: it is honored only under `harmonize=True`, so recording it would claim a transform that never ran.
- **`center_root` recorded in preprocessed dataset metadata.** `preprocess_directory` now writes the flag into both output formats (`.npz` key / HDF5 root attribute `center_root`) and `load_preprocessed` surfaces it in the result dict, so downstream code can tell whether the stored `root_pos` arrays are already centered instead of silently centering them a second time through `pack_to_*(center_root=True)`. Files written by older pybvh-ml versions load with `center_root=None` (unknown). The `pack_to_*` docstrings now state that their flag is for standalone packing of raw extractions — preprocessed arrays saved with `center_root=True` are already centered.
- **Documentation site** at <https://victors-67.github.io/pybvh-ml/> — MkDocs Material + mkdocstrings, the same stack as pybvh's docs: quick start, a user guide (tensor layouts, preprocessing, augmentation, PyTorch integration, skeleton graphs), a full API reference generated from the docstrings, and a [feature gallery](https://victors-67.github.io/pybvh-ml/gallery/) — every pybvh-ml-specific concept drawn from real fixture data (tensor layouts and root zero-padding, the `center_root` windowing hazard, skeleton graph metadata, augmentation timing effects, `set_epoch` bit-reproducibility, sequence sampling, collate masking), generated from an executed notebook with key figures embedded inline in the guide pages. Deployed to GitHub Pages on push to `main`, with `mkdocs build --strict` gating broken links; a new `docs` extra installs the toolchain, CI strict-builds the site on every push and PR, executes the gallery notebook, and runs sync/freshness guards so neither the API reference nor the committed figures can silently rot. The README slims to a landing page pointing at the site; this CHANGELOG remains the sole migration record.

### Changed

- **Quaternion Hamilton product now comes from pybvh.** The private `_quat_multiply` in `augmentation.py` was deleted in favor of `pybvh.rotations.quat_multiply` (new in pybvh 0.8.0) — verified bit-identical on batched and broadcast inputs (same Hamilton convention, wxyz scalar-first order).
- **`pybvh_ml.convert` imports `REPRESENTATION_CHANNELS` directly from `pybvh.rotations`** instead of through `pybvh_ml.metadata`; the `REPR_CHANNELS` re-export in `pybvh_ml.metadata` is unchanged.
- **Both `AugmentationPipeline` dispatch paths use the same probability-check direction** (`draw < prob` applies the step); the staged path previously spelled it as `draw >= prob: continue`. The two forms are exact complements — no behavioral change.
- **`standardize_length` preserves the input dtype for `pad` and `crop`.** Those methods only select and append frames, so a `float32` clip stayed `float32` rather than being silently promoted — the old unconditional `float64` cast doubled the memory of every `float32` pipeline that passed through this one function. `pad_value` is cast into the input dtype. `resample_linear` still returns `float64`: it computes new values, and the interpolation runs in double precision.
- **Quat datasets no longer store duplicate quaternion arrays.** With `representation="quat"` and `include_quaternions=True`, the primary `joint_data` already is the quaternion array; the on-disk duplicate `joint_quats` copy is gone (~50% smaller quat datasets) and `load_preprocessed` aliases `clip["joint_quats"]` to `clip["joint_data"]` instead. Files written by older versions still load unchanged.

### Fixed

- **`collate_motion_batch` validity masks were wrong for cropped clips — `length` now means valid frames in the returned tensor.** `MotionDataset` / `OnTheFlyDataset` `__getitem__` used to report the pre-standardization clip length, so whenever `target_length` *cropped* a clip (e.g. 150 frames → 100), the collate mask was built from a length larger than the tensor and silently clamped to all-True — correct by accident for cropping, but the batch `lengths` tensor still carried the stale 150. `length` is now `min(original_length, target_length)`: the number of valid frames actually present in the returned tensor (padded frames excluded, cropped clips report `target_length`). User-visible semantics change for code that read `length` / `lengths` as the original clip length — recover the original length from your clip arrays before the dataset if you need it.
- **`collate_motion_batch` raises on mixed label presence.** A batch where some items carry `label` and others don't used to either silently drop all labels or die in a `KeyError`, depending on which item came first; it now raises a `ValueError` naming the first offending batch index.
- **`pybvh_ml.torch` no longer masks broken torch installations.** The import guard now distinguishes "torch not installed" (clear install hint) from "torch present but failing to import" (e.g. a missing CUDA library), which previously had its real traceback rewritten into a misleading "install torch" message.
- **`set_epoch()` had no effect on DataLoader worker processes.** The epoch was a plain attribute, so workers kept the copy pickled at startup: with `persistent_workers=True` every epoch silently replayed the epoch-0 augmentation — and the missing-`set_epoch` warning machinery was pickled as "already emitted", so nothing flagged it. The epoch now lives in a shared-memory `multiprocessing.Value` that workers inherit at creation (fork and spawn both), making the documented DistributedSampler-style contract hold in every DataLoader configuration; a `num_workers=2, persistent_workers=True` regression test asserts bit-equality with the single-process reference per epoch, under a fork and a spawn loader alike. The `Value` is built from an explicit **spawn** context, which is load-bearing rather than incidental: a fork-context lock is an anonymous semaphore, unlinked at creation, whose handle unpickles into a spawn-started worker without complaint and then segfaults it on first use — so on Linux (where fork is the process default) `DataLoader(..., multiprocessing_context="spawn")`, the configuration PyTorch recommends for CUDA in workers, died with an untraceable "worker exited unexpectedly". A spawn-context lock is named, so it survives inheritance and reopen-by-name both. Note that a spawn loader also pickles the dataset itself, so an `AugmentationPipeline` configured with `lambda` kwargs — the form used throughout the documentation — needs module-level callables there. `set_epoch` now also rejects negative epochs (they would crash `SeedSequence` mid-training). Trade-off, documented on both classes: dataset instances can no longer be `deepcopy`-ed or `torch.save`-ed directly (shared state travels only via process inheritance).
- **`sample_temporal(mode="test", num_samples=N)` returned N identical clips.** The internal rng was re-seeded to 0 on every draw, so "multiple independent samples" were bit-equal copies; the rng is now created once and threaded through every draw — test mode yields distinct samples that are still deterministic across calls.
- **`standardize_length` rejects `target_length < 1`.** A negative target used to silently return a wrong-length array via Python negative-slice truncation (`target_length=-3` on 10 frames returned 7).
- **`unpack_from_flat` validates channel divisibility.** Unpacking quat-packed data (D = 3 + J·4) with the default `joint_channels=3` used to mis-reshape into garbage or die in a raw NumPy reshape error; a clean `ValueError` now names `joint_channels` and the residual column count.
- **`unpack_from_ctv` / `unpack_from_tvc` validate `root_channels`.** Slicing past the channel axis is silent in NumPy, so asking for more root channels than the array has returned a narrower `root_pos` than requested — the wrong width, with no error, propagating into whatever consumed it. Both now raise a `ValueError` naming `root_channels` and the array's channel count, matching what `unpack_from_flat` already did for its own divisibility check.
- **`pack_to_ctv` returns a C-contiguous array** instead of a transpose view — `torch.from_numpy(...).view(...)` and other C-contiguity assumptions no longer trip on it.
- **HDF5 export crashed on non-ASCII filenames.** The `filenames` dataset was written with a fixed ASCII bytes dtype (`"S"`), so any non-ASCII clip stem raised `UnicodeEncodeError` at the final save step. Stems are now stored as variable-length UTF-8 strings; loading is unchanged.
- **Unrecognized dataset extensions raise up front instead of writing to a different path.** A typo'd output suffix (e.g. `.dat`) used to fall through to `np.savez`, which silently appends `.npz` — the dataset landed at a path the caller never named and `load_preprocessed` on the original path failed with `FileNotFoundError`. `preprocess_directory` and `load_preprocessed` now validate the extension (`.npz` / `.hdf5` / `.h5`) before any file I/O, and `representation` is validated before the directory is parsed rather than after the full load.
- **Degenerate rigs no longer break harmonize target resolution, or get reported as corrupt.** `Bvh.rest_up` is `None` for a skeleton whose rest pose spans no direction. Three separate consequences are fixed. A `None` key in the uniformity audit used to crash the majority tie-break with a `TypeError` (or, worse, resolve a `None` reorientation target) — such rigs are now filed under the audit key `"unknown"` and excluded from majority resolution, while staying visible in the returned audit. That string key is also what makes the audit round-trip: JSON object keys must be strings, so the saved `uniformity_json` used to read back a `None` key as the string `"null"` and no longer equal the dict `preprocess_directory` returned. And an unmeasurable rest-up is no longer counted as *disagreeing* with the animation-derived `world_up` (`None != "+y"` is true), which used to list the rig in `rest_anim_mismatch` and fire the "tensors will live in a different reference frame" warning for a corruption that had not been diagnosed — a mismatch needs two measured axes.
- **A rest-up target that cannot be applied fails with the filenames.** `target_rest_up` — passed explicitly, or filled from the dataset majority under `harmonize=True` — sends every clip through `reorient_rest_up`, which needs a measurable rest-pose up axis to rotate *from*; a degenerate rig made pybvh raise from inside the harmonize loop, naming no file, for a kwarg the caller may never have written. `preprocess_directory` now checks first and raises naming the offending stems and the recovery (`filter_fn`, or drop the target).
- **Harmonize can no longer resolve a target signature no clip can satisfy.** Each axis's majority was resolved independently, so a heterogeneous corpus could produce a `target_rest_forward` parallel to the resolved `target_world_up` — a combination that occurs in no clip, since the two majorities are measured over different subsets. pybvh rejects it per clip (rest-forward is reached by a ground-plane rotation), so `harmonize=True` died with an axis-parallelism message naming no file and no kwarg — and, because harmonize runs before the skeleton-compatibility gate, that message also masked genuine hierarchy mismatches. Rest-forward candidates parallel to the resolved up axis are now excluded from the majority; if every observed value is parallel, rest-forward is left unharmonized with a `UserWarning` saying so. An explicit `target_rest_forward` parallel to the effective world up raises up front, naming both kwargs, on the `harmonize=True` and the direct `target_*` paths alike.
- **`mirror` with `representation="euler"` corrupted L/R pairs whose members use different Euler orders.** The left/right swap ran on raw euler triples before the order-aware conversion, so a left joint's angles were decoded with the right joint's Euler order (and vice versa) whenever a pair mixed orders. The convert-through-quats branch now converts first and swaps in quaternion space — matching what the quat-caching pipeline variant always did. Uniform-order datasets are unaffected (the two orderings are equivalent there). Present in shipped 0.4.0.
- **The quat-caching pipeline handed representation-less custom steps quaternion-space data.** With `cache_quats=True` (the default), a user-defined step whose kwargs carried no `representation` received `joint_data` in whatever internal representation the previous built-in step left behind — quaternions after noise/speed/dropout — while `cache_quats=False` handed it the pipeline's declared representation. A shape-agnostic custom step silently corrupted data and the two dispatch paths diverged. Unknown steps now always receive the pipeline's current declared representation (the most recent step carrying a `representation` kwarg), matching the direct path bit for bit.
- **`repr(AugmentationPipeline)` crashed on custom steps that aren't plain functions.** `functools.partial` objects and callable instances — the two natural ways to bake configuration into a custom step — carry no `__name__`, which the repr read unguarded and died on with `AttributeError`. Step names now unwrap `partial` to the function it wraps and otherwise fall back to the class name; the same resolution names steps in `return_params` records.
- **`representation="rotmat"` crashed in every augmentation function and the quat-caching pipeline.** pybvh-ml carries rotation matrices flat as `(F, J, 9)` (the layout `convert_rotations` documents and produces), but the augmentation conversion helpers passed that array straight to `pybvh.rotations.convert`, which expects `(..., 3, 3)` — every advertised rotmat augmentation raised a reshape `ValueError`. The flat↔3×3 adaptation now happens at the conversion boundary, exactly as the standalone conversion function already did, and the staged pipeline state routes through the same shared helpers (one conversion implementation instead of two). Present in shipped 0.4.0.
- **Euler joint data was silently treated as degrees while pybvh stores radians.** All euler↔quaternion conversion sites (the augmentation helpers, the quat-caching pipeline state, and the standalone conversion surface) passed `degrees=True` to `pybvh.rotations.convert`, but `Bvh.joint_angles` — what `extract_repr(bvh, "euler")` hands out — has been radians since pybvh 0.7.0. Every augmentation with `representation="euler"` and every euler-side conversion call shrank rotations ~57× on the way into quaternion space and re-inflated them on the way out: `rotate_vertical` corrupted the root joint, `add_joint_rotation_noise` amplified its perturbations ~57×, and euler→quat/6d/axisangle/rotmat conversions produced wrong rotations. Present in shipped 0.4.0. The bug was invisible to self-inverse round-trip tests (a consistent unit error cancels); the suite now compares euler paths against pybvh ground truth (`bvh.to_quat()`) for all five augmentation functions, the staged pipeline, and both conversion functions.
- **The sdist no longer ships a partial, non-runnable `tests/` directory.** The 0.4.0 sdist carried two test files without the fixtures or data they need to run (stale build metadata swept them in). A `MANIFEST.in` now prunes every non-package tree — tests, tutorials, data, docs, gallery, scripts, and the built site — so the sdist holds exactly the package sources; the wheel was always clean.
- **`AugmentationPipeline` outputs never alias the inputs.** The staged path (`cache_quats=True`, the default) could hand back the caller's own `root_pos` / `joint_rot` arrays when no step fired and no representation change ran, and the staged rotation-noise variant returned the caller's `root_pos` unaliased when `sigma_pos == 0` — in both cases later in-place edits on the "augmented" output would corrupt the caller's (e.g. a Dataset's cached) arrays. Both paths of `pipeline(...)` now guarantee freshly allocated outputs. **The guarantee is the pipeline's, not the individual functions'**: a single augmentation may return a stream that shares storage with its input when it does not touch that stream — `add_root_position_noise` passes `joint_rot` through by reference, and it is the only one that does today. Read-only fields are what makes that safe (nothing can write through the shared view), so the distinction matters only if you were counting on a function-level copy.

### Documentation

- `packing._center` docstring now states explicitly that pybvh-ml's `center_root` subtracts the full 3D first-frame root position — distinct from pybvh 0.8.0's `centered="first"`, which is ground-plane-only.
- `pybvh_ml.packing` docstrings clarify the root zero-padding: in `(C, T, V)` / `(T, V, C)` layouts the root vertex's position fills channels `0:3`, and when the joint representation has more than 3 channels the root's channels `3:C` are zero padding — the position values themselves are unchanged.
- `mirror` documents what an incomplete `lr_joint_pairs` does. The reflection is applied to every joint and the pair list only controls which ones additionally swap slots — correct for midline joints, silently wrong for a lateral joint whose partner is missing, which mirrors in place instead of moving to its partner's slot with no error raised. A `Notes` section also names the convention: mirroring happens in parent-local rotation space (matching `pybvh.transforms.mirror`), which equals a world-space reflection only for a laterally symmetric rest pose, and `lateral_axis` is an assumption here rather than the rest-pose measurement `Bvh.mirror` performs.
- `get_body_partitions` states that its grouping is a guess from English joint names, not skeleton geometry, and that `other` is the "no keyword matched" bucket to check before trusting the result — while a joint that matched the *wrong* keyword lands in a named group and is indistinguishable from a correct match.
- `standardize_length` documents `pad_value` as a convention: a constant appended at the end (not front-padded, not edge-repeated), whose `0.0` default is a valid feature value but not a valid rotation for `quat` / `6d` / `rotmat` arrays — no scalar expresses the identity rotation for those, so padded frames must be masked.
- `speed_perturbation_arrays` and `dropout_arrays` name their interpolation convention: rotations are slerped along the **short** arc (`quat_slerp(shortest=True)`), the alternative being `shortest=False`, which preserves a genuine turn beyond 180° — not exposed here because a per-frame stencil cannot tell the two apart. The consequence stated where it bites: with `representation="quat"` an output frame can come back as `-q` relative to its input, the same rotation in the nearer hemisphere, so raw-component diffs against the input read as corruption when nothing is wrong. Other representations cannot observe the sign; `pybvh.rotations.quat_unwrap` makes a sequence hemisphere-continuous.
- `rotate_vertical` names its pivot: the rotation is about the **world origin**, so an uncentered clip sweeps along an arc rather than turning on the spot, while the alternative convention — a pivot at the character's first-frame root, projected to the ground — is turn-in-place. The two coincide exactly when the first frame's root is at the origin, which is what `center_root=True` produces, so the packing and Dataset paths already get turn-in-place.
- `uniform_temporal_sample` corrects what `mode="test"` does: both modes *draw* their per-segment offsets from the generator, and test mode differs by defaulting to a fixed `default_rng(0)` — which is what makes its indices repeatable. The parameter description previously said test mode "takes the segment's first frame", which is true only in the short-clip regime and contradicted the function's own Notes section.
- **pybvh-ml states, and now tests, that it never mutates process-wide state.** No `torch.set_float32_matmul_precision`, `use_deterministic_algorithms`, `set_default_dtype`, `set_num_threads`, `manual_seed` or `torch.backends` flag; no `np.seterr` / `np.random.seed` / print options; no `os.environ`, warning filters or logging configuration — at import time or at call time. Precision, determinism, threading and seeding are application policy, and a data library that sets them makes `import pybvh_ml` change a model's numbers invisibly. This was already true; it was never written down, which is what let it be true by accident. It is now charter design principle 6, and `tests/test_no_global_state_mutation.py` enforces it with an AST scan of the package plus a fresh-interpreter import probe that diffs the observable global state. Randomness stays passed-in (`rng=`, `seed=`), never installed.
- The `AugmentationPipeline` docstrings state that pipeline-level `representation` / `euler_orders` defaults and the auto-forwarded `rng` reach only parameters a step *names*: a `**kwargs` catch-all means the function tolerates unknown keys, not that it wants these, so such a step is called with exactly its own kwargs.

## [0.4.0] - 2026-05-14

Heterogeneous-dataset support pass driven by an external maintainer report
on `preprocess_directory`'s UX gaps. Pairs with pybvh 0.7.0 — minimum version
bumped accordingly.

### Breaking changes

- **`require_matching_topology` kwarg removed from `preprocess_directory`.**
  - **Why**: the flag advertised a fallback that didn't exist. Setting it
    to False let the per-clip topology check skip, but the downstream
    `compute_normalization_stats` (which routes through pybvh's
    `batch_to_numpy`) re-ran the same check and raised anyway. The "lenient
    pre-0.3 behavior" the docstring promised was dead code — the only
    observable effect of `False` was a less informative error from a deeper
    stack frame.
  - **Migration**: drop the kwarg. For heterogeneous datasets, pass
    `harmonize=True` instead (see below); for incompatible hierarchies
    that need bone retargeting, pre-call `pybvh.harmonize(reference=...)`.
- **Compatibility check is now representation-aware.** Clips that share
  joint hierarchy but disagree on per-joint Euler orders are accepted for
  rotation-invariant representations (`"6d"` / `"quaternion"` / `"rotmat"`),
  where the saved tensor's channel layout is order-agnostic. Order-sensitive
  representations (`"euler"` / `"axisangle"`) still require channel equality.
  - **Why**: the previous uniform-check rejected legitimately compatible
    datasets (same skeleton, half the clips in XZY, half in ZYX) for users
    on 6D / quaternion representations, who'd get the strictness of the
    least-flexible representation regardless of what they were extracting.
  - **Migration**: most users are net-better off — fewer false rejections.
    Datasets that previously raised on Euler-order mismatch under `"6d"` etc.
    now succeed. For `"euler"` / `"axisangle"` users, the recovery is
    `harmonize=True` or an explicit `target_euler_order=` on
    `pybvh.harmonize` before preprocessing.
- **Minimum pybvh version: 0.7.0.** Required for `Bvh.matches_hierarchy`,
  `Bvh.matches_channels`, `Bvh.source_path`, and
  `pybvh.harmonize(target_euler_order=..., return_report=True)`. Older pybvh
  installs will fail at import.
- **`bvh.joint_angles` is radians-native (silent breaking via pybvh 0.7.0).**
  pybvh 0.7.0 moved the deg↔rad boundary entirely to I/O: `read_bvh_file`
  converts deg→rad on read and `write_bvh_file` converts rad→deg on write,
  so every value in `bvh.joint_angles` is now ~57× smaller than before.
  pybvh-ml's internals already operated in radians (`np.radians(angle_deg)`
  on user input, quaternion math throughout), so this is a no-op
  internally — but user code that did `np.deg2rad(bvh.joint_angles)` before
  feeding pybvh-ml is now a no-op and must be dropped. The unit-test cross-
  checks against `pybvh.transforms.rotate_angles_vertical` / `mirror_angles`
  were updated to compare in radians (`rotmat_to_euler(degrees=False)`).
- **`bvh.joint_velocities()` / `bvh.joint_accelerations()` now return
  `(F, J, 3)`, not `(F, N, 3)`** (silent breaking via pybvh 0.7.0).  The
  `(F, J, 3)` layout is joint-axis aligned with `joint_data` /
  `joint_angles` (no end sites). pybvh-ml's `preprocess_directory(include_velocities=True)`
  now stores arrays of this tightened shape — code that indexed velocities
  by node-axis must switch to `bvh.node_velocities()` upstream or adjust
  axis indexing downstream.

### Added

- **`harmonize=True` kwarg on `preprocess_directory`** — one-line opt-in for
  the common heterogeneous-dataset workflow. Runs `pybvh.harmonize` against
  the first clip with `return_report=True`, resolving each target axis from
  the explicit `target_*` kwarg when set or the majority value from the
  uniformity audit when not. For order-sensitive representations, also
  resolves a `target_euler_order` (most-common per-joint order across the
  dataset). Hierarchy mismatches raise loudly with the dropped filenames
  and pybvh's drop reasons — no silent shrinkage, which was the original
  failure mode the maintainer report flagged.
- **`target_euler_order` kwarg on `preprocess_directory`** — canonical
  Euler order to unify joint angles to, honored only when `harmonize=True`
  and the representation is order-sensitive (silently ignored otherwise).
- **`uniformity["harmonized_to"]`** in the returned summary, populated when
  `harmonize=True` ran. Carries the resolved target signature
  (`{"target_world_up": "+z", ...}`), per-stage modification counts
  (from `HarmonizeReport.applied_stages`), and the full report serialized
  via `dataclasses.asdict` — JSON-native and ready to embed in dataset
  metadata for an auditable transformation trail.

### Changed

- **Compatibility-check error messages** now name both the reference clip
  and the divergent clip, distinguish hierarchy mismatch from channel
  mismatch, and point at the right recovery (`harmonize=True` for channel,
  filter / `harmonize(reference=...)` for hierarchy). Uses each clip's
  `Bvh.source_path` when set (shipped by pybvh 0.7.0), falling back to the
  caller-supplied filename stem.
- **Rest-up disagreement warning recovery advice rewritten.** The previous
  warning suggested `target_rest_up='<axis>'` as the only fix, which fails
  silently when the file's rest pose is authoritative and animation-frame
  inference is the wrong one (the maintainer-report's case). The new text
  names both recovery paths and flags `world_up='<axis>'` (override at
  parse time) as the more common fix.

## [0.3.0] - 2026-04-20

### Breaking changes

- **Augmentation functions and `AugmentationPipeline.__call__` are now
  keyword-only.**  Every public augmentation (`rotate_vertical`, `mirror`,
  `add_joint_noise`, `speed_perturbation_arrays`, `dropout_arrays`) and the
  pipeline's `__call__` require named arguments; positional calls raise
  `TypeError` at invocation.
  - **Why**: `root_pos` and `joint_data` are both ndarrays with a shared
    leading dim `F`, so a swapped positional call silently corrupts rather
    than raising.  Combined with the root-first / joint-first flip below,
    this was a two-foot gun.  Keyword-only makes the swap literally
    unexpressible.
  - **Migration**: name each argument at every call site.
    `rotate_vertical(pos, quats, 45.0, "+y", representation="6d")` →
    `rotate_vertical(root_pos=pos, joint_data=quats, angle_deg=45.0, up_axis="+y", representation="6d")`.
    Same for the other augmentations and for
    `pipeline(root_pos=..., joint_data=..., rng=...)`.
- **Augmentation functions and `AugmentationPipeline` now take and return
  `(root_pos, joint_data)` instead of `(joint_data, root_pos)`.**  Affects
  `rotate_vertical`, `mirror`, `add_joint_noise`,
  `speed_perturbation_arrays`, `dropout_arrays`, and `AugmentationPipeline.__call__`.
  - **Why**: the previous joint-first order was inconsistent with pybvh's
    `Bvh.from_*` / `Bvh.to_*` and with pybvh-ml's own `pack_to_flat` /
    `extract_repr`, which are root-first.  The mismatch forced users to
    mentally swap arguments at every boundary between augmentation and
    packing — a footgun on shape-compatible inputs.
  - **Migration**: swap argument order (and now name them) at every call
    site.  `new_q, new_p = rotate_vertical(q, p, 45, "+y", representation="6d")`
    → `new_p, new_q = rotate_vertical(root_pos=p, joint_data=q, angle_deg=45, up_axis="+y", representation="6d")`.
    Same for pipeline calls.
- **Per-representation augmentation functions unified into one function per
  operation.**  `rotate_quaternions_vertical` / `rotate_rot6d_vertical` →
  `rotate_vertical(..., representation="quaternion" | "6d" | "axisangle" |
  "rotmat" | "euler")`.  Same for `mirror_quaternions` / `mirror_rot6d` →
  `mirror`, and `add_joint_noise_quaternions` → `add_joint_noise`.
  - **Why**: five functions per operation (one per representation) bloated
    the surface and forced users to refactor every call site when switching
    representations.  A single parameterized function covers every supported
    representation and keeps the 6d fast paths internal.
  - **Migration**: rename calls and add `representation=`.
    `rotate_quaternions_vertical(p, q, 45, "+y")` →
    `rotate_vertical(root_pos=p, joint_data=q, angle_deg=45, up_axis="+y", representation="quaternion")`.
- **Vertical/mirror axis arguments are signed-axis strings** instead of
  integer indices.
  - `up_idx: int` (0/1/2) → `up_axis: str` (one of `'+x'`, `'-x'`, `'+y'`, `'-y'`,
    `'+z'`, `'-z'`).
  - `lateral_idx: int` → `lateral_axis: str` (same accepted values; mirror is
    sign-invariant so `'+x'` and `'-x'` produce identical results).
  - **Why**: the previous unsigned-index API silently rotated in the *opposite*
    direction on `-y` / `-z` up skeletons — same latent bug pybvh fixed in its
    own `rotate_vertical` in 0.6.0.  Typical call site becomes
    `up_axis=bvh.world_up`, which is correct by construction.
  - **Migration**: `up_idx=1` → `up_axis="+y"`, `lateral_idx=0` → `lateral_axis="+x"`.
    For dynamic selection, build the string from the signed axis: `up_axis=bvh.world_up`.
    Invalid strings raise `ValueError` — no silent mis-rotation.
- **`MotionDataset.use_quats_for_augmentation` is removed.** The flag silently
  discarded its own output — augmented quaternions were never re-packed, so
  only the side-effect on `root_pos` survived.  Users who need quat-space
  augmentation on a non-quat primary representation should convert inside the
  `AugmentationPipeline` themselves (via `convert_arrays`), or preprocess with
  `representation="quaternion"`.
- **`standardize_length(method="resample")` is now `method="resample_linear"`.**
  The old name emitted a warning on every call for a decision the caller should
  make at authoring time.  The runtime warning is gone; the new name is
  explicit about the linear-interp semantics.  Still not correct for rotation
  arrays — resample rotations with `pybvh.Bvh.resample()` (SLERP) before extraction.
- **Per-epoch augmentation requires `dataset.set_epoch(epoch)`.** The previous
  `seed + idx` composition produced the same augmentation every epoch,
  defeating the purpose of augmentation.  The new scheme composes
  `(seed, epoch, idx)` through `numpy.random.SeedSequence`.  Call
  `dataset.set_epoch(epoch)` at the top of each epoch — same contract as
  `torch.utils.data.distributed.DistributedSampler`.  With `seed=None`, each
  `__getitem__` uses fresh OS entropy (simplest; no reproducibility).
- **`preprocess_directory(require_matching_topology=True)` is the new default.**
  Mixing skeletons in one output silently produced garbage downstream.  Every
  loaded clip must now match the first clip's `joint_names` and `euler_orders`;
  otherwise `ValueError` points at `pybvh.harmonize()`.  Pass
  `require_matching_topology=False` for the lenient pre-0.3 behaviour.
- **Bumped pybvh floor to `>=0.6.0`.** All deprecated `bvh.get_frames_as_*` /
  `bvh.set_frames_from_*` calls have been migrated to the new `to_*` / `from_*`
  names.  `bvh.to_{quaternions,6d,axisangle,rotmat}` now return a 2-tuple
  (pybvh 0.6.0 change); if your own code still unpacks a 3-tuple
  (`_, data, _ = bvh.to_6d()`), switch to `_, data = bvh.to_6d()`.  If your
  pipeline imports from pybvh directly, migrate at the same time to avoid
  `DeprecationWarning` noise.

### Added

- **`AugmentationPipeline.standard(skeleton_info, ...)` classmethod.**  Opinionated
  factory that builds the canonical `rotate + mirror + noise + speed` pipeline
  from a `skeleton_info` dict (as returned by `get_skeleton_info` or
  `load_preprocessed`), replacing the ~20-line boilerplate every downstream
  project was writing.  Each step is optional: pass `None` (or `0` for
  `mirror_prob`) to skip it.  For anything beyond what these kwargs expose,
  build the pipeline directly with the `(fn, prob, kwargs)` constructor — this
  factory is the blessed common case, not a wrapper around every knob.
- **`MotionDataset` and `OnTheFlyDataset` warn once** when `seed` is set but
  `set_epoch(epoch)` was never called.  Without a seed change per epoch the
  pipeline produces identical augmentation every epoch — a quiet correctness
  bug that surfaces as a flat validation curve.  The warning fires on the
  first `__getitem__` call of a seeded dataset; call `set_epoch(0)` at the
  top of training to acknowledge the contract even when `epoch=0`, or pass
  `seed=None` for fresh OS entropy each call.
- **`AugmentationPipeline` quaternion cache (`cache_quats=True` default).**
  Shares one quaternion conversion across compatible built-in augmentations
  instead of each step independently calling `_to_quats` / `_from_quats`.
  Measured on 20 clips × full-length real clips across three datasets:
  - 6d representation: **~1.5×** speedup
  - axisangle / euler: **~3×** speedup
  - quaternion: neutral (nothing to cache)
  User-defined augmentations not registered in the internal dispatch table
  are supported transparently — the pipeline flushes the cache, converts
  joint data back to the step's declared representation, calls the function
  normally, and resumes staging cold afterward.  Set `cache_quats=False` for
  historical bit-exact behavior.
- **`preprocess_directory` gained `target_world_up`, `target_rest_forward`, and
  `target_rest_up` kwargs** for harmonizing heterogeneous datasets before
  the stats + topology check.  Each defaults to `None` (no reorientation).
  When set, every loaded clip is passed through the corresponding
  `bvh.reorient_world_up` / `reorient_rest_forward` / `reorient_rest_up` so
  downstream extraction sees consistent axes.  FK positions are preserved;
  joint-angle numbers change.
- **Aggregated `UserWarning` for heterogeneous datasets.**  After loading,
  `preprocess_directory` inspects every clip's animation `world_up`, rest-
  pose forward axis, and rest-pose up axis.  If files disagree on any,
  one summary warning per category is emitted with the distribution,
  first 3 example filenames per minority value, and the kwarg that would
  fix it.  An additional aggregated warning fires when any file's rest-
  pose up disagrees with its own animation-derived `world_up` — the
  condition `target_rest_up` repairs, which silently corrupts every
  rotation representation (not just Euler) otherwise.  The per-file pybvh
  `"Rest pose suggests world up…"` warning is suppressed during load (via
  `read_bvh_file(..., warn_on_world_up_disagreement=False)`) in favor of
  this batch-level message.  Suppressed per-category when the corresponding
  `target_*` kwarg is explicitly set.
- **`uniformity` key in the `preprocess_directory` return dict.**  Maps
  `{"world_up": {axis: [stems, …]}, "rest_forward": {…}, "rest_up": {…},
  "rest_anim_mismatch": [stems, …]}` — a machine-readable snapshot of
  the pre-reorient state, useful for CI gates that want to fail on
  cross-file heterogeneity.  `rest_anim_mismatch` lists files whose
  rest-pose up disagrees with their animation-derived `world_up`.
- **`include_velocities` / `include_foot_contacts` kwargs on `preprocess_directory`.**
  Computes per-joint linear velocities (via `bvh.joint_velocities()` with
  central-stencil edge-padded defaults) and binary foot-contact labels (via
  `bvh.foot_contacts()` with `method="combined"`) per clip, stored alongside
  the primary arrays.  Static features — **not** refreshed after augmentation,
  so use for evaluation / targets, not as augmentation-invariant training
  inputs.  `skeleton_info["foot_joints"]` records the detected foot joint names.
- **`parallel=` / `max_workers=` kwargs on `preprocess_directory`.** Threaded
  BVH loading via `ThreadPoolExecutor`; speeds up large-directory
  preprocessing where I/O dominates.
- **`skip_errors=` / `world_up=` / `lr_mapping=` / `filter_fn=` kwargs on
  `preprocess_directory`.** `skip_errors` / `world_up` / `lr_mapping` are
  pass-throughs to `pybvh.read_bvh_file` (`skip_errors` emits `UserWarning`
  per skipped file and continues).  `filter_fn(filename_stem) -> bool`
  excludes files before load, saving I/O and memory when preprocessing a
  subset of a large directory.
- **`set_epoch(epoch)` on `MotionDataset` and `OnTheFlyDataset`.** Required
  for reproducible per-epoch augmentation (see Breaking changes).
- **`extract_repr(bvh, representation)` as a public function** in
  `pybvh_ml.preprocessing`.  Replaces the cross-module private import
  `_extract_repr` used by `OnTheFlyDataset`.
- **`lr_mapping` entry in `get_skeleton_info(bvh)` output.** Mirrors
  `bvh.lr_mapping` (name-keyed dict or `None`).
- **`load_preprocessed` output dict now includes `constant_channels`** when
  the file was written by pybvh-ml ≥ 0.3.  Absent for older files.
- **`py.typed` marker** ships with the package; downstream mypy users now
  see the type annotations.
- **README sections** on harmonizing heterogeneous datasets and per-epoch
  reproducible augmentation.
- **`AugmentationPipeline` docstring note on composition hazards** (mirror ∘
  rotate sign flip, speed perturbation changes `F`, noise order semantics).
- **Runnable tutorial notebooks** under `tutorials/`: end-to-end pipeline,
  augmentation visualized, and heterogeneous preprocessing.  Exercised in CI
  via `pytest --nbmake`.

### Changed

- **Rest-pose axis detection in `preprocess_directory` uses pybvh's
  public `Bvh.rest_up` and `Bvh.rest_forward` properties** instead of
  the private `pybvh.tools._rest_upward` /
  `rest_pose_coords + forward_at(coords=...)` round-trip.  Both
  accessors were added upstream in response to feedback requests from
  this project.
- **`pybvh.harmonize` now uses `target_world_up` (renamed from
  `target_up`) and gains `target_rest_forward` / `target_rest_up`
  kwargs**, aligning its reorient surface with
  `preprocess_directory`'s three `target_*` kwargs.
- **`pybvh_ml.metadata.REPR_CHANNELS` is re-exported from
  `pybvh.rotations.REPRESENTATION_CHANNELS`.** pybvh promoted this constant
  to its public surface; the local copy is dropped.  `pybvh_ml.convert`
  already re-used `metadata.REPR_CHANNELS` and continues to do so.
- **`pybvh_ml.convert.convert_arrays` is a thin wrapper over
  `pybvh.rotations.convert`** added in pybvh 0.6.0.  The internal
  `_euler_to_rotmat_per_joint` / `_rotmat_to_euler_per_joint` helpers are
  gone — per-joint Euler orders are now handled natively by
  `rotations.euler_to_rotmat(angles, ['ZYX', ...])`.
- **`get_edge_list(bvh, include_end_sites=True)` uses `bvh.node_edges`**
  (new pybvh 0.6.0 property) instead of traversing `bvh.nodes` manually.
- **`OnTheFlyDataset.__getitem__` imports `extract_repr` at module scope**
  instead of inside the hot path.

### Fixed

- **`AugmentationPipeline` auto-forwards `rng`** to augmentation functions
  that accept it (via signature inspection).  Previously, functions like
  `add_joint_noise` and `dropout_arrays` received `rng=None` and created
  unseeded generators, breaking reproducibility.  User-provided `rng`
  kwargs still take precedence.
- **`representation="euler"` augmentation path no longer raises.**  The
  internal `_to_quats` / `_from_quats` helpers passed `euler_orders=…` to
  `pybvh.rotations.convert`, but the pybvh API is `order=…`.  Every
  euler-path call through `add_joint_noise`, `speed_perturbation_arrays`,
  `dropout_arrays`, `rotate_vertical` (non-6d), or `mirror` (non-6d) was
  silently broken.  Fix also threads `degrees=True`, matching the existing
  `convert_arrays` behavior.
- **`preprocess_directory` double-call bug.** The per-representation
  extraction was a dict of lambdas, each invoking `bvh.to_*()` twice (once
  for `[0]`, once for `[1]`).  Forward kinematics + rotmat conversion
  therefore ran twice per clip.  Now runs once; measurable throughput
  improvement on non-Euler representations, larger when
  `include_quaternions=True`.
- **`preprocess_directory(include_quaternions=True)` also shares one FK
  pass.** When the primary representation is `"6d"` or `"axisangle"` (both
  of which pivot through rotmat), we now call `bvh.to_rotmat()` once and
  derive both the primary and the quaternion secondary from the shared
  rotation matrix via `rotations.rotmat_to_rot6d` / `rotations.rotmat_to_quat`.
  Halves the FK + rotmat work on that hot path.
- **`get_lr_pairs(bvh)` now just returns `list(bvh.lr_pairs)`.** Uses the
  cached index-space property added in pybvh 0.6.0.

## [0.2.0] - 2026-03-31

### Added

- **`uniform_temporal_sample`** — PySKL-style uniform segment sampling with three regimes (short/wrapping, dense/gap-insertion, uniform/segment-based); train mode with random offsets, test mode deterministic
- **`sample_temporal`** — convenience wrapper that applies sampled indices to an array with wraparound and multi-sample support
- **`add_joint_noise_quaternions`** — Gaussian rotation noise on `(F,J,4)` quaternion arrays via random noise generated as axis-angle perturbations and converted to quaternions; optional root position noise
- **Callable kwargs in `AugmentationPipeline`** — kwargs values can now be callables of the form `lambda rng: value`, resolved per invocation for random parameter sampling (e.g., random rotation angles, random speed factors)

## [0.1.0] - 2026-03-31

### Added

- **Tensor packing** — `pack_to_ctv`, `pack_to_tvc`, `pack_to_flat` and round-trip `unpack_from_*` inverses; root position as vertex 0, zero-padded to match joint channel count
- **Quaternion augmentation** — `rotate_quaternions_vertical`, `mirror_quaternions`, `speed_perturbation_arrays`, `dropout_arrays` operating on `(F,J,4)` arrays with SLERP interpolation
- **6D augmentation** — `rotate_rot6d_vertical`, `mirror_rot6d` operating directly on `(F,J,6)` arrays, avoiding the quaternion round-trip in hot paths
- **`AugmentationPipeline`** — composable augmentation sequence with per-step probabilities and seeded rng
- **`convert_arrays`** — convert between euler, quaternion, 6D, axis-angle, and rotation matrices on `(F,J,C)` arrays, with per-joint Euler order support
- **Preprocessing** — `preprocess_directory` to batch convert BVH directories to npz or hdf5 datasets with normalization stats; `load_preprocessed` to read them back
- **Skeleton graph metadata** — `get_edge_list`, `get_lr_pairs`, `get_body_partitions`, `get_skeleton_info` for GCN and Transformer models
- **Sequence utilities** — `sliding_window` for fixed-length windowing; `standardize_length` with pad, crop, and resample modes
- **Feature metadata** — `FeatureDescriptor` and `describe_features` for programmatic access to packed array columns
- **PyTorch integration** (optional, `pip install "pybvh-ml[torch]"`) — `MotionDataset`, `OnTheFlyDataset`, `collate_motion_batch` for variable-length batching with padding and masks
