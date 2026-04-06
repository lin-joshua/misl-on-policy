# Implementation Plan

## Context

This benchmark repo currently mixes two environment lineages:

- `ant` and `half_cheetah` are instantiated through Gymnasium's stock MuJoCo environments in [`envs/online_env_utils.py`](/scratch/gpfs/EHAZAN/jl5824/misl-in-jax/envs/online_env_utils.py), with benchmark coverage info backfilled by wrappers.
- `quadruped`, `humanoid`, `kitchen`, and `robobin` already use vendored custom environment code, but some of that code was intentionally adapted for the current JAX benchmark runtime rather than copied byte-for-byte from `../contrastive-successor-features`.

Relevant upstream references:

- Branch `alexa` contains a Gymnasium-adapted custom Ant environment and an older environment factory pattern that explicitly preferred custom environments over stock Gymnasium variants.
- `../contrastive-successor-features` contains the original custom CSF environment implementations for Ant, HalfCheetah, DMC Quadruped/Humanoid, Kitchen, and RoboBin.

## Relevant Differences Identified

### Ant

- Current benchmark env: Gymnasium `Ant-v5`.
- Custom env source: local `envs/mujoco/ant_env.py`, derived from the CSF repo.
- Important behavioral difference:
  - Gymnasium Ant yields the modern 105-D observation.
  - The custom CSF Ant yields the older 29-D observation and defines coverage coordinates directly from MuJoCo state.
- Downstream implication:
  - The existing `presets/state_normalizers/ant.npz` is for the 105-D Gymnasium observation and must be refreshed.

### HalfCheetah

- Current benchmark env: Gymnasium `HalfCheetah-v5`.
- Custom env source: local `envs/mujoco/half_cheetah_env.py`, matching `../contrastive-successor-features`.
- Important behavioral difference:
  - The custom env restores the CSF locomotion semantics and native `coordinates` / `next_coordinates`.
- Downstream implication:
  - The state-normalizer preset must match the custom observation shape.

### Quadruped / Humanoid

- These already use vendored custom DMC tasks.
- The current repo intentionally differs from `../contrastive-successor-features` in image plumbing:
  - 64x64 benchmark image path
  - HWC observation layout
  - frame stacking on the last axis
- This divergence is deliberate because the current JAX/Flax encoder stack expects NHWC-style images. Reverting these wrappers to the older CHW behavior would break the training pipeline.

### Kitchen / RoboBin

- These are already vendored custom environments.
- The current repo has benchmark-specific API adaptation:
  - Gymnasium-compatible spaces and wrappers
  - raw image observations instead of flattened image vectors
  - compatibility with the benchmark frame stack and encoder path
- These should stay custom, but they do not need a wholesale revert to the sibling repo version.

## Implementation Steps

1. Replace stock Gymnasium Ant and HalfCheetah construction with the custom CSF locomotion environments.
2. Bring the custom locomotion env classes up to the current Gymnasium/MuJoCo API so they construct and step correctly on the Python 3.12 stack.
3. Keep the benchmark-standardized coverage contract intact:
   - `coordinates`
   - `next_coordinates`
   - `coverage_coords`
4. Preserve the existing JAX-compatible image adaptations for Quadruped, Humanoid, Kitchen, and RoboBin.
5. Make headless MuJoCo rendering reliable for DMC image environments by setting the required EGL environment defaults in the benchmark env path.
6. Add optional `wandb` logging while keeping CSV logging as the canonical artifact for aggregation:
   - CLI flags on `main_benchmark.py`
   - propagation through job materialization
   - per-run initialization in the single-run engine
   - simultaneous CSV + `wandb` metric logging
7. Refresh the locomotion state-normalizer presets so benchmark runs remain operational after the custom env swap.
8. Verify with targeted tests and a small smoke run.

## Risks To Watch

- Ant and HalfCheetah observation-shape changes will immediately invalidate stale normalizer presets.
- DMC pixel envs require EGL in headless execution; benchmark construction can fail if MuJoCo GL is not configured before importing/rendering.
- `wandb` must remain optional so offline/local runs still work when disabled.
- The benchmark aggregation path must continue to read `train.csv` / `eval.csv` unchanged.

## Verification Plan

1. Construct all benchmark envs with `make_online_env(...)`.
2. Confirm every env emits standardized coverage fields.
3. Confirm the updated locomotion envs expose the expected observation dimensions and run through a short benchmark smoke test.
4. Confirm normalizer preset shapes match the custom locomotion env observation spaces.
5. Run unit tests covering env construction, main benchmark orchestration, and state normalizer behavior.
