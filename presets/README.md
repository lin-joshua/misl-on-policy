State normalizer presets live under [`presets/state_normalizers/`](/scratch/gpfs/EHAZAN/jl5824/misl-in-jax/presets/state_normalizers).

Generate or refresh them with:

```bash
uv run python utils/precompute_state_normalizer_presets.py --overwrite
```

The full six-environment sweep needs a headless MuJoCo/DM Control rendering setup, typically `MUJOCO_GL=egl` and `PYOPENGL_PLATFORM=egl` on a GPU node. The committed runtime auto-normalizer only applies these presets to vector-observation environments; the pixel environments keep their raw image observations unchanged.
