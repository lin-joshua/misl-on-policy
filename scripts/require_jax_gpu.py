from __future__ import annotations

import json
import os
import sys


def main() -> int:
    try:
        import jax
        import jaxlib
    except Exception as exc:  # pragma: no cover - defensive preflight
        print(
            'Failed to import JAX while GPU support is required: '
            f'{type(exc).__name__}: {exc}',
            file=sys.stderr,
        )
        print(
            f'JAX_PLATFORMS={os.environ.get("JAX_PLATFORMS", "<unset>")}',
            file=sys.stderr,
        )
        return 1

    try:
        devices = list(jax.devices())
    except Exception as exc:  # pragma: no cover - depends on host GPU state
        print(
            'Failed to initialize the JAX GPU backend: '
            f'{type(exc).__name__}: {exc}',
            file=sys.stderr,
        )
        print(
            json.dumps(
                {
                    'jax_version': jax.__version__,
                    'jaxlib_version': jaxlib.__version__,
                    'CUDA_VISIBLE_DEVICES': os.environ.get('CUDA_VISIBLE_DEVICES', '<unset>'),
                    'JAX_PLATFORMS': os.environ.get('JAX_PLATFORMS', '<unset>'),
                },
                indent=2,
                sort_keys=True,
            ),
            file=sys.stderr,
        )
        return 1

    gpu_devices = [device for device in devices if device.platform != 'cpu']
    if not gpu_devices:
        print(
            'Expected JAX to detect at least one GPU device, but only CPU devices are available.',
            file=sys.stderr,
        )
        print(
            json.dumps(
                {
                    'jax_version': jax.__version__,
                    'jaxlib_version': jaxlib.__version__,
                    'default_backend': jax.default_backend(),
                    'devices': [str(device) for device in devices],
                    'CUDA_VISIBLE_DEVICES': os.environ.get('CUDA_VISIBLE_DEVICES', '<unset>'),
                    'JAX_PLATFORMS': os.environ.get('JAX_PLATFORMS', '<unset>'),
                },
                indent=2,
                sort_keys=True,
            ),
            file=sys.stderr,
        )
        return 1

    print(
        json.dumps(
            {
                'jax_version': jax.__version__,
                'jaxlib_version': jaxlib.__version__,
                'default_backend': jax.default_backend(),
                'gpu_devices': [str(device) for device in gpu_devices],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
