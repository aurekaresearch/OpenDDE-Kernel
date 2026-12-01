"""Minimal OpenDDE-Kernel/OpenDDE backend selection examples."""

from __future__ import annotations

import argparse

import opendde_kernel

RECIPES: dict[str, dict[str, str]] = {
    "pairformer": {"profile": "pairformer"},
    "pairformer-torch-fallback": {
        "profile": "pairformer",
        "fallback_backend": "torch",
    },
    "bioir-inference-cueq-training": {
        "inference_backend": "bioir",
        "training_backend": "cueq",
        "bioir_components": "all",
    },
    "bioir-inference-opendde_kernel-training": {
        "profile": "pairformer",
        "inference_backend": "bioir",
        "training_backend": "opendde_kernel",
    },
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", choices=sorted(RECIPES))
    args = parser.parse_args()

    # Enable before importing or constructing the OpenDDE runner/model.
    state = opendde_kernel.enable(**RECIPES[args.recipe])
    print(state)

    # Import and run the application's existing OpenDDE entry point here.


if __name__ == "__main__":
    main()
