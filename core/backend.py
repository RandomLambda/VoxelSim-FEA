# SPDX-License-Identifier: GPL-3.0-or-later
"""Compute-backend selection -- CPU edition.

The CPU-only backend shipped with the hosted extension; it needs nothing
beyond numpy. The GPU edition replaces this file with ``backend_gpu.py``
(done by ``build_extension.py``), which adds an optional CuPy path. Every
other module asks this backend which array library to use."""

import numpy as np

# True only in the GPU edition. Lets the UI hide the GPU controls on the CPU
# build without any per-build code edits.
GPU_BUILD = False


def is_gpu_build():
    return GPU_BUILD


def get_xp(use_gpu=False):
    """Array module to compute with. CPU edition: always numpy."""
    return np


def asnumpy(a):
    """Bring an array back to host numpy (a no-op here)."""
    return np.asarray(a)


def gpu_usable():
    return False


def gpu_device_count():
    """Number of usable CUDA devices. Always 0 in the CPU edition."""
    return 0


def release_memory():
    """Free cached accelerator memory (nothing to do in the CPU edition)."""


def gpu_status():
    return "CPU edition (numpy)"
