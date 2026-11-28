# SPDX-License-Identifier: GPL-3.0-or-later
"""
VoxelSim FEA - Linear FEA (real material values) for solid mesh parts.

Voxelize a part, solve one linear-elastic load case with a matrix-free,
multigrid-preconditioned conjugate-gradient solver, and view von Mises
stress, displacement and safety factor (yield / stress) on the part's
surface or in a 3D cross-section. Four built-in isotropic material presets
(steel, aluminum, ABS, PP) or custom values (E in GPa, yield in MPa).
"""

from . import properties
from . import operators
from . import ui
from . import viewport_draw

_MODULES = (properties, operators, ui, viewport_draw)


def register():
    for mod in _MODULES:
        mod.register()


def unregister():
    for mod in reversed(_MODULES):
        mod.unregister()


if __name__ == "__main__":
    register()
