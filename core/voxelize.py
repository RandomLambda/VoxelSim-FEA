# SPDX-License-Identifier: GPL-3.0-or-later
"""
Blender side of the voxelization: reads the part, supports and loads from the
scene as numpy triangle arrays and lays out the voxel grid. The inside tests
and the solve run in ``solve_worker`` (bpy-free).

Node/element ordering matches core.fea (element ex + nx*(ey + ny*ez);
node ix + (nx+1)*(iy + (ny+1)*iz); DOFs 3n, 3n+1, 3n+2).
"""

import numpy as np

try:
    from mathutils import Vector
except Exception:  # allow import without Blender (tests)
    Vector = None


def length_scale(scene):
    """Metres per Blender unit. The solver works in metres; Blender's Unit
    Scale says how long one Blender unit is (0.001 in a millimetre scene).
    Like Blender itself, the scale only counts when a unit system is set."""
    us = scene.unit_settings
    if us.system == 'NONE':
        return 1.0
    scale = float(us.scale_length)
    return scale if scale > 0.0 else 1.0


def _world_bbox(obj):
    """Cheap O(8 corners) world-space AABB of an object (no mesh eval)."""
    corners = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
    cmin = np.min([[c.x, c.y, c.z] for c in corners], axis=0)
    cmax = np.max([[c.x, c.y, c.z] for c in corners], axis=0)
    return cmin, cmax


def grid_layout(settings, resolution=None):
    """Single-grid layout for the part: ``(dims, origin, vsize, bbox_min,
    bbox_max)``. The longest side gets ``resolution`` voxels; the other sides
    are rounded to the nearest whole number of voxels and the lattice is
    centred on the bounding box (rounding up would add a systematic extra
    layer of material, rounding to the nearest does not). Several shifted
    grids (``Grid Samples`` > 1) are laid out by ``solve_worker``."""
    part = settings.part
    if part is None:
        raise ValueError("No part set")
    if resolution is None:
        resolution = settings.resolution
    cmin, cmax = _world_bbox(part)
    ext = cmax - cmin
    vsize = float(np.max(ext)) / resolution
    dims = tuple(max(1, round(e / vsize)) for e in ext)
    origin = cmin - 0.5 * (np.array(dims) * vsize - ext)
    return dims, origin, vsize, cmin, cmax


def check_inputs(settings):
    """Fail fast on list entries that can never act: an entry without an
    object, or a support with X, Y and Z all switched off. Without this they
    would be skipped silently and the part would simply not be held."""
    for i, b in enumerate(settings.bearings):
        if b.obj is None:
            raise ValueError(f"Support #{i + 1} has no object assigned -- "
                             f"pick a mesh or remove the entry")
        if not (b.fix_x or b.fix_y or b.fix_z):
            raise ValueError(f"Support '{b.obj.name}' (#{i + 1}) holds "
                             f"nothing: X, Y and Z are all switched off")
    for i, ld in enumerate(settings.loads):
        if ld.obj is None:
            raise ValueError(f"Load #{i + 1} has no object assigned -- "
                             f"pick a mesh or remove the entry")


def check_reach(settings, resolution=None):
    """Fail fast (no voxelizing) if a support or load lies entirely outside the
    part's bounding box. The grid only spans that box, so such an object can
    never reach a grid node at any resolution; raising the resolution cannot
    fix it."""
    _dims, _origin, vsize, cmin, cmax = grid_layout(settings, resolution)
    gmin, gmax = cmin - vsize, cmax + vsize

    unreachable = []
    for kind, items in (("Support", settings.bearings), ("Load", settings.loads)):
        for item in items:
            if item.obj is None:
                continue
            omin, omax = _world_bbox(item.obj)
            if not (np.all(omax >= gmin) and np.all(omin <= gmax)):
                unreachable.append(f"{kind} '{item.obj.name}'")

    if unreachable:
        raise ValueError(
            "These objects sit entirely outside the Part's bounding box "
            "(which is the FEA grid's domain), so they can never reach a "
            "grid node at any resolution: " + ", ".join(unreachable) + ". "
            "Move or enlarge them so they overlap the Part -- enlarging "
            "them away from the Part won't help.")


def _object_triangles(obj, depsgraph):
    """World-space triangulated geometry of ``obj`` as numpy arrays.

    Returns ``(verts (V,3) float64, faces (T,3) int64)``. Runs on the main
    thread (needs bpy) but is cheap - only mesh extraction, no per-point work.
    """
    eval_obj = obj.evaluated_get(depsgraph)
    mesh = eval_obj.to_mesh()
    try:
        nv = len(mesh.vertices)
        co = np.empty(nv * 3, dtype=np.float64)
        mesh.vertices.foreach_get('co', co)
        co = co.reshape(nv, 3)
        # Apply the world matrix to all vertices at once.
        mw = np.array(obj.matrix_world, dtype=np.float64)   # 4x4
        co_h = np.empty((nv, 4), dtype=np.float64)
        co_h[:, :3] = co
        co_h[:, 3] = 1.0
        verts = (co_h @ mw.T)[:, :3]

        mesh.calc_loop_triangles()
        nt = len(mesh.loop_triangles)
        tri = np.empty(nt * 3, dtype=np.int64)
        mesh.loop_triangles.foreach_get('vertices', tri)
        faces = tri.reshape(nt, 3)
    finally:
        eval_obj.to_mesh_clear()
    return verts, faces
