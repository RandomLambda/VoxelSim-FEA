# SPDX-License-Identifier: GPL-3.0-or-later
"""3D-viewport glyphs for boundary conditions: an arrow at every load object
along its force vector, and a "fixed support" hatch at every support object
for each axis it locks (X/Y/Z each get their own patch, so a roller support
reads correctly).

A POST_VIEW draw overlay; it never touches the helper objects. Toggled by
``FEA_Settings.show_bc_symbols`` (on by default). Glyph size is scaled from
the helper object's own world-space bounding-box radius (half its diagonal)."""

import traceback

import bpy
import gpu
from gpu_extras.batch import batch_for_shader
from mathutils import Vector

_handle = None

# Kept visually distinct from both the stress/legend jet gradient (blue<->red)
# and from each other: blue reads as "push/pull" (a force), orange reads as
# "held in place" (a support) -- a common convention in FEA pre-processors.
_LOAD_COLOR = (0.15, 0.55, 1.0, 1.0)
_SUPPORT_COLOR = (1.0, 0.55, 0.05, 1.0)

_ARROW_HEAD_FRACTION = 0.3   # head length as a fraction of the whole arrow
_ARROW_HEAD_SPREAD = 0.45    # head width as a fraction of the head length
_ARROW_LENGTH_FACTOR = 2.4   # arrow length as a multiple of the object's bbox radius
_MIN_RADIUS = 0.03           # world-space floor so a near-zero-size helper still draws something

_HATCH_TICKS = 5
_HATCH_SIZE_FACTOR = 0.9     # hatch patch size as a fraction of the object's bbox radius


def _bbox_center_and_radius(obj):
    """World-space bounding-box center and half-diagonal ("radius") of a
    mesh object -- the anchor point and size basis for every glyph drawn
    for that object."""
    mw = obj.matrix_world
    try:
        corners = [mw @ Vector(c) for c in obj.bound_box]
    except Exception:
        return mw.translation.copy(), _MIN_RADIUS
    if not corners:
        return mw.translation.copy(), _MIN_RADIUS
    xs = [c.x for c in corners]
    ys = [c.y for c in corners]
    zs = [c.z for c in corners]
    center = Vector(((min(xs) + max(xs)) * 0.5,
                     (min(ys) + max(ys)) * 0.5,
                     (min(zs) + max(zs)) * 0.5))
    diag = Vector((max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs)))
    return center, max(diag.length * 0.5, _MIN_RADIUS)


def _perp_basis(axis):
    """Two unit vectors spanning the plane perpendicular to ``axis`` (which
    must already be non-zero). Picks whichever world axis is least parallel
    to ``axis`` as a cross-product seed, so this never degenerates for any
    input direction."""
    seed = Vector((0.0, 0.0, 1.0)) if abs(axis.z) < 0.9 else Vector((1.0, 0.0, 0.0))
    u = axis.cross(seed)
    if u.length < 1e-9:
        seed = Vector((0.0, 1.0, 0.0))
        u = axis.cross(seed)
    u.normalize()
    v = axis.cross(u)
    v.normalize()
    return u, v


def _arrow_coords(origin, direction, length):
    """LINES vertex list for one arrow: a shaft plus a 4-stroke head, from
    ``origin`` toward ``origin + direction.normalized() * length``."""
    d = direction.normalized()
    tip = origin + d * length
    u, v = _perp_basis(d)
    head_len = length * _ARROW_HEAD_FRACTION
    head_r = head_len * _ARROW_HEAD_SPREAD
    back = tip - d * head_len
    coords = [origin, tip]
    for w in (u, -u, v, -v):
        coords.append(tip)
        coords.append(back + w * head_r)
    return coords


def _hatch_coords(center, axis, radius):
    """LINES vertex list for one 'fixed support' hatch patch in the plane
    perpendicular to ``axis``: a solid ground line plus a row of angled
    ticks -- the standard structural/FEA symbol for a locked DOF. A bearing
    with fix_x/fix_y/fix_z each contributes its own differently-oriented
    patch through the same anchor point, so which axes are actually locked
    is visible at a glance rather than one ambiguous blob."""
    u, v = _perp_basis(axis)
    size = radius * _HATCH_SIZE_FACTOR
    half = size * 0.5
    coords = [center - u * half, center + u * half]  # the ground line itself
    n = _HATCH_TICKS
    for i in range(n):
        t = (i + 0.5) / n - 0.5  # evenly spaced across [-0.5, 0.5]
        base = center + u * (t * size)
        coords.append(base)
        coords.append(base - v * (half * 0.6) - u * (half * 0.18))
    return coords


def _gather():
    context = bpy.context
    s = getattr(context.scene, "blendfea", None)
    if s is None or not s.show_bc_symbols:
        return None, None

    load_coords = []
    for ld in s.loads:
        obj = ld.obj
        if obj is None or obj.type != 'MESH':
            continue
        if obj.hide_get() or obj.hide_viewport:
            continue
        direction = Vector(ld.force)
        if direction.length < 1e-9:
            continue
        center, radius = _bbox_center_and_radius(obj)
        length = radius * _ARROW_LENGTH_FACTOR
        load_coords.extend(_arrow_coords(center, direction, length))

    support_coords = []
    for b in s.bearings:
        obj = b.obj
        if obj is None or obj.type != 'MESH':
            continue
        if obj.hide_get() or obj.hide_viewport:
            continue
        center, radius = _bbox_center_and_radius(obj)
        for fixed, axis in ((b.fix_x, Vector((1.0, 0.0, 0.0))),
                            (b.fix_y, Vector((0.0, 1.0, 0.0))),
                            (b.fix_z, Vector((0.0, 0.0, 1.0)))):
            if not fixed:
                continue
            support_coords.extend(_hatch_coords(center, axis, radius))

    return load_coords, support_coords


def _draw():
    try:
        load_coords, support_coords = _gather()
    except Exception:
        # A draw hiccup must never crash the viewport's own draw loop.
        traceback.print_exc()
        return
    if not load_coords and not support_coords:
        return

    shader = gpu.shader.from_builtin('UNIFORM_COLOR')
    gpu.state.depth_test_set('LESS_EQUAL')
    gpu.state.line_width_set(2.5)
    try:
        for coords, color in ((support_coords, _SUPPORT_COLOR),
                              (load_coords, _LOAD_COLOR)):
            if not coords:
                continue
            batch = batch_for_shader(shader, 'LINES', {"pos": coords})
            shader.bind()
            shader.uniform_float("color", color)
            batch.draw(shader)
    finally:
        gpu.state.line_width_set(1.0)
        gpu.state.depth_test_set('NONE')


def register():
    global _handle
    if _handle is not None:
        return
    _handle = bpy.types.SpaceView3D.draw_handler_add(_draw, (), 'WINDOW', 'POST_VIEW')


def unregister():
    global _handle
    if _handle is not None:
        try:
            bpy.types.SpaceView3D.draw_handler_remove(_handle, 'WINDOW')
        except Exception:
            pass
        _handle = None
