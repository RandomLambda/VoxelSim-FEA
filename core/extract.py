# SPDX-License-Identifier: GPL-3.0-or-later
"""
Result visualization: scalar field -> colors on dedicated result meshes.

Each result (stress, displacement, safety factor) is baked onto its own copy
of the part's mesh (``duplicate_result_object``) with all inherited material
slots cleared, so the Attribute->Emission material in slot 0 is the only one
that can show. The user's own part is never modified.

``apply_stress_colors`` samples the voxel-grid field on that mesh: smooth
per-vertex trilinear blending for the node-centered displacement field, flat
per-face nearest-cell colors for the element-centered stress and safety
fields (which jump from voxel to voxel and would show interpolation
artifacts otherwise). "Contour" shading bakes the normalized value instead
and bands it in the shader.

The cross-section draws every solid element as its own colored cube, clipped
by a movable Empty via Geometry Nodes.
"""

import numpy as np

try:
    import bpy
    import bmesh
    _HAS_BPY = True
except Exception:
    _HAS_BPY = False


# ---------------------------------------------------------------------------
# Colormap + trilinear sampling
# ---------------------------------------------------------------------------

def _band_t(t, bands):
    """Quantize ``t`` in [0, 1] into ``bands`` levels, each mapped to its band
    midpoint ("Contour" shading). ``bands`` <= 1 or None returns ``t`` unchanged."""
    if not bands or bands <= 1:
        return t
    idx = np.minimum((t * bands).astype(np.int64), int(bands) - 1)
    return (idx + 0.5) / float(bands)


def _jet_rgb(t, bands=None):
    """Classic FEA blue -> cyan -> green -> yellow -> red colormap.

    t : array-like in [0, 1] (values outside are clamped). Returns (N, 3) RGB
    floats in [0, 1]. ``bands``: int for discrete "Contour" bands (see _band_t).
    For the safety-factor field the caller passes the negated field, so t=1 still
    means "worst"."""
    t = np.clip(np.asarray(t, dtype=float), 0.0, 1.0)
    t = _band_t(t, bands)
    r = np.clip(np.minimum(4 * t - 1.5, -4 * t + 4.5), 0.0, 1.0)
    g = np.clip(np.minimum(4 * t - 0.5, -4 * t + 3.5), 0.0, 1.0)
    b = np.clip(np.minimum(4 * t + 0.5, -4 * t + 2.5), 0.0, 1.0)
    return np.stack([r, g, b], axis=-1)


def extrapolate_field_into_margin(field3d, active3d, iterations=3):
    """Extend ``field3d`` a few voxels past the active region by iterative
    6-neighbour averaging of the nearest known values.

    Trilinear sampling near the surface would otherwise blend toward the
    artificial 0.0 outside the active region and show blue rings on sloped
    faces. 2-3 layers suffice, since the surface is never more than about one
    voxel outside the last active center. Node-based fields (displacement) are
    correct at the boundary and do not need this."""
    field3d = np.asarray(field3d, dtype=np.float64).copy()
    known = np.asarray(active3d, dtype=bool).copy()
    if not known.any() or known.all():
        return field3d

    def _accumulate(total, count, dst, src):
        total[dst] += np.where(known[src], field3d[src], 0.0)
        count[dst] += known[src]

    for _ in range(max(1, int(iterations))):
        if known.all():
            break
        total = np.zeros_like(field3d)
        count = np.zeros(field3d.shape, dtype=np.int32)
        sl = slice(None)
        _accumulate(total, count, (slice(1, None), sl, sl), (slice(None, -1), sl, sl))
        _accumulate(total, count, (slice(None, -1), sl, sl), (slice(1, None), sl, sl))
        _accumulate(total, count, (sl, slice(1, None), sl), (sl, slice(None, -1), sl))
        _accumulate(total, count, (sl, slice(None, -1), sl), (sl, slice(1, None), sl))
        _accumulate(total, count, (sl, sl, slice(1, None)), (sl, sl, slice(None, -1)))
        _accumulate(total, count, (sl, sl, slice(None, -1)), (sl, sl, slice(1, None)))

        newly = (~known) & (count > 0)
        if not newly.any():
            break
        field3d[newly] = total[newly] / count[newly]
        known = known | newly
    return field3d


def _sample_field_trilinear(field3d, origin, vsize, points):
    """Trilinear sample of a voxel-centered scalar field at world points.

    Points outside the grid are clamped to the boundary cell. For an
    element-centered field that is 0.0 outside the active region, run it
    through ``extrapolate_field_into_margin`` first (see
    ``field_vertex_colors``); this function itself has no masking.
    """
    import itertools
    nx, ny, nz = field3d.shape
    origin = np.asarray(origin, dtype=float)
    points = np.asarray(points, dtype=float)
    if len(points) == 0:
        return np.zeros(0)
    fi = (points - origin) / vsize - 0.5
    f0 = np.floor(fi).astype(int)
    fr = fi - f0
    out = np.zeros(len(points))
    for corner in itertools.product((0, 1), repeat=3):
        w = np.ones(len(points))
        for d in range(3):
            w *= fr[:, d] if corner[d] else (1.0 - fr[:, d])
        ix = np.clip(f0[:, 0] + corner[0], 0, nx - 1)
        iy = np.clip(f0[:, 1] + corner[1], 0, ny - 1)
        iz = np.clip(f0[:, 2] + corner[2], 0, nz - 1)
        out += w * field3d[ix, iy, iz]
    return out


def _sample_field_nearest(field3d, origin, vsize, points):
    """Nearest-cell sample of a voxel-centered scalar field at world points: the
    exact value the element holds, without blending. Used for flat per-face
    coloring (``field_face_colors``); matches the lookup of
    ``voxel_cloud_to_object``."""
    nx, ny, nz = field3d.shape
    origin = np.asarray(origin, dtype=float)
    points = np.asarray(points, dtype=float)
    if len(points) == 0:
        return np.zeros(0)
    idx = np.floor((points - origin) / vsize).astype(int)
    ix = np.clip(idx[:, 0], 0, nx - 1)
    iy = np.clip(idx[:, 1], 0, ny - 1)
    iz = np.clip(idx[:, 2], 0, nz - 1)
    return field3d[ix, iy, iz]


def _local_to_world(local_verts, matrix_world):
    """Transform (N, 3) object-local vertex coordinates to world space.

    ``field3d``/``origin`` are in world space while mesh vertex coordinates are
    object-local, so sampling with local coordinates is only correct for an
    object with an identity transform."""
    local_verts = np.asarray(local_verts, dtype=np.float64)
    if len(local_verts) == 0:
        return local_verts
    mw = np.array(matrix_world, dtype=np.float64)  # 4x4
    homog = np.empty((len(local_verts), 4))
    homog[:, :3] = local_verts
    homog[:, 3] = 1.0
    return (homog @ mw.T)[:, :3]


def field_vertex_colors(field3d, origin, vsize, verts, vmax, vmin=0.0,
                        active3d=None):
    """Map a per-voxel scalar field onto per-vertex RGBA colors by trilinear
    sampling. Returns (N, 4) floats in [0, 1].

    Used for continuous fields (displacement); element-centered fields (stress,
    safety) use ``field_face_colors`` instead. "Contour" shading bakes the raw
    value (``_apply_contour_colors``) rather than colors.

    active3d : active-element mask for element-centered fields; the field is
    extrapolated past the material boundary first (see
    ``extrapolate_field_into_margin``). None for fields that are already correct
    at the boundary."""
    verts = np.asarray(verts, dtype=float)
    if len(verts) == 0:
        return np.zeros((0, 4))
    if active3d is not None:
        field3d = extrapolate_field_into_margin(field3d, active3d)
    vals = _sample_field_trilinear(field3d, origin, vsize, verts)
    span = max(float(vmax) - float(vmin), 1e-12)
    t = (vals - float(vmin)) / span
    rgb = _jet_rgb(t)
    return np.concatenate([rgb, np.ones((len(rgb), 1))], axis=-1)


def field_face_colors(field3d, origin, vsize, face_points, vmax, vmin=0.0,
                      active3d=None):
    """Map a per-voxel scalar field onto per-FACE (flat) RGBA colors: one color per
    face from its nearest cell, like the coloring of the voxel cloud. Returns
    (N, 4) floats in [0, 1].

    Per-vertex colors are interpolated across each triangle, which streaks
    diagonally for element-centered fields (stress, safety) that jump from voxel
    to voxel. One flat color per face avoids that; ``_bisect_to_voxel_grid``
    keeps every face inside one voxel so it shows local detail.

    face_points : (N, 3) sample point (center) per face, see
    ``apply_stress_colors``. For "Contour" shading see ``_apply_contour_colors``."""
    face_points = np.asarray(face_points, dtype=float)
    if len(face_points) == 0:
        return np.zeros((0, 4))
    if active3d is not None:
        field3d = extrapolate_field_into_margin(field3d, active3d)
    vals = _sample_field_nearest(field3d, origin, vsize, face_points)
    span = max(float(vmax) - float(vmin), 1e-12)
    t = (vals - float(vmin)) / span
    rgb = _jet_rgb(t)
    return np.concatenate([rgb, np.ones((len(rgb), 1))], axis=-1)


# ---------------------------------------------------------------------------
# Baking colors onto an existing Blender mesh (the part itself)
# ---------------------------------------------------------------------------

_RESULT_ATTR = "VoxelSimFEAResult"
_RESULT_MAT = "VoxelSimFEA_ResultPreview"


def _ensure_result_material():
    """Attribute -> Emission material: reads the color attribute straight
    through, so the heatmap looks the same regardless of scene lighting or
    viewport shading mode (it's data, not a lit surface)."""
    mat = bpy.data.materials.get(_RESULT_MAT)
    if mat is not None:
        return mat
    mat = bpy.data.materials.new(_RESULT_MAT)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    emit = nt.nodes.new('ShaderNodeEmission')
    attr = nt.nodes.new('ShaderNodeAttribute')
    attr.attribute_type = 'GEOMETRY'
    attr.attribute_name = _RESULT_ATTR
    out.location = (300, 0)
    emit.location = (100, 0)
    attr.location = (-150, 0)
    nt.links.new(attr.outputs['Color'], emit.inputs['Color'])
    nt.links.new(emit.outputs['Emission'], out.inputs['Surface'])
    return mat


_CONTOUR_ATTR = "VoxelSimFEAResultT"
_CONTOUR_MAT = "VoxelSimFEA_ResultPreview_Contour"


def _ensure_contour_material(bands):
    """Build or update the procedural "Contour" material.

    Reads the normalized value (0..1) from the ``_CONTOUR_ATTR`` point attribute,
    which the GPU interpolates across each face, quantizes it into ``bands``
    steps in the shader and maps it through the same jet colormap as
    ``_jet_rgb``, emitted flat (Attribute -> Emission).

    Banding after interpolation (rather than interpolating pre-banded vertex
    colors) makes band edges follow the field's iso-lines instead of the mesh
    layout; their smoothness is limited by mesh resolution (see
    ``refine_triangles``). One material is shared by all
    Contour-shaded result objects and rebuilt on every call."""
    mat = bpy.data.materials.get(_CONTOUR_MAT)
    if mat is None:
        mat = bpy.data.materials.new(_CONTOUR_MAT)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    n_attr = nt.nodes.new('ShaderNodeAttribute')
    n_attr.attribute_type = 'GEOMETRY'
    n_attr.attribute_name = _CONTOUR_ATTR
    n_attr.location = (-1000, 0)

    n_bands = nt.nodes.new('ShaderNodeValue')
    n_bands.outputs[0].default_value = float(max(1, int(bands)))
    n_bands.location = (-1000, -250)

    n_bands_m1 = nt.nodes.new('ShaderNodeMath')
    n_bands_m1.operation = 'SUBTRACT'
    n_bands_m1.inputs[1].default_value = 1.0
    n_bands_m1.location = (-1000, -400)
    nt.links.new(n_bands.outputs[0], n_bands_m1.inputs[0])

    # Clamp the raw attribute to [0, 1] before banding: a real stress/safety
    # value can sit above vmax (the color scale clips the top ~1% of
    # singular spikes) or slightly below 0 from float noise, and an
    # un-clamped value would produce an out-of-range band index below.
    n_tclamp = nt.nodes.new('ShaderNodeClamp')
    n_tclamp.inputs['Min'].default_value = 0.0
    n_tclamp.inputs['Max'].default_value = 1.0
    n_tclamp.location = (-800, 100)
    nt.links.new(n_attr.outputs['Fac'], n_tclamp.inputs['Value'])

    # Banding: idx = floor(t * bands); t_banded = (idx + 0.5) / bands, same
    # formula as extract._band_t but as shader nodes so it runs per-pixel on
    # the interpolated value. idx is capped at bands-1 so t == 1.0 lands in
    # the last band instead of producing an out-of-range t_banded.
    n_mulb = nt.nodes.new('ShaderNodeMath')
    n_mulb.operation = 'MULTIPLY'
    n_mulb.location = (-600, -100)
    nt.links.new(n_tclamp.outputs['Result'], n_mulb.inputs[0])
    nt.links.new(n_bands.outputs[0], n_mulb.inputs[1])

    n_floor = nt.nodes.new('ShaderNodeMath')
    n_floor.operation = 'FLOOR'
    n_floor.location = (-450, -100)
    nt.links.new(n_mulb.outputs[0], n_floor.inputs[0])

    n_idxclamp = nt.nodes.new('ShaderNodeMath')
    n_idxclamp.operation = 'MINIMUM'
    n_idxclamp.location = (-300, -100)
    nt.links.new(n_floor.outputs[0], n_idxclamp.inputs[0])
    nt.links.new(n_bands_m1.outputs[0], n_idxclamp.inputs[1])

    n_addhalf = nt.nodes.new('ShaderNodeMath')
    n_addhalf.operation = 'ADD'
    n_addhalf.inputs[1].default_value = 0.5
    n_addhalf.location = (-150, -100)
    nt.links.new(n_idxclamp.outputs[0], n_addhalf.inputs[0])

    n_divb = nt.nodes.new('ShaderNodeMath')
    n_divb.operation = 'DIVIDE'
    n_divb.location = (0, -100)
    nt.links.new(n_addhalf.outputs[0], n_divb.inputs[0])
    nt.links.new(n_bands.outputs[0], n_divb.inputs[1])

    t_banded = n_divb.outputs[0]

    # 4t and -4t, shared by all three jet channels below.
    n_4t = nt.nodes.new('ShaderNodeMath')
    n_4t.operation = 'MULTIPLY'
    n_4t.inputs[1].default_value = 4.0
    n_4t.location = (200, 250)
    nt.links.new(t_banded, n_4t.inputs[0])

    n_neg4t = nt.nodes.new('ShaderNodeMath')
    n_neg4t.operation = 'MULTIPLY'
    n_neg4t.inputs[1].default_value = -4.0
    n_neg4t.location = (200, -450)
    nt.links.new(t_banded, n_neg4t.inputs[0])

    def _clamped_min(a_offset, b_offset, y):
        """r = clamp(min(4t + a_offset, -4t + b_offset), 0, 1) -- one jet
        channel, matching _jet_rgb's r/g/b formulas exactly. Closes over
        n_4t/n_neg4t (4t and -4t, shared by all three channels)."""
        n_a = nt.nodes.new('ShaderNodeMath')
        n_a.operation = 'ADD'
        n_a.inputs[1].default_value = a_offset
        n_a.location = (200, y + 60)
        nt.links.new(n_4t.outputs[0], n_a.inputs[0])

        n_b = nt.nodes.new('ShaderNodeMath')
        n_b.operation = 'ADD'
        n_b.inputs[1].default_value = b_offset
        n_b.location = (200, y - 60)
        nt.links.new(n_neg4t.outputs[0], n_b.inputs[0])

        n_min = nt.nodes.new('ShaderNodeMath')
        n_min.operation = 'MINIMUM'
        n_min.location = (400, y)
        nt.links.new(n_a.outputs[0], n_min.inputs[0])
        nt.links.new(n_b.outputs[0], n_min.inputs[1])

        n_clamp = nt.nodes.new('ShaderNodeClamp')
        n_clamp.inputs['Min'].default_value = 0.0
        n_clamp.inputs['Max'].default_value = 1.0
        n_clamp.location = (600, y)
        nt.links.new(n_min.outputs[0], n_clamp.inputs['Value'])
        return n_clamp.outputs['Result']

    r = _clamped_min(-1.5, 4.5, 250)
    g = _clamped_min(-0.5, 3.5, 0)
    b = _clamped_min(0.5, 2.5, -250)

    n_combine = nt.nodes.new('ShaderNodeCombineColor')
    n_combine.mode = 'RGB'
    n_combine.location = (800, 0)
    nt.links.new(r, n_combine.inputs[0])
    nt.links.new(g, n_combine.inputs[1])
    nt.links.new(b, n_combine.inputs[2])

    n_emit = nt.nodes.new('ShaderNodeEmission')
    n_emit.location = (1000, 0)
    nt.links.new(n_combine.outputs['Color'], n_emit.inputs['Color'])

    n_out = nt.nodes.new('ShaderNodeOutputMaterial')
    n_out.location = (1200, 0)
    nt.links.new(n_emit.outputs['Emission'], n_out.inputs['Surface'])

    return mat


def _bake_scalar_attribute(obj, name, values):
    """Write a (N,) float array (N = vertex count) onto obj as a POINT-
    domain FLOAT attribute (a plain scalar attribute, not a color one).

    Used for Contour shading: the raw continuous t value has to reach the
    GPU as-is so _ensure_contour_material's shader can quantize it into
    bands after Gouraud interpolation (see that function's docstring).

    An existing attribute of the same name but the wrong type/domain is
    dropped and recreated, same rationale as _bake_colors.
    """
    me = obj.data
    if len(me.vertices) == 0:
        return
    attr = me.attributes.get(name)
    if attr is not None and (attr.domain != 'POINT' or attr.data_type != 'FLOAT'):
        me.attributes.remove(attr)
        attr = None
    if attr is None:
        attr = me.attributes.new(name=name, type='FLOAT', domain='POINT')
    attr.data.foreach_set('value', np.asarray(values, dtype=float).ravel())
    me.update()


def _bake_colors(obj, rgba, domain='POINT'):
    """Write an RGBA array onto ``obj`` as a FLOAT_COLOR attribute and assign the
    Attribute->Emission preview material to slot 0.

    domain='POINT': one color per vertex (interpolated), for smooth fields and
    the voxel cloud. domain='CORNER': one color per face corner, equal within a
    face, for flat per-face coloring (``_bake_face_colors``). An existing
    attribute in the wrong domain is dropped and recreated. Material slots below
    slot 0 are left untouched."""
    me = obj.data
    if len(me.vertices) == 0:
        return
    attr = me.color_attributes.get(_RESULT_ATTR)
    if attr is not None and attr.domain != domain:
        me.color_attributes.remove(attr)
        attr = None
    if attr is None:
        attr = me.color_attributes.new(
            name=_RESULT_ATTR, type='FLOAT_COLOR', domain=domain)
    attr.data.foreach_set('color', np.asarray(rgba, dtype=float).ravel())
    try:
        me.color_attributes.active_color_name = _RESULT_ATTR
    except Exception:
        pass
    me.update()

    mat = _ensure_result_material()
    if len(me.materials) == 0:
        me.materials.append(mat)
    else:
        me.materials[0] = mat


def _bake_vertex_colors(obj, rgba):
    """POINT-domain convenience wrapper -- see _bake_colors."""
    _bake_colors(obj, rgba, domain='POINT')


def _bake_face_colors(obj, face_rgba):
    """Expand one RGBA per FACE to one per face-CORNER (every corner of a
    face repeats that face's own color, so nothing gets Gouraud-interpolated
    within or across faces) and bake as a CORNER-domain attribute -- see
    field_face_colors / _bake_colors for why this, not POINT-domain, is used
    for element-centered fields (stress, safety).
    """
    me = obj.data
    if len(me.polygons) == 0:
        return
    face_rgba = np.asarray(face_rgba, dtype=float)
    loop_totals = np.empty(len(me.polygons), dtype=np.int64)
    me.polygons.foreach_get('loop_total', loop_totals)
    loop_face_index = np.repeat(np.arange(len(me.polygons)), loop_totals)
    loop_rgba = face_rgba[loop_face_index]
    _bake_colors(obj, loop_rgba, domain='CORNER')


_SUBDIV_MAX_VERTS = 1_000_000   # hard cap on faces from voxel-grid slicing
_REFINE_MAX_VERTS = 250_000     # budget for the refined result mesh
_AREA_PER_VERTEX = 0.3          # measured: refined surface area per vertex, in edge_len**2
_SURFACE_SUBDIV_FACTOR = 0.5    # target edge length as a fraction of the voxel size
_CONTOUR_SUBDIV_FACTOR = 0.25   # finer, so Contour band edges follow the field; a test
                                # render looks the same as at 0.15 (0.03 % of pixels differ)


def _triangulate_ngons(mesh):
    """Triangulate every polygon with more than 4 sides in place (BEAUTY method).
    Triangles and quads are untouched.

    Runs before subdivision: ``subdivide_edges(use_grid_fill=True)`` fills a quad
    with a regular grid but can fall back to a fan fill on an n-gon, whose long
    thin triangles produce color streaks. Non-fatal: on any bmesh error the mesh
    is left as it was."""
    if not _HAS_BPY:
        return
    try:
        bm = bmesh.new()
        bm.from_mesh(mesh)
        ngons = [f for f in bm.faces if len(f.verts) > 4]
        if ngons:
            bmesh.ops.triangulate(bm, faces=ngons, quad_method='BEAUTY',
                                  ngon_method='BEAUTY')
            bm.to_mesh(mesh)
            mesh.update()
        bm.free()
    except Exception as exc:  # noqa: BLE001
        print(f"[VoxelSim FEA] ngon triangulation skipped: {exc}")


def _split_triangles(tris, mid, verts, metric):
    """One refinement step of ``refine_triangles``. ``mid`` is (3, T): the new
    vertex on edge k (V[k] -> V[k+1]) of every triangle, or -1 if that edge is
    not split. Every triangle is replaced by 1 (no split edge), 2 (one), 3
    (two) or 4 (three split edges) triangles that keep its orientation."""
    split = mid >= 0
    n_split = split.sum(axis=0)
    out = [tris[n_split == 0]]

    i = np.flatnonzero(n_split == 3)
    if i.size:
        a, b, c = tris[i, 0], tris[i, 1], tris[i, 2]
        mab, mbc, mca = mid[0, i], mid[1, i], mid[2, i]
        out += [np.stack([a, mab, mca], 1), np.stack([mab, b, mbc], 1),
                np.stack([mca, mbc, c], 1), np.stack([mab, mbc, mca], 1)]

    i = np.flatnonzero(n_split == 1)
    if i.size:
        k = np.argmax(split[:, i], axis=0)             # the split edge
        a, b, c = tris[i, k], tris[i, (k + 1) % 3], tris[i, (k + 2) % 3]
        m = mid[k, i]
        out += [np.stack([a, m, c], 1), np.stack([m, b, c], 1)]

    i = np.flatnonzero(n_split == 2)
    if i.size:
        k = np.argmin(split[:, i], axis=0)             # the edge left whole
        c, a, b = tris[i, k], tris[i, (k + 1) % 3], tris[i, (k + 2) % 3]
        mab, mbc = mid[(k + 1) % 3, i], mid[(k + 2) % 3, i]
        out.append(np.stack([mab, b, mbc], 1))
        # quad a, mab, mbc, c: cut along the shorter diagonal
        d1 = (verts[a] - verts[mbc]) @ metric.T
        d2 = (verts[mab] - verts[c]) @ metric.T
        first = np.einsum('ij,ij->i', d1, d1) <= np.einsum('ij,ij->i', d2, d2)
        out += [np.where(first[:, None], np.stack([a, mab, mbc], 1),
                         np.stack([a, mab, c], 1)),
                np.where(first[:, None], np.stack([a, mbc, c], 1),
                         np.stack([mab, mbc, c], 1))]
    return np.concatenate(out)


def refine_triangles(verts, tris, edge_len, metric=None,
                     max_verts=_REFINE_MAX_VERTS):
    """Cut a triangle mesh into smaller triangles until no edge is longer than
    ``edge_len`` (measured after ``metric``, the 3x3 part of the object's
    world matrix; None = as given). Shape-preserving: new vertices lie on the
    old edges, and the result is conforming (every cut edge is cut in all
    triangles that share it), so a scalar sampled at the vertices is
    continuous across the whole surface.

    Longest-edge bisection (Rivara): in every step each triangle that still
    has a too long edge gets its longest edge halved, and a neighbour that
    shares a halved edge has its own longest edge halved too. Long thin
    triangles are therefore shortened along their long side first and the
    triangles end up about ``edge_len`` large in all directions, with few
    thin slivers. If the result would exceed ``max_verts`` vertices,
    ``edge_len`` is raised to stay inside that budget.

    Returns ``(verts (V, 3), tris (T, 3), info)``; ``info['edge_len']`` is the
    length actually used and ``info['capped']`` tells if it had to be raised."""
    v = np.array(verts, dtype=np.float64).reshape(-1, 3)
    t = np.array(tris, dtype=np.int64).reshape(-1, 3)
    metric = (np.eye(3) if metric is None
              else np.asarray(metric, dtype=np.float64)[:3, :3])
    h = float(edge_len)
    info = {"edge_len": h, "capped": False}
    if len(t) == 0 or h <= 0.0:
        return v, t, info

    vw = v @ metric.T
    area = 0.5 * np.linalg.norm(np.cross(vw[t[:, 1]] - vw[t[:, 0]],
                                         vw[t[:, 2]] - vw[t[:, 0]]),
                                axis=1).sum()
    # The refined surface holds about A / (_AREA_PER_VERTEX h^2) vertices;
    # raise h until that fits the budget.
    h_budget = np.sqrt(area / (_AREA_PER_VERTEX * max(max_verts - len(v), 1)))
    if h < h_budget:
        h, info["edge_len"], info["capped"] = h_budget, h_budget, True

    # Triangles without a too long edge are final (their edges are never cut
    # again), so only the others are looked at in every step.
    final, work = [], t
    for _ in range(80):
        nv, nt = len(v), len(work)
        if nt == 0:
            break
        e = np.stack([work[:, [0, 1]], work[:, [1, 2]], work[:, [2, 0]]])
        key = (e.min(axis=2) * nv + e.max(axis=2)).ravel()
        ukey, inv = np.unique(key, return_inverse=True)
        inv3 = inv.ravel().reshape(3, nt)
        a, b = ukey // nv, ukey % nv
        d = (v[a] - v[b]) @ metric.T
        len2 = np.einsum('ij,ij->i', d, d)
        len2_tri = len2[inv3]                                          # (3, T)
        cols = np.arange(nt)
        longest = np.argmax(len2_tri, axis=0)
        too_long = len2_tri[longest, cols] > h * h
        final.append(work[~too_long])
        if not too_long.any():
            work = work[:0]
            break
        work, inv3 = work[too_long], inv3[:, too_long]
        # Halve the longest edge of every triangle that has a too long edge;
        # a neighbour that shares such an edge splits it as well (an edge
        # above h belongs only to triangles that are being split).
        cut = np.zeros(len(ukey), dtype=bool)
        cut[inv3[longest[too_long], np.arange(len(work))]] = True
        new_id = np.full(len(ukey), -1, dtype=np.int64)
        new_id[cut] = nv + np.arange(int(cut.sum()))
        v = np.concatenate([v, 0.5 * (v[a[cut]] + v[b[cut]])])
        work = _split_triangles(work, new_id[inv3], v, metric)
    final.append(work)
    return v, np.concatenate(final), info


def _mesh_triangles(mesh):
    """``(verts (V, 3) float64, tris (T, 3) int64)`` of a Blender mesh, its
    polygons triangulated the way Blender displays them."""
    co = np.empty(len(mesh.vertices) * 3)
    mesh.vertices.foreach_get('co', co)
    mesh.calc_loop_triangles()
    tri = np.empty(len(mesh.loop_triangles) * 3, dtype=np.int32)
    mesh.loop_triangles.foreach_get('vertices', tri)
    return co.reshape(-1, 3), tri.reshape(-1, 3).astype(np.int64)


def refined_geometry(part_obj, target_edge_len):
    """Triangle geometry of ``part_obj``'s mesh refined to ``target_edge_len``
    (world units), as ``(verts, tris)`` in the object's local space. Compute it
    once and hand it to every ``duplicate_result_object`` call of one solve:
    all result objects share the same geometry."""
    if not _HAS_BPY:
        raise RuntimeError("refined_geometry requires Blender")
    verts, tris = _mesh_triangles(part_obj.data)
    v, t, info = refine_triangles(
        verts, tris, target_edge_len,
        metric=np.array(part_obj.matrix_world, dtype=np.float64))
    if info["capped"]:
        print(f"[VoxelSim FEA] result preview: target edge length "
              f"{target_edge_len:.4g} would exceed {_REFINE_MAX_VERTS:,} "
              f"vertices; using {info['edge_len']:.4g} instead.")
    return v, t


def _mesh_from_arrays(name, verts, tris):
    """New mesh datablock from numpy arrays (``from_pydata`` takes several
    seconds per million triangles, the attribute arrays well under one)."""
    me = bpy.data.meshes.new(name)
    nv, nt = len(verts), len(tris)
    try:
        me.vertices.add(nv)
        me.vertices.foreach_set('co', np.asarray(verts, dtype=np.float32).ravel())
        me.loops.add(nt * 3)
        me.loops.foreach_set('vertex_index', np.asarray(tris, dtype=np.int32).ravel())
        me.polygons.add(nt)
        me.polygons.foreach_set('loop_start', np.arange(nt, dtype=np.int32) * 3)
        me.update(calc_edges=True)
    except Exception:  # noqa: BLE001 - an API difference: use the generic route
        me = bpy.data.meshes.new(name)
        me.from_pydata(np.asarray(verts), [], np.asarray(tris))
        me.update()
    return me


def duplicate_result_object(part_obj, name, collection=None, vsize=None,
                            subdiv_factor=None, geometry=None):
    """Create or refresh a standalone copy of ``part_obj``'s mesh to hold one result.

    A dedicated copy (never the user's part) without material slots guarantees
    that the overlay material in slot 0 is the only one that can show.

    vsize : the solve's voxel size; if given, the copy is refined to roughly
    ``vsize * subdiv_factor`` (see ``refine_triangles``). None skips
    refinement (Pixel-mode stress/safety objects get their resolution from
    voxel-grid bisecting in ``apply_stress_colors``).
    subdiv_factor : overrides ``_SURFACE_SUBDIV_FACTOR``; pass
    ``_CONTOUR_SUBDIV_FACTOR`` for Contour-shaded objects.
    geometry : ``refined_geometry`` result to reuse instead of refining again
    (only with ``vsize``)."""
    if not _HAS_BPY:
        raise RuntimeError("duplicate_result_object requires Blender")
    if vsize:
        if geometry is None:
            factor = (subdiv_factor if subdiv_factor is not None
                      else _SURFACE_SUBDIV_FACTOR)
            geometry = refined_geometry(part_obj, float(vsize) * factor)
        mesh_copy = _mesh_from_arrays(part_obj.data.name + "_result", *geometry)
    else:
        mesh_copy = part_obj.data.copy()
        mesh_copy.materials.clear()
        if len(mesh_copy.polygons):
            idx = np.zeros(len(mesh_copy.polygons), dtype=np.int32)
            mesh_copy.polygons.foreach_set('material_index', idx)
        _triangulate_ngons(mesh_copy)

    obj = bpy.data.objects.get(name)
    if obj is None:
        obj = bpy.data.objects.new(name, mesh_copy)
        target = collection if collection is not None else bpy.context.scene.collection
        target.objects.link(obj)
    else:
        old = obj.data
        obj.data = mesh_copy
        if old.users == 0:
            bpy.data.meshes.remove(old)
    obj.matrix_world = part_obj.matrix_world.copy()
    obj.display_type = 'TEXTURED'   # never Wireframe/Bounds -- see module docstring
    return obj


def _apply_contour_colors(obj, field3d, origin, vsize, vmax, vmin,
                          active3d, bands):
    """Contour shading: sample the field smoothly (plain trilinear, same as
    field_vertex_colors) at every real vertex, bake the raw continuous t
    value (not a color) onto the mesh, and let _ensure_contour_material's
    shader do the banding/coloring per-pixel after Gouraud interpolation.

    Used for all three fields (stress, safety, displacement) whenever
    Contour shading is selected, regardless of whether the field is
    element- or node-centered -- Pixel mode keeps the exact-per-voxel-cell
    distinction between them; Contour mode smooths both the same way.
    """
    me = obj.data
    verts = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get('co', verts)
    verts_local = verts.reshape(-1, 3)
    verts_world = _local_to_world(verts_local, obj.matrix_world)
    verts_sample = _pick_sample_space(obj, verts_local, verts_world,
                                      field3d, origin, vsize)

    field = field3d
    if active3d is not None:
        field = extrapolate_field_into_margin(field, active3d)
    vals = _sample_field_trilinear(field, origin, vsize, verts_sample)
    span = max(float(vmax) - float(vmin), 1e-12)
    t = np.clip((vals - float(vmin)) / span, 0.0, 1.0)

    _bake_scalar_attribute(obj, _CONTOUR_ATTR, t)
    mat = _ensure_contour_material(bands)
    if len(me.materials) == 0:
        me.materials.append(mat)
    else:
        me.materials[0] = mat


def apply_stress_colors(obj, field3d, origin, vsize, vmax, vmin=0.0,
                        active3d=None, bands=None):
    """Bake a scalar field (von Mises stress, displacement magnitude or safety
    factor) onto ``obj``, normally a result object from
    ``duplicate_result_object``.

    bands : an int > 1 selects "Contour" shading (``_apply_contour_colors``).
    Otherwise "Pixel" shading, selected by ``active3d``:

    - given (stress, safety): the mesh is first cut along every voxel-grid plane
      (``_bisect_to_voxel_grid``) so each face lies within one voxel, then
      colored flat per face from its nearest cell (``field_face_colors``), with
      the field extrapolated slightly past the material boundary.
    - None (displacement): smooth per-vertex trilinear colors
      (``field_vertex_colors``)."""
    if not _HAS_BPY:
        return
    me = obj.data
    if len(me.vertices) == 0:
        return

    if bands is not None and bands > 1:
        _apply_contour_colors(obj, field3d, origin, vsize, vmax, vmin,
                              active3d, bands)
        return

    if active3d is not None:
        if len(me.polygons) == 0:
            return
        bisect_matrix = _pick_bisect_matrix(obj, field3d, origin, vsize)
        _bisect_to_voxel_grid(obj, origin, vsize, field3d.shape, bisect_matrix)
        me = obj.data  # bisected in place, but reread after bm.to_mesh/update
        if len(me.polygons) == 0:
            return
        centers_local = np.empty(len(me.polygons) * 3)
        me.polygons.foreach_get('center', centers_local)
        centers_local = centers_local.reshape(-1, 3)
        centers_world = _local_to_world(centers_local, obj.matrix_world)
        centers_sample = _pick_sample_space(obj, centers_local, centers_world,
                                            field3d, origin, vsize)
        rgba = field_face_colors(field3d, origin, vsize,
                                 centers_sample, vmax, vmin,
                                 active3d=active3d)
        _bake_face_colors(obj, rgba)
        return

    verts = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get('co', verts)
    verts_local = verts.reshape(-1, 3)
    verts_world = _local_to_world(verts_local, obj.matrix_world)
    verts_sample = _pick_sample_space(obj, verts_local, verts_world,
                                      field3d, origin, vsize)

    rgba = field_vertex_colors(field3d, origin, vsize,
                               verts_sample, vmax, vmin,
                               active3d=active3d)
    _bake_vertex_colors(obj, rgba)


def _bbox_overlap_fraction(verts, field_min, field_max):
    """Fraction (0..1) of ``verts``' own AABB that overlaps [field_min,
    field_max] on every axis simultaneously -- 1.0 means the points' bbox
    sits entirely inside the field's box, 0.0 means no overlap on at least
    one axis. Used to pick which vertex coordinates actually correspond to
    the field's own domain (see ``_pick_sample_space``)."""
    vmin, vmax = verts.min(axis=0), verts.max(axis=0)
    lo = np.maximum(vmin, field_min)
    hi = np.minimum(vmax, field_max)
    overlap = np.clip(hi - lo, 0.0, None)
    span = np.clip(vmax - vmin, 1e-9, None)
    return float(np.min(overlap / span))


def _pick_sample_space(obj, verts_local, verts_world, field3d, origin, vsize):
    """Return whichever of ``verts_local`` / ``verts_world`` lines up with
    ``field3d``'s world-space domain.

    World space is correct whenever ``obj.matrix_world`` matches the solved
    part's transform. Comparing bounding-box overlap with the field's box also
    covers a stale matrix or a modifier that changed the evaluated shape; a
    warning is printed if neither candidate overlaps well."""
    dims = np.asarray(field3d.shape, dtype=float)
    field_min = np.asarray(origin, dtype=float)
    field_max = field_min + dims * float(vsize)

    world_overlap = _bbox_overlap_fraction(verts_world, field_min, field_max)
    local_overlap = _bbox_overlap_fraction(verts_local, field_min, field_max)

    # Prefer world-space (the mathematically correct choice whenever
    # matrix_world is right) as long as it overlaps at all better than local
    # does; only fall back to local if local is the one that actually
    # matches the field's domain.
    if local_overlap > world_overlap:
        chosen, chosen_name, frac = verts_local, "local", local_overlap
    else:
        chosen, chosen_name, frac = verts_world, "world", world_overlap

    if frac < 0.5:
        print(f"[VoxelSim FEA] WARNING: '{obj.name}' result-mesh vertices "
             f"don't line up well with the solved field's own bounding box "
             f"even after checking both local and world coordinates "
             f"(best overlap: {chosen_name}-space, {frac:.0%}) -- the "
             f"baked colors are likely wrong. world bbox of verts: "
             f"{np.round(verts_world.min(axis=0), 4).tolist()}.."
             f"{np.round(verts_world.max(axis=0), 4).tolist()}; field bbox: "
             f"{np.round(field_min, 4).tolist()}.."
             f"{np.round(field_max, 4).tolist()}; obj.matrix_world="
             f"{[list(np.round(row, 4)) for row in np.array(obj.matrix_world)]}")
    return chosen


def _pick_bisect_matrix(obj, field3d, origin, vsize):
    """Return obj.matrix_world if world-transformed vertices are the ones
    that actually line up with field3d's own domain, or None if the mesh's
    own local coordinates already line up (i.e. no transform needed). Same
    self-correcting overlap check as _pick_sample_space, reused here so
    _bisect_to_voxel_grid slices along the grid planes in the right space.
    """
    me = obj.data
    if len(me.vertices) == 0:
        return obj.matrix_world
    co = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get('co', co)
    verts_local = co.reshape(-1, 3)
    verts_world = _local_to_world(verts_local, obj.matrix_world)
    dims = np.asarray(field3d.shape, dtype=float)
    field_min = np.asarray(origin, dtype=float)
    field_max = field_min + dims * float(vsize)
    local_overlap = _bbox_overlap_fraction(verts_local, field_min, field_max)
    world_overlap = _bbox_overlap_fraction(verts_world, field_min, field_max)
    if local_overlap > world_overlap:
        return None
    return obj.matrix_world


def _bisect_to_voxel_grid(obj, origin, vsize, dims, matrix,
                          max_faces=_SUBDIV_MAX_VERTS):
    """Cut ``obj``'s mesh in place along every axis-aligned voxel-grid plane that
    crosses its bounding box, so each resulting face lies entirely within one
    voxel cell.

    This makes flat per-face coloring exact and independent of the source
    triangulation: a face confined to one cell needs only that cell's value.

    matrix : ``obj.matrix_world`` to cut in world space, or None to cut in the
    mesh's local coordinates (see ``_pick_bisect_matrix``); ``origin``/``vsize``/
    ``dims`` must be in the same space.

    Non-fatal and capped at ``max_faces``: on
    any error or when the cap is hit the mesh stays partially sliced, and a
    message is printed."""
    if not _HAS_BPY:
        return
    me = obj.data
    if len(me.polygons) == 0:
        return
    try:
        bm = bmesh.new()
        bm.from_mesh(me)
        if matrix is not None:
            bmesh.ops.transform(bm, matrix=matrix, verts=bm.verts)

        origin = np.asarray(origin, dtype=float)
        nx, ny, nz = dims
        capped = False
        for axis, n in enumerate((nx, ny, nz)):
            if capped or n < 2:
                continue
            coords = [v.co[axis] for v in bm.verts]
            if not coords:
                continue
            lo, hi = min(coords), max(coords)
            plane_no = [0.0, 0.0, 0.0]
            plane_no[axis] = 1.0
            for i in range(1, n):
                plane_val = origin[axis] + i * vsize
                if plane_val <= lo or plane_val >= hi:
                    continue  # doesn't cross this mesh's own bbox -- no-op
                if len(bm.faces) >= max_faces:
                    capped = True
                    break
                plane_co = [0.0, 0.0, 0.0]
                plane_co[axis] = plane_val
                geom = list(bm.verts) + list(bm.edges) + list(bm.faces)
                bmesh.ops.bisect_plane(
                    bm, geom=geom, plane_co=plane_co, plane_no=plane_no,
                    clear_inner=False, clear_outer=False)

        if matrix is not None:
            bmesh.ops.transform(bm, matrix=matrix.inverted(), verts=bm.verts)

        if capped:
            print(f"[VoxelSim FEA] voxel-grid surface slicing for '{obj.name}' "
                 f"hit its {max_faces}-face cap before every grid plane was "
                 f"cut -- some faces may still straddle a voxel-cell "
                 f"boundary (coarser-than-intended color detail for this "
                 f"part/resolution combo).")
        bm.to_mesh(me)
        bm.free()
        me.update()
    except Exception as exc:  # noqa: BLE001
        print(f"[VoxelSim FEA] voxel-grid surface slicing skipped for "
             f"'{obj.name}': {exc}")


def clear_result_colors(obj):
    """Remove the baked color attribute + preview material slot, if present
    (used when the user turns the surface overlay off)."""
    if not _HAS_BPY or obj is None:
        return
    me = obj.data
    attr = me.color_attributes.get(_RESULT_ATTR)
    if attr is not None:
        try:
            me.color_attributes.remove(attr)
        except Exception:
            pass
    mat = bpy.data.materials.get(_RESULT_MAT)
    if mat is not None and len(me.materials) and me.materials[0] == mat:
        me.materials[0] = None


# ---------------------------------------------------------------------------
# Voxel cloud: every active element as its own colored cube, for the
# cross-section view. Plain Python-built cube geometry rather than Geometry
# Nodes instancing; Geometry Nodes only does the clip, driven by a movable
# Empty.
# ---------------------------------------------------------------------------

_CLIP_GROUP = "VoxelSimFEA_VoxelClip"
_CLIP_EMPTY = "VoxelSimFEA_ClipPlane"
_CLIP_MODIFIER = "VoxelSimFEA_VoxelClip"

_CUBE_LOCAL_VERTS = np.array([
    [-0.5, -0.5, -0.5], [0.5, -0.5, -0.5], [0.5, 0.5, -0.5], [-0.5, 0.5, -0.5],
    [-0.5, -0.5, 0.5], [0.5, -0.5, 0.5], [0.5, 0.5, 0.5], [-0.5, 0.5, 0.5],
], dtype=float)
_CUBE_LOCAL_FACES = np.array([
    [0, 1, 2, 3], [4, 7, 6, 5], [0, 4, 5, 1],
    [3, 2, 6, 7], [0, 3, 7, 4], [1, 5, 6, 2],
], dtype=np.int64)


def _active_voxel_centers(active3d, origin, vsize):
    """World-space centers of every True cell in active3d, in the same flat
    (C/'ij') order as active3d.ravel() - so a field3d[active3d] slice lines
    up 1:1 with these points for coloring."""
    nx, ny, nz = active3d.shape
    origin = np.asarray(origin, dtype=float)
    ix, iy, iz = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz),
                             indexing='ij')
    centers = np.stack([ix, iy, iz], axis=-1).astype(float)
    centers = origin + (centers + 0.5) * vsize
    return centers[np.asarray(active3d, dtype=bool)]


def _voxel_cubes(active3d, origin, vsize):
    """One independent cube per active element: (N*8, 3) verts, (N*6, 4)
    faces. Vertices for cube i occupy [8*i : 8*i+8], in the same order as
    _active_voxel_centers - so per-voxel data (e.g. stress) can be repeated
    8x to color every cube's own vertices without any lookup."""
    centers = _active_voxel_centers(active3d, origin, vsize)
    n = len(centers)
    if n == 0:
        return np.zeros((0, 3)), np.zeros((0, 4), dtype=np.int64)
    verts = (centers[:, None, :]
            + _CUBE_LOCAL_VERTS[None, :, :] * vsize).reshape(-1, 3)
    faces = (_CUBE_LOCAL_FACES[None, :, :]
            + (np.arange(n, dtype=np.int64) * 8)[:, None, None]).reshape(-1, 4)
    return verts, faces


def _cubes_mesh_to_object(verts, faces, name, collection=None):
    """Lean mesh builder for the voxel-cube cloud: no per-polygon smooth-
    shading loop / validate() pass -- each voxel should read as a flat-shaded
    cube, and a Python per-polygon loop doesn't scale to the millions of
    faces a fine, dense grid produces."""
    if not _HAS_BPY:
        raise RuntimeError("_cubes_mesh_to_object requires Blender")
    verts = np.asarray(verts, dtype=float)
    vlist = verts.tolist() if len(verts) else []
    flist = faces.tolist() if isinstance(faces, np.ndarray) else [list(f) for f in faces]

    mesh = bpy.data.meshes.new(name + "_mesh")
    mesh.from_pydata(vlist, [], flist)
    mesh.update()

    obj = bpy.data.objects.get(name)
    if obj is None:
        obj = bpy.data.objects.new(name, mesh)
        target = collection if collection is not None else bpy.context.scene.collection
        target.objects.link(obj)
    else:
        old = obj.data
        obj.data = mesh
        if old.users == 0:
            bpy.data.meshes.remove(old)
    return obj


# Cull elements below this fraction of the vmax..vmin color range from the
# cloud entirely, not just color them dark -- otherwise the exterior is a
# solid low-value shell you'd have to clip through before seeing anything.
_CLOUD_MIN_FRAC = 0.05


def voxel_cloud_to_object(field3d, active3d, origin, vsize, vmax, vmin,
                          name, collection=None, min_frac=_CLOUD_MIN_FRAC,
                          bands=None):
    """Build (or reuse) the cross-section object: one real, fully-colored
    cube for every active element that clears min_frac of the color range.
    Colors are exact (no interpolation) - each cube's 8 vertices just take
    that element's own field value.

    bands : forwarded to _jet_rgb -- an int for discrete "Contour" shading
    (properties.color_mode == 'BANDED'), None/<=1 for the default
    continuous-per-cell gradient, so the cross-section cloud stays in sync
    with whatever shading mode the surface results are using.
    """
    active_mask = np.asarray(active3d, dtype=bool)
    field3d = np.asarray(field3d)
    threshold = float(vmin) + min_frac * max(float(vmax) - float(vmin), 1e-12)
    keep = active_mask & (field3d >= threshold)

    verts, faces = _voxel_cubes(keep, origin, vsize)
    obj = _cubes_mesh_to_object(verts, faces, name, collection=collection)
    if len(verts):
        vals = field3d[keep]
        span = max(float(vmax) - float(vmin), 1e-12)
        t = (vals - float(vmin)) / span
        rgb = _jet_rgb(t, bands)
        rgba = np.concatenate([rgb, np.ones((len(rgb), 1))], axis=-1)
        _bake_vertex_colors(obj, np.repeat(rgba, 8, axis=0))
    return obj


def _build_voxel_clip_group(grp):
    """Geometry it receives in, geometry clipped by a plane out - nothing
    else. The plane is defined by an Empty's world position + local Z axis:
    a face survives if dot(face_position - empty.location, empty.z_axis) <=
    0. 'Enable Clip' gates the whole thing so the cloud stays intact until
    you deliberately turn slicing on.
    """
    iface = grp.interface
    iface.new_socket("Geometry", in_out='INPUT', socket_type='NodeSocketGeometry')
    iface.new_socket("Geometry", in_out='OUTPUT', socket_type='NodeSocketGeometry')
    iface.new_socket("Clip Empty", in_out='INPUT',
                     socket_type='NodeSocketObject')
    enable_in = iface.new_socket("Enable Clip", in_out='INPUT',
                                 socket_type='NodeSocketBool')
    enable_in.default_value = False

    nodes, links = grp.nodes, grp.links
    nodes.clear()

    n_in = nodes.new('NodeGroupInput')
    n_in.location = (-700, 0)
    n_out = nodes.new('NodeGroupOutput')
    n_out.location = (500, 0)

    n_objinfo = nodes.new('GeometryNodeObjectInfo')
    n_objinfo.transform_space = 'ORIGINAL'
    n_objinfo.location = (-450, -250)

    n_rot = nodes.new('ShaderNodeVectorRotate')
    n_rot.rotation_type = 'EULER_XYZ'
    n_rot.inputs['Vector'].default_value = (0.0, 0.0, 1.0)
    n_rot.location = (-250, -250)

    n_pos = nodes.new('GeometryNodeInputPosition')
    n_pos.location = (-250, -450)

    n_sub = nodes.new('ShaderNodeVectorMath')
    n_sub.operation = 'SUBTRACT'
    n_sub.location = (-50, -350)

    n_dot = nodes.new('ShaderNodeVectorMath')
    n_dot.operation = 'DOT_PRODUCT'
    n_dot.location = (150, -350)

    n_cmp = nodes.new('FunctionNodeCompare')
    n_cmp.data_type = 'FLOAT'
    n_cmp.operation = 'GREATER_THAN'
    n_cmp.inputs['B'].default_value = 0.0
    n_cmp.location = (350, -350)

    n_del = nodes.new('GeometryNodeDeleteGeometry')
    n_del.domain = 'FACE'
    n_del.mode = 'ALL'
    n_del.location = (150, 100)

    n_switch = nodes.new('GeometryNodeSwitch')
    n_switch.input_type = 'GEOMETRY'
    n_switch.location = (300, 0)

    links.new(n_in.outputs['Clip Empty'], n_objinfo.inputs['Object'])
    links.new(n_objinfo.outputs['Rotation'], n_rot.inputs['Rotation'])
    links.new(n_pos.outputs['Position'], n_sub.inputs[0])
    links.new(n_objinfo.outputs['Location'], n_sub.inputs[1])
    links.new(n_sub.outputs['Vector'], n_dot.inputs[0])
    links.new(n_rot.outputs['Vector'], n_dot.inputs[1])
    links.new(n_dot.outputs['Value'], n_cmp.inputs['A'])
    links.new(n_cmp.outputs['Result'], n_del.inputs['Selection'])
    links.new(n_in.outputs['Geometry'], n_del.inputs['Geometry'])

    links.new(n_in.outputs['Enable Clip'], n_switch.inputs['Switch'])
    links.new(n_in.outputs['Geometry'], n_switch.inputs['False'])
    links.new(n_del.outputs['Geometry'], n_switch.inputs['True'])
    links.new(n_switch.outputs['Output'], n_out.inputs['Geometry'])


_CLIP_GROUP_REQUIRED_SOCKETS = {"Clip Empty", "Enable Clip"}


def _ensure_voxel_clip_group():
    """Get-or-create the voxel-clip Geometry Nodes group.

    Also self-heals a stale/incompatible cached group: if a node group named
    _CLIP_GROUP already exists in the .blend but is missing one of the input
    sockets this add-on expects (e.g. left over from an interrupted rebuild
    or a manual edit), it is removed and rebuilt from scratch rather than
    silently reused. This matters because ensure_stress_cloud_geonodes only
    assigns the Clip Empty / Enable Clip modifier inputs when those sockets
    exist, so a stale group missing a socket would otherwise fail silently
    (the modifier does nothing until the user manually re-picks the Empty).
    """
    grp = bpy.data.node_groups.get(_CLIP_GROUP)
    if grp is not None:
        names = {item.name for item in grp.interface.items_tree
                 if getattr(item, "item_type", None) == 'SOCKET'
                 and item.in_out == 'INPUT'}
        if names >= _CLIP_GROUP_REQUIRED_SOCKETS:
            return grp
        try:
            bpy.data.node_groups.remove(grp)
        except Exception:  # noqa: BLE001
            pass
        grp = None
    grp = bpy.data.node_groups.new(_CLIP_GROUP, 'GeometryNodeTree')
    try:
        _build_voxel_clip_group(grp)
    except Exception:
        bpy.data.node_groups.remove(grp)
        raise
    return grp


def _ensure_clip_empty(collection=None):
    obj = bpy.data.objects.get(_CLIP_EMPTY)
    if obj is not None:
        return obj
    obj = bpy.data.objects.new(_CLIP_EMPTY, None)
    obj.empty_display_type = 'PLAIN_AXES'
    obj.empty_display_size = 1.0
    target = collection if collection is not None else bpy.context.scene.collection
    target.objects.link(obj)
    return obj


def ensure_stress_cloud_geonodes(obj, collection=None, enable_clip=None):
    """Attach (or refresh) the voxel-clip modifier: once 'Enable Clip' is on,
    it deletes every cube face on one side of the VoxelSimFEA_ClipPlane Empty.

    enable_clip : None leaves the modifier's current toggle alone; True/False
    forces it - used to flip the cross-section on automatically once a solve
    finishes, so you see the cut immediately instead of a solid shell.

    Never raises - a Geometry Nodes API mismatch on some Blender version
    should just mean "no cross-section today", not a failed solve.
    """
    if not _HAS_BPY:
        return
    try:
        grp = _ensure_voxel_clip_group()
        empty = _ensure_clip_empty(collection)
        mod = obj.modifiers.get(_CLIP_MODIFIER)
        is_new = mod is None
        if mod is None or mod.type != 'NODES':
            mod = obj.modifiers.new(_CLIP_MODIFIER, 'NODES')
        mod.node_group = grp
        ids = {item.name: item.identifier for item in grp.interface.items_tree
              if getattr(item, "item_type", None) == 'SOCKET'
              and item.in_out == 'INPUT'}
        if "Clip Empty" in ids:
            mod[ids["Clip Empty"]] = empty
        if "Enable Clip" in ids:
            if enable_clip is not None:
                mod[ids["Enable Clip"]] = bool(enable_clip)
            elif is_new:
                mod[ids["Enable Clip"]] = False   # off by default - opt in
    except Exception as exc:  # noqa: BLE001
        print(f"[VoxelSim FEA] voxel clip setup skipped: {exc}")
