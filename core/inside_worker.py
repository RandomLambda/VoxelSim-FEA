# SPDX-License-Identifier: GPL-3.0-or-later
"""
Point-in-mesh and voxel-fill tests, free of any Blender dependency.

The heavy inner loop of voxelization: which voxel centres / grid nodes lie
inside the part, a support or a load. Only numpy at module scope, so it runs
in the plain-Python solver subprocess (no ``bpy``).

* ``center_solid_mask`` - centre test of every voxel by x-directed scanlines
  (fast, used for the part).
* ``fraction_solid_mask`` - volume fraction of every voxel by sub-sampling.
* ``inside_mask`` - parity ray-cast for arbitrary points (grid nodes of
  supports and loads). Vectorised numpy version, or ``trimesh`` + ``rtree``
  (bundled wheels) for meshes with more than a few hundred triangles.
"""

import numpy as np

# Tilted, non-axis-aligned ray direction: with an
# axis-aligned build mesh and an axis-aligned voxel lattice a pure +X ray
# grazes faces edge-on and the crossing-parity test misfires, punching holes
# in the mask. A tilted direction can never lie in a face plane, so parity is
# robust. Kept here (numpy only) so the worker needs no mathutils.
_RAY_DIR = np.array([1.0, 0.0073301, 0.0031337])
_RAY_DIR = _RAY_DIR / np.linalg.norm(_RAY_DIR)

# Base points per chunk for the numpy path's (P_chunk x T x 3) temporary
# arrays; scaled down with the triangle count by _numpy_chunk_size.
_POINT_CHUNK = 20000

# Upper bound on (point, triangle) pairs held across the temporary arrays of
# _inside_mask_numpy at once (keeps peak memory in the low hundreds of MB).
_MAX_PAIRS_PER_CHUNK = 4_000_000


def _numpy_chunk_size(n_tris):
    """Points per chunk for _inside_mask_numpy, bounded by the triangle count so
    memory stays limited for dense meshes."""
    if n_tris <= 0:
        return _POINT_CHUNK
    return max(1, min(_POINT_CHUNK, _MAX_PAIRS_PER_CHUNK // n_tris))


# --- grid point generation (mirrors core.voxelize.Grid; kept bpy-free) -------
# The worker generates the (potentially millions of) voxel-center / node
# coordinates itself from the cheap grid description, so the Blender main thread
# never has to build or pickle those big arrays. Formulas MUST match
# voxelize.Grid.voxel_centers / node_coords exactly (FEA node/element ordering).

def voxel_centers(dims, origin, vsize):
    nx, ny, nz = dims
    origin = np.asarray(origin, dtype=np.float64)
    vsize = float(vsize)
    xs = (np.arange(nx) + 0.5) * vsize + origin[0]
    ys = (np.arange(ny) + 0.5) * vsize + origin[1]
    zs = (np.arange(nz) + 0.5) * vsize + origin[2]
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing='ij')
    return np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)


def node_coords(dims, origin, vsize):
    nx, ny, nz = dims
    origin = np.asarray(origin, dtype=np.float64)
    vsize = float(vsize)
    nxp, nyp, nzp = nx + 1, ny + 1, nz + 1
    n = np.arange(nxp * nyp * nzp)
    ix = n % nxp
    iy = (n // nxp) % nyp
    iz = n // (nxp * nyp)
    coords = np.stack([ix, iy, iz], axis=1).astype(np.float64) * vsize
    return coords + origin

# Above this triangle count trimesh+rtree beats the numpy P*T broadcast;
# below it numpy wins, since trimesh's fixed setup cost (Trimesh object plus
# rtree index) dominates for small meshes. Used for the node-target queries
# (supports/loads); the part itself is voxelized by center_solid_mask().
_TRIMESH_TRI_THRESHOLD = 600


def fraction_solid_mask(verts, faces, dims, origin, vsize, k=None,
                        max_samples=60_000_000, max_cells=30_000_000):
    """Volume fraction phi in [0, 1] of every voxel that lies inside the
    closed mesh, estimated from ``k**3`` centre samples per voxel (the same
    centre test as ``center_solid_mask`` on a k times finer grid). Returns a
    flat float array in the order of ``voxel_centers()``.

    ``k`` (samples per voxel edge) is chosen so that the total number of
    samples stays below ``max_samples``, between 2 and 8; a surface position
    is then resolved to ``vsize / (2 k)``. The fine grid is processed in
    slabs of voxel layers along x so that its size stays below ``max_cells``.
    """
    nx, ny, nz = (int(d) for d in dims)
    origin = np.asarray(origin, dtype=np.float64)
    vsize = float(vsize)
    if k is None:
        k = int(np.clip(np.floor((max_samples / (nx * ny * nz)) ** (1 / 3)),
                        2, 8))
    phi = np.zeros((nx, ny, nz), dtype=np.float32)
    layer = (ny * k) * (nz * k) * k              # fine cells per voxel layer
    step = max(1, int(max_cells // max(layer, 1)))
    for x0 in range(0, nx, step):
        x1 = min(nx, x0 + step)
        o = origin + np.array([x0 * vsize, 0.0, 0.0])
        fine = center_solid_mask(verts, faces, ((x1 - x0) * k, ny * k, nz * k),
                                 o, vsize / k)
        fine = fine.reshape(x1 - x0, k, ny, k, nz, k)
        phi[x0:x1] = fine.mean(axis=(1, 3, 5))
    return phi.ravel(order='C')


def center_solid_mask(verts, faces, dims, origin, vsize):
    """Solid voxelization by the voxel-CENTRE rule: a cell is solid if its
    centre lies inside the closed mesh. Same result as inside_mask() on
    voxel_centers(), but evaluated with x-directed scanlines through the
    centre columns, so the cost is O(n_tris * footprint + n_cells) instead of
    O(n_cells * n_tris).

    This is the voxelization used by every solve path.

    Returns a flat bool array (C order over (nx, ny, nz), same as
    voxel_centers()).
    """
    nx, ny, nz = (int(d) for d in dims)
    origin = np.asarray(origin, dtype=np.float64)
    vsize = float(vsize)
    v = np.asarray(verts, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    mask = np.zeros((nx, ny, nz), dtype=bool)
    if len(f) == 0:
        return mask.ravel(order='C')

    xs = origin[0] + (np.arange(nx) + 0.5) * vsize
    ys = origin[1] + (np.arange(ny) + 0.5) * vsize
    zs = origin[2] + (np.arange(nz) + 0.5) * vsize
    # Tiny irrational nudge of the scanlines so they never pass exactly
    # through a mesh edge or vertex (same purpose as the tilted ray above).
    ys_s = ys + 1.37e-7 * vsize
    zs_s = zs + 2.91e-7 * vsize

    cols_j, cols_k, cols_x = [], [], []
    A, B, C = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    for t in range(len(f)):
        a, b, c = A[t], B[t], C[t]
        j0 = max(int(np.ceil((min(a[1], b[1], c[1]) - origin[1]) / vsize - 0.5)), 0)
        j1 = min(int(np.floor((max(a[1], b[1], c[1]) - origin[1]) / vsize - 0.5)), ny - 1)
        k0 = max(int(np.ceil((min(a[2], b[2], c[2]) - origin[2]) / vsize - 0.5)), 0)
        k1 = min(int(np.floor((max(a[2], b[2], c[2]) - origin[2]) / vsize - 0.5)), nz - 1)
        if j1 < j0 or k1 < k0:
            continue
        den = (b[1] - a[1]) * (c[2] - a[2]) - (c[1] - a[1]) * (b[2] - a[2])
        if den == 0.0:
            continue                      # triangle parallel to the scanlines
        J, K = np.meshgrid(np.arange(j0, j1 + 1), np.arange(k0, k1 + 1),
                           indexing='ij')
        py, pz = ys_s[J], zs_s[K]
        l1 = ((py - a[1]) * (c[2] - a[2]) - (c[1] - a[1]) * (pz - a[2])) / den
        l2 = ((b[1] - a[1]) * (pz - a[2]) - (py - a[1]) * (b[2] - a[2])) / den
        l0 = 1.0 - l1 - l2
        ok = (l0 > 0) & (l1 > 0) & (l2 > 0)
        if ok.any():
            cols_j.append(J[ok])
            cols_k.append(K[ok])
            cols_x.append((l0 * a[0] + l1 * b[0] + l2 * c[0])[ok])
    if not cols_j:
        return mask.ravel(order='C')

    cj = np.concatenate(cols_j)
    ck = np.concatenate(cols_k)
    cx = np.concatenate(cols_x)
    col = cj * nz + ck
    order = np.lexsort((cx, col))
    col, cx = col[order], cx[order]
    starts = np.flatnonzero(np.r_[True, col[1:] != col[:-1]])
    ends = np.r_[starts[1:], len(col)]
    for s0, s1 in zip(starts, ends):
        cr = cx[s0:s1]                     # sorted crossings of this column
        n_right = cr.size - np.searchsorted(cr, xs, side='right')
        j, k = divmod(int(col[s0]), nz)
        mask[:, j, k] = (n_right % 2) == 1
    return mask.ravel(order='C')


def _inside_mask_numpy(verts, faces, points, direction=None, progress_cb=None):
    """Vectorized single-ray parity inside test.

    Casts one fixed-direction ray from every point and counts forward triangle
    crossings; odd => inside a closed mesh. ``faces`` must be triangles
    (N, 3). Returns a bool array of length ``len(points)``.
    """
    if direction is None:
        direction = _RAY_DIR
    d = np.asarray(direction, dtype=np.float64)
    verts = np.asarray(verts, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    points = np.asarray(points, dtype=np.float64)

    n = len(points)
    inside = np.zeros(n, dtype=bool)
    if n == 0 or len(faces) == 0:
        return inside

    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    e1 = v1 - v0                       # (T, 3)
    e2 = v2 - v0                       # (T, 3)
    pvec = np.cross(d, e2)            # (T, 3)
    det = np.einsum('ij,ij->i', e1, pvec)   # (T,)
    eps = 1e-9
    parallel = np.abs(det) < eps
    inv_det = np.zeros_like(det)
    inv_det[~parallel] = 1.0 / det[~parallel]

    chunk = _numpy_chunk_size(len(faces))
    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        p = points[start:stop]                       # (P, 3)
        # tvec = p - v0 for every (point, triangle) pair -> (P, T, 3)
        tvec = p[:, None, :] - v0[None, :, :]
        u = np.einsum('ptj,tj->pt', tvec, pvec) * inv_det[None, :]
        qvec = np.cross(tvec, e1[None, :, :])        # (P, T, 3)
        v = np.einsum('j,ptj->pt', d, qvec) * inv_det[None, :]
        t = np.einsum('tj,ptj->pt', e2, qvec) * inv_det[None, :]
        hit = (~parallel[None, :] & (u >= -1e-7) & (v >= -1e-7)
               & (u + v <= 1.0 + 1e-7) & (t > 1e-7))
        inside[start:stop] = (hit.sum(axis=1) % 2) == 1
        if progress_cb is not None:
            progress_cb(stop)
    return inside


def _inside_mask_trimesh(verts, faces, points, progress_cb=None):
    """Inside test with trimesh, using rtree for the broad phase.

    trimesh and rtree are bundled wheels (see blender_manifest.toml). embree is
    not bundled; ``mesh.contains()`` works with rtree alone. The caller falls
    back to the numpy test if trimesh is unavailable or fails."""
    import trimesh
    mesh = trimesh.Trimesh(vertices=np.asarray(verts, dtype=np.float64),
                           faces=np.asarray(faces, dtype=np.int64),
                           process=False)
    inside = mesh.contains(np.asarray(points, dtype=np.float64))
    if progress_cb is not None:
        progress_cb(len(points))
    return np.asarray(inside, dtype=bool)


def inside_mask(verts, faces, points, direction=None, prefer_trimesh=True,
                progress_cb=None):
    """Inside test with automatic backend choice.

    Uses the bundled trimesh+rtree path once the mesh is heavy enough to
    justify their fixed overhead (see _TRIMESH_TRI_THRESHOLD); otherwise the
    dependency-free numpy path, which also serves as the safety net if a
    platform has no matching bundled wheel.
    """
    faces = np.asarray(faces, dtype=np.int64)
    if prefer_trimesh and len(faces) >= _TRIMESH_TRI_THRESHOLD:
        try:
            return _inside_mask_trimesh(verts, faces, points,
                                        progress_cb=progress_cb)
        except Exception:
            pass  # no wheel for this platform, or trimesh failed -> numpy
    return _inside_mask_numpy(verts, faces, points, direction=direction,
                              progress_cb=progress_cb)


def open_edge_count(verts, faces):
    """Number of mesh edges used by an odd number of triangles (after merging
    vertices at the same position): 0 for a closed mesh, > 0 if it has holes
    or missing faces. The inside tests only mean something for closed
    meshes."""
    v = np.asarray(verts, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    if len(f) == 0:
        return 0

    def odd_edges(tri):
        e = np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]],
                                    tri[:, [2, 0]]]), axis=1)
        e = e[e[:, 0] != e[:, 1]]
        _, cnt = np.unique(e[:, 0] * len(v) + e[:, 1], return_counts=True)
        return int((cnt % 2 == 1).sum())

    n = odd_edges(f)
    if n == 0:
        return 0
    # Duplicate vertices at the same position (split edges) are not holes
    span = float(np.ptp(v, axis=0).max()) or 1.0
    key = np.round(v / (span * 1e-7)).astype(np.int64)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    return odd_edges(inv.ravel()[f])


def _seg_dist2(p, a, ab, ab2):
    """Squared distance of every point (P,1,3) to the segments a + t*ab
    (T,3), t clamped to [0, 1]; result (P, T)."""
    t = np.clip(np.einsum('ptj,tj->pt', p - a[None], ab) / ab2[None], 0.0, 1.0)
    d = p - a[None] - t[..., None] * ab[None]
    return np.einsum('ptj,ptj->pt', d, d)


def _morton_order(pts):
    """Indices that sort points along a Z-order curve, so that consecutive
    chunks of them are compact in space."""
    lo = pts.min(axis=0)
    q = ((pts - lo) / max(float(np.ptp(pts, axis=0).max()), 1e-300)
         * 1023).astype(np.int64)

    def spread(n):                     # 10 bits -> every third bit
        n = (n | (n << 16)) & 0x30000ff
        n = (n | (n << 8)) & 0x300f00f
        n = (n | (n << 4)) & 0x30c30c3
        return (n | (n << 2)) & 0x9249249
    return np.argsort(spread(q[:, 0]) | (spread(q[:, 1]) << 1)
                      | (spread(q[:, 2]) << 2), kind='stable')


def near_mask(verts, faces, points, tol):
    """True for the points within ``tol`` of the mesh surface (distance to
    the nearest triangle, so it does not matter on which side of a thin or
    open mesh the point lies). Brute force over (point, triangle) pairs, but
    in spatially compact chunks of points with only the triangles whose
    bounding box reaches the chunk; meant for the candidate nodes on a
    part's surface, not for a whole grid."""
    v = np.asarray(verts, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    pts = np.asarray(points, dtype=np.float64)
    near = np.zeros(len(pts), dtype=bool)
    if len(pts) == 0 or len(f) == 0:
        return near
    A, B, C = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    lo = np.minimum(np.minimum(A, B), C) - tol
    hi = np.maximum(np.maximum(A, B), C) + tol
    tol2 = tol * tol
    order = _morton_order(pts)
    chunk = 256
    for s0 in range(0, len(pts), chunk):
        idx = order[s0:s0 + chunk]
        p = pts[idx]
        sel = np.all((lo <= p.max(axis=0)) & (hi >= p.min(axis=0)), axis=1)
        if not sel.any():
            continue
        a, b, c = A[sel], B[sel], C[sel]
        e0, e1, e2 = b - a, c - a, c - b
        n = np.cross(e0, e1)
        nn = np.maximum(np.linalg.norm(n, axis=1), 1e-300)
        d00 = np.einsum('tj,tj->t', e0, e0)
        d01 = np.einsum('tj,tj->t', e0, e1)
        d11 = np.einsum('tj,tj->t', e1, e1)
        d22 = np.einsum('tj,tj->t', e2, e2)
        d33 = d11                                   # |a - c|^2
        den = d00 * d11 - d01 * d01
        ok = den > 1e-30 * np.maximum(d00 * d11, 1e-300)
        den = np.where(ok, den, 1.0)
        step = max(1, (_MAX_PAIRS_PER_CHUNK // 8) // len(a))
        for q0 in range(0, len(p), step):
            pp = p[q0:q0 + step, None, :]                     # (P, 1, 3)
            w = pp - a[None]                                  # (P, T, 3)
            d20 = np.einsum('ptj,tj->pt', w, e0)
            d21 = np.einsum('ptj,tj->pt', w, e1)
            bv = (d11 * d20 - d01 * d21) / den
            bw = (d00 * d21 - d01 * d20) / den
            over = ok & (bv >= 0) & (bw >= 0) & (bv + bw <= 1)
            plane = np.einsum('ptj,tj->pt', w, n) / nn
            d2 = np.minimum(
                np.minimum(_seg_dist2(pp, a, e0, np.maximum(d00, 1e-300)),
                           _seg_dist2(pp, b, e2, np.maximum(d22, 1e-300))),
                _seg_dist2(pp, c, -e1, np.maximum(d33, 1e-300)))
            d2 = np.where(over, plane * plane, d2)
            near[idx[q0:q0 + step]] = (d2 <= tol2).any(axis=1)
    return near


# ---------------------------------------------------------------------------
# Standalone subprocess entry point
# ---------------------------------------------------------------------------
