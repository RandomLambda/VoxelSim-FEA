# SPDX-License-Identifier: GPL-3.0-or-later
"""
Single linear-elastic FEA solve, run in a separate process.

Threads sharing Blender's C data structures are a known crash source, so
the actual solve runs in a subprocess instead. Per grid placement (one, or
several sub-voxel-shifted ones, see _worker_main):

  1. inside tests (part / exclusions / bearings / loads) -> grid masks
  2. grid assembly (active voxels, fixed DOFs, force vector)
  3. ONE linear-elastic FEA solve with the real material's E/nu
  4. real (Pa) von Mises stress + a safety-factor field (yield / von Mises)

The worker streams status to a work directory (``status.json``) and writes
``final.pkl`` on completion; the parent (``SolverClient``) polls those files
from the modal timer and never blocks. Only numpy + stdlib at import time, so
importing this module into the add-on (for ``SolverClient``) is cheap and
bpy-free; the actual numeric core (``core.fea``) is imported lazily inside
the worker process, which has no ``bpy`` at all.
"""

import json
import os
import pickle
import shutil
import subprocess
import sys
import tempfile
import time

# Percentile (of active-element von Mises stress) used as the color-scale
# ceiling instead of the raw max, so the handful of singular elements that
# always sit right at point loads/supports on a voxel grid don't wash out
# the rest of the heatmap. The true max is still reported separately as
# ``max_stress_pa`` (unclamped) for the actual engineering number.
_STRESS_PERCENTILE = 99.0


# ===========================================================================
# Parent side: launch + non-blocking poll (runs inside Blender, bpy-free)
# ===========================================================================

class SolverClient:
    """Launch the worker and poll it without blocking.

    Events from :meth:`poll`:
      ('voxel', frac)   - still building the grid (0..1)
      ('solve', info)   - voxelization done, CG solve in progress. info is
                          None until the worker's first throttled progress
                          write, then a dict {'iter', 'resid', 'tol'} with
                          the latest CG iteration/residual-ratio, for a live
                          convergence plot (see ui.py).
      ('done', dict)    - finished; dict has stress3d/safety3d/active3d/
                          origin/vsize/scale info + summary numbers
      ('error', message)
      ('running', frac) - working, nothing new to show yet
    """

    def __init__(self):
        self._proc = None
        self._dir = None
        self._logf = None
        self._finished = False

    def start(self, job):
        self._dir = tempfile.mkdtemp(prefix="blendfea_solve_")
        job_path = os.path.join(self._dir, "job.pkl")
        with open(job_path, "wb") as fh:
            pickle.dump(job, fh)

        cmd = [sys.executable, os.path.abspath(__file__), job_path, self._dir]
        kwargs = {}
        if os.name == "nt":
            kwargs["creationflags"] = 0x08000000   # CREATE_NO_WINDOW
        # The worker imports sibling modules as `core.fea` etc, which only
        # resolves if `blendfea/` (this file's grandparent) is on the
        # *child's* sys.path. Handed via PYTHONPATH in the subprocess's own
        # environment -- Blender's own process/sys.path is never touched.
        env = dict(os.environ)
        pkg_parent = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        env["PYTHONPATH"] = os.pathsep.join(
            p for p in (pkg_parent, env.get("PYTHONPATH", "")) if p)
        self._logf = open(os.path.join(self._dir, "worker.log"), "wb")
        self._proc = subprocess.Popen(
            cmd, stdout=self._logf, stderr=self._logf, env=env, **kwargs)

    def _status(self):
        try:
            with open(os.path.join(self._dir, "status.json")) as fh:
                return json.load(fh)
        except Exception:
            return None

    def _log_tail(self):
        try:
            with open(os.path.join(self._dir, "worker.log"), "rb") as fh:
                return fh.read().decode("utf-8", "replace").strip()
        except Exception:
            return ""

    def poll(self):
        if self._finished:
            return ("running", 1.0)

        st = self._status()
        if st is None:
            if self._proc is not None and self._proc.poll() is not None:
                return ("error", self._log_tail() or "worker exited early")
            return ("running", 0.0)

        phase = st.get("phase")
        if phase == "error":
            return ("error", st.get("error") or self._log_tail() or "worker error")
        if phase == "voxel":
            return ("voxel", float(st.get("frac", 0.0)))
        if phase == "solve":
            info = None
            if "cg_iter" in st:
                info = {"iter": int(st.get("cg_iter", 0)),
                       "resid": float(st.get("cg_resid", float("nan"))),
                       "tol": float(st.get("cg_tol", 1e-6)),
                       "sample": int(st.get("sample", 1)),
                       "n_samples": int(st.get("n_samples", 1))}
            return ("solve", info)
        if phase == "done":
            try:
                with open(os.path.join(self._dir, "final.pkl"), "rb") as fh:
                    final = pickle.load(fh)
            except Exception as exc:
                return ("error", f"could not read solver result: {exc}")
            self._finished = True
            return ("done", final)

        return ("running", 0.0)

    def cancel(self):
        if self._proc is not None and self._proc.poll() is None:
            try:
                self._proc.terminate()
            except Exception:
                pass
        self.cleanup()

    def cleanup(self):
        if self._logf is not None:
            try:
                self._logf.close()
            except Exception:
                pass
            self._logf = None
        if self._dir and os.path.isdir(self._dir):
            shutil.rmtree(self._dir, ignore_errors=True)
        self._dir = None


def solver_available():
    """Whether the out-of-process solver can be launched."""
    try:
        return bool(sys.executable) and os.path.exists(os.path.abspath(__file__))
    except Exception:
        return False


# ===========================================================================
# Child side: the actual worker (runs in the subprocess, no bpy)
# ===========================================================================

def _replace_with_retry(tmp, path, attempts=10, delay=0.05):
    """``os.replace`` that tolerates transient Windows PermissionError if a
    reader (the parent's polling ``open()``, an AV scanner, ...) briefly has
    the destination open."""
    last_exc = None
    for i in range(attempts):
        try:
            os.replace(tmp, path)
            return
        except PermissionError as exc:
            last_exc = exc
            time.sleep(delay * (i + 1))
    raise last_exc


def _atomic_write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(obj, fh)
    _replace_with_retry(tmp, path)


def _atomic_write_pickle(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:
        pickle.dump(obj, fh)
    _replace_with_retry(tmp, path)


def _core_modules():
    """(fea, inside_worker): relative imports when this module is used as
    part of the add-on package, absolute ``core.*`` imports when it runs as
    the helper script (see SolverClient.start, which sets PYTHONPATH)."""
    try:
        from . import fea, inside_worker
    except ImportError:
        from core import fea, inside_worker
    return fea, inside_worker


class _SampleError(Exception):
    """User-facing problem with one grid (support/load misses the part...)."""


def _grid_shifts(n):
    """n quasi-random sub-voxel grid offsets in [0, 1)^3 (Halton bases 2, 3,
    5, plus a tiny irrational offset so voxel centres never land exactly on
    a face of an axis-aligned part)."""
    import numpy as np

    def halton(i, base):
        f, r = 1.0, 0.0
        while i > 0:
            f /= base
            r += f * (i % base)
            i //= base
        return r
    h = np.array([[halton(i + 1, b) for b in (2, 3, 5)] for i in range(n)])
    return np.mod(h + np.sqrt([2.0, 3.0, 5.0]) * 1e-3, 1.0)


# Voxels filled less than MIN_FRACTION are left out (their stiffness would
# be a numerical nuisance without carrying load). Supports and loads may only
# act on "core" voxels: those whose centre lies inside the part or that are
# filled at least CORE_FRACTION -- exactly the voxels of the plain centre
# test, so that boundary conditions behave the same with and without partial
# voxels. Core voxels that carry a support or load are treated as full.
MIN_FRACTION = 0.1
CORE_FRACTION = 0.5


def default_zone_voxels(phi, dims):
    """Radius (in voxels) of the zone around supports and loads that is left
    out of the stress key figure: the mean wall thickness ``4 V / A``
    (volume over exposed surface), at least 2 voxels and at most a quarter
    of the longest part dimension."""
    import numpy as np
    nx, ny, nz = dims
    act = np.asarray(phi).reshape(nx, ny, nz) > 0
    vol = float(np.asarray(phi).sum())
    pad = np.pad(act, 1)
    faces = 0
    for ax in range(3):
        faces += int((act & ~np.roll(pad, 1, ax)[1:-1, 1:-1, 1:-1]).sum())
        faces += int((act & ~np.roll(pad, -1, ax)[1:-1, 1:-1, 1:-1]).sum())
    t = 4.0 * vol / max(faces, 1)
    return float(min(max(t, 2.0), max(2.0, 0.25 * max(dims))))


def solve_model(phi, dims, origin, vsize, bearings, loads, material,
                core=None, surface_stress=True, stress_zone=True,
                compute_mode="AUTO", cpu_threads=0, verbose=False,
                progress_cb=None, keep=False,
                bearing_names=None, load_names=None):
    """Boundary conditions, ONE linear-elastic solve and the result fields for
    a voxel model. ``phi`` is the flat volume fraction per voxel (0/1 for
    binary voxels); ``core`` the voxels that may carry supports and loads
    (default: filled at least half). Bpy-free; raises _SampleError for
    user-facing problems.

    bearings : [(node_mask, (fx, fy, fz))]; loads : [(node_mask, force_N)]
    (``bearing_names`` / ``load_names``: object names for the messages)
    material : {'youngs_modulus', 'poisson', 'yield_strength'} in SI units.
    With ``keep`` the raw per-element arrays are returned under '_raw'
    (used by the test harness, not by the add-on).
    """
    import numpy as np
    fea, _ = _core_modules()
    VoxelFEA, build_edof = fea.VoxelFEA, fea.build_edof

    dims = tuple(int(d) for d in dims)
    nx, ny, nz = dims
    nelem = nx * ny * nz
    phi = np.clip(np.asarray(phi, dtype=float).ravel(), 0.0, 1.0)
    core = (phi >= CORE_FRACTION if core is None
            else np.asarray(core, dtype=bool).ravel() | (phi >= CORE_FRACTION))
    active = (phi >= MIN_FRACTION) | core

    if not core.any():
        raise _SampleError("No material inside the part at this resolution "
                           "(check the Part object / resolution)")
    if not bearings:
        raise _SampleError("No support (bearing) defined")

    # Supports/loads only act on nodes of solid voxels; voxel islands that
    # never reach a support are dropped (zero-energy rigid-body modes that
    # make K singular). See core.fea.assemble_boundary_conditions.
    try:
        active, fixed_dofs, force, bc_info = fea.assemble_boundary_conditions(
            active, dims, bearings, loads, core=core,
            bearing_names=bearing_names, load_names=load_names)
    except ValueError as exc:
        raise _SampleError(str(exc)) from exc
    core &= active
    phi = np.where(active, phi, 0.0)
    # Voxels at a support or load act as full voxels
    bc_nodes = np.zeros((nx + 1) * (ny + 1) * (nz + 1), dtype=bool)
    bc_nodes[np.unique(np.concatenate(
        [fixed_dofs // 3, np.flatnonzero(force) // 3]))] = True
    at_bc = bc_nodes[build_edof(nx, ny, nz)[:, 0::3] // 3].any(axis=1)
    phi = np.where(at_bc & core, 1.0, phi)

    if not np.any(force):
        # Not fatal for the solver (zero load solves to zero displacement)
        # but almost certainly not what the user meant.
        raise _SampleError("No load reaches the part -- check the Load "
                           "mesh(es) and force vector(s)")

    E = float(material["youngs_modulus"])
    nu = float(material["poisson"])
    yield_strength = float(material.get("yield_strength") or 0.0)

    active3d = active.reshape(nx, ny, nz)
    vfea = VoxelFEA(nx, ny, nz, nu=nu, active_elems=active3d,
                    compute_mode=compute_mode, cpu_threads=int(cpu_threads),
                    verbose=bool(verbose))
    try:
        vfea.set_fixed(fixed_dofs)
        # The element stiffness is that of a unit cube, so the per-element
        # modulus is E * vsize (scaled by the volume fraction); the stress
        # recovery uses the same unit-cube B, hence the division by vsize.
        u_full = vfea.solve(E * vsize * phi, force, tol=1e-6,
                            progress_cb=progress_cb)
        sig_raw = vfea.element_stress_tensor(u_full, np.full(nelem, E)) / vsize
    finally:
        resid_history = list(vfea.resid_history)
        vfea.close()

    sig = sig_raw
    if surface_stress:
        sig = fea.extrapolate_surface_stress(sig_raw, active, dims, phi)
    vm = fea.von_mises(sig)

    # Key figures. The stress headline ignores the zone around supports and
    # loads, where the elastic solution is singular and the value just
    # grows with resolution; the maximum over everything is kept alongside.
    zone_vox = default_zone_voxels(phi, dims)
    zone = np.zeros(nelem, dtype=bool)
    if stress_zone:
        zone = fea.support_load_zone(
            dims, [m for m, _ in bearings] + [m for m, _ in loads], zone_vox)
    rated = active & ~zone
    if not rated.any():
        rated = active
    active_vals = vm[active]
    max_stress_all = float(active_vals.max()) if active_vals.size else 0.0
    max_stress_pa = float(vm[rated].max())
    scale_vmax = max(float(np.percentile(active_vals, _STRESS_PERCENTILE))
                     if active_vals.size else 0.0, 1e-6)

    u_nodal = u_full.reshape(-1, 3)
    disp_mag = np.sqrt((u_nodal ** 2).sum(axis=1))
    solid_nodes = fea.solid_node_mask(core, dims)
    max_disp_m = (float(disp_mag[solid_nodes].max())
                  if solid_nodes.any() else 0.0)
    # displacement per element = mean over its 8 corner nodes
    node_ids = build_edof(nx, ny, nz)[:, 0::3] // 3
    disp3d = disp_mag[node_ids].mean(axis=1).reshape(nx, ny, nz)

    # Safety factor field (yield / von Mises), capped so near-zero stress
    # does not blow out the colour scale.
    safety_cap = 10.0
    safety3d = np.zeros(nelem)
    min_safety_factor = None
    if yield_strength > 0 and active_vals.size:
        eps = max(1e-9, 1e-9 * yield_strength)
        safety3d[active] = np.clip(
            yield_strength / np.maximum(active_vals, eps), 0.0, safety_cap)
        min_safety_factor = float(
            yield_strength / max(max_stress_pa, eps))

    disp_vmax = max(float(disp3d[active3d].max()) if active3d.any() else 0.0,
                    1e-9)

    # A deflection comparable to the part's own size is numerical noise
    # whatever CG reports.
    bbox_diag_m = float(np.sqrt(((np.asarray(dims) * vsize) ** 2).sum()))
    plausible_disp = max_disp_m <= 0.5 * bbox_diag_m
    reliable = bool(vfea.last_converged) and plausible_disp

    final = {
        "dims": dims, "origin": np.asarray(origin, dtype=float),
        "vsize": float(vsize),
        "active3d": active3d,
        "stress3d": vm.reshape(nx, ny, nz).astype(np.float32),
        "stress_vmax": scale_vmax,
        "max_stress_pa": max_stress_pa,
        "max_stress_all_pa": max_stress_all,
        "stress_zone_voxels": zone_vox if stress_zone else 0.0,
        "safety3d": safety3d.reshape(nx, ny, nz).astype(np.float32),
        "safety_cap": safety_cap,
        "min_safety_factor": min_safety_factor,
        "yield_strength_pa": yield_strength,
        "displacement3d": disp3d.astype(np.float32),
        "displacement_vmax_m": disp_vmax,
        "max_displacement_m": max_disp_m,
        "cg_iters": int(vfea.last_iters),
        "cg_converged": bool(vfea.last_converged),
        "cg_resid_history": resid_history,
        "cg_tol": 1e-6,
        "reliable": reliable,
        "n_islands_removed": int(bc_info["n_islands_removed"]),
        "support_nodes": list(bc_info["n_fixed_each"]),
        "load_nodes": list(bc_info["n_load_nodes"]),
        "compute_label": vfea.plan.label,
    }
    if keep:
        final["_raw"] = {"u": u_full, "sig_raw": sig_raw, "sig": sig,
                         "vm": vm, "phi": phi, "active": active, "core": core,
                         "zone": zone, "fixed_dofs": fixed_dofs,
                         "force": force, "bc_info": bc_info,
                         "solid_nodes": solid_nodes}
    return final


def _node_solidity(core, dims):
    """(solid, surface) bool per grid node: the node belongs to at least one
    core voxel / to some but not all of its 8 neighbouring voxels (so it lies
    on the part's surface, or on the grid's border)."""
    import numpy as np
    nx, ny, nz = dims
    cnt = np.zeros((nx + 1, ny + 1, nz + 1), dtype=np.int8)
    c = np.asarray(core, dtype=np.int8).reshape(nx, ny, nz)
    for ox in (0, 1):
        for oy in (0, 1):
            for oz in (0, 1):
                cnt[ox:ox + nx, oy:oy + ny, oz:oz + nz] += c
    # node numbering: x fastest (see fea._node_id)
    return ((cnt > 0).ravel(order='F'),
            ((cnt > 0) & (cnt < 8)).ravel(order='F'))


def _reach_mask(q, mask, solid, surface, nodes, tol):
    """Grid nodes a support/load mesh acts on: those inside the mesh.

    Whether a node lies inside a thin or flush-fitting mesh depends on where
    the grid happens to fall (the outermost node layer of the part lies up to
    half a voxel inside or outside its surface), so such a support would
    hold on one grid and do nothing on the next. If no node of the part is
    inside the mesh, the nodes on the part's surface within ``tol`` (half a
    voxel) of the mesh surface count as well, which makes touching the part
    enough. Meshes that already reach nodes of the part are left as they are."""
    import numpy as np
    _, inside_worker = _core_modules()
    if (mask & solid).any():
        return mask
    v = np.asarray(q["verts"], dtype=float)
    cand = np.flatnonzero(surface)
    if cand.size == 0 or len(v) == 0:
        return mask
    p = nodes[cand]
    box = np.all((p >= v.min(axis=0) - tol) & (p <= v.max(axis=0) + tol),
                 axis=1)
    cand, p = cand[box], p[box]
    near = inside_worker.near_mask(v, q["faces"], p, tol)
    out = mask.copy()
    out[cand[near]] = True
    return out


def _solve_on_grid(job, dims, origin, vsize, set_status):
    """Voxelize and solve ONE grid placement (see solve_model)."""
    import numpy as np
    _, inside_worker = _core_modules()

    dims = tuple(int(d) for d in dims)
    origin = np.asarray(origin, dtype=float)
    vsize = float(vsize)
    nx, ny, nz = dims
    direction = job.get("direction")
    partial = bool(job.get("partial_voxels", False))

    nodes = inside_worker.node_coords(dims, origin, vsize)
    n_cells = nx * ny * nz

    # --- inside tests (voxelization), with progress -----------------------
    queries = job["queries"]
    descr = job["descr"]
    cost = [n_cells if q["target"] == "centers" else len(nodes)
            for q in queries]
    total_pts = sum(cost) or 1
    done_pts = 0
    masks = []
    for q, c in zip(queries, cost):
        if q["target"] == "centers":
            # part/exclusions: fast scanline centre test
            m = inside_worker.center_solid_mask(q["verts"], q["faces"],
                                                dims, origin, vsize)
            m = np.asarray(m, dtype=bool)
        else:
            base = done_pts

            def _cb(done_in_query, _base=base):
                set_status(phase="voxel", frac=(_base + done_in_query) / total_pts)
            m = np.asarray(inside_worker.inside_mask(
                q["verts"], q["faces"], nodes, direction=direction,
                progress_cb=_cb), dtype=bool)
        masks.append(m)
        done_pts += c
        set_status(phase="voxel", frac=done_pts / total_pts)

    # --- assemble grid ------------------------------------------------------
    phi = centre = None
    excl = np.zeros(n_cells, dtype=bool)
    for (role, _meta), q, mask in zip(descr, queries, masks):
        if role == "build":
            centre = mask
            phi = (inside_worker.fraction_solid_mask(q["verts"], q["faces"],
                                                     dims, origin, vsize)
                   if partial else mask.astype(float))
        elif role == "exclude":
            excl = excl | mask
    if phi is None:
        phi = np.zeros(n_cells)
        centre = np.zeros(n_cells, dtype=bool)
    phi = np.where(excl, 0.0, phi)
    centre = centre & ~excl

    # Supports and loads need the solid grid, so they are assembled last.
    labels = job.get("labels") or [None] * len(descr)
    solid, surface = _node_solidity(centre | (phi >= CORE_FRACTION), dims)
    bearings, loads, b_names, l_names = [], [], [], []
    for (role, meta), q, mask, name in zip(descr, queries, masks, labels):
        if role in ("bearing", "load"):
            mask = _reach_mask(q, mask, solid, surface, nodes, 0.5 * vsize)
        if role == "bearing":
            bearings.append((mask, meta))
            b_names.append(name)
        elif role == "load":
            loads.append((mask, meta))
            l_names.append(name)

    set_status(phase="solve", frac=0.0)

    # CG convergence is streamed to status.json for the live residual plot,
    # throttled by wall-clock time so that both a fast-diverging and a
    # thousands-of-iterations solve write only a few times a second.
    _last_write = [0.0]
    _MIN_INTERVAL = 0.15

    def _cg_progress(it, resid_ratio, tol):
        now = time.time()
        if now - _last_write[0] < _MIN_INTERVAL:
            return
        _last_write[0] = now
        set_status(phase="solve", frac=0.0, cg_iter=it,
                   cg_resid=resid_ratio, cg_tol=tol)

    return solve_model(
        phi, dims, origin, vsize, bearings, loads, job["material"],
        core=centre, surface_stress=bool(job.get("surface_stress", True)),
        stress_zone=bool(job.get("stress_zone", True)),
        compute_mode=job.get("compute_mode", "AUTO"),
        cpu_threads=int(job.get("cpu_threads", 0)),
        verbose=bool(job.get("verbose", False)),
        progress_cb=_cg_progress, keep=bool(job.get("keep_raw", False)),
        bearing_names=b_names, load_names=l_names)


def _check_meshes(job):
    """Supports and loads must be closed meshes: for a plane, an open
    cylinder or a cube with a missing face the inside test gives scattered
    nodes or none at all, and the support then 'holds' nothing. Returns the
    open-edge count of the part, which is only worth a warning (a hole in the
    part spoils the voxelization along a few columns)."""
    _, inside_worker = _core_modules()
    labels = job.get("labels") or [None] * len(job["descr"])
    part_open = 0
    for (role, _), q, name in zip(job["descr"], job["queries"], labels):
        n = inside_worker.open_edge_count(q["verts"], q["faces"])
        if role == "build":
            part_open = n
        elif n and role in ("bearing", "load"):
            kind = "Support" if role == "bearing" else "Load"
            raise RuntimeError(
                f"{kind} '{name or '?'}' is not a closed mesh ({n} open "
                f"edge(s)): only the volume inside a closed mesh counts. Use "
                f"a closed shape (a cube, or a cylinder with caps) or close "
                f"the holes (Edit Mode: Select > Select All by Trait > "
                f"Non Manifold)")
    return part_open


def _job_grids(job):
    """Grid placements of a job: the single grid of the job, or K shifted
    grids ``(dims, origin)`` covering the part's bounding box."""
    import numpy as np
    g = job["grid"]
    n_samples = max(1, int(job.get("n_samples", 1)))
    if n_samples == 1 or "bbox_min" not in g:
        return [(tuple(g["dims"]), np.asarray(g["origin"], dtype=float))]
    bmin = np.asarray(g["bbox_min"], dtype=float)
    vs = float(g["vsize"])
    ext = np.asarray(g["bbox_max"], dtype=float) - bmin
    dims1 = tuple(int(np.ceil(e / vs - 1e-9)) + 1 for e in ext)  # room for any shift
    return [(dims1, bmin - s * vs) for s in _grid_shifts(n_samples)]


def run_job_steps(job, write_status):
    """Generator: solve a job on its grid(s), yielding after every grid.
    The finished result dict is the generator's return value. Raises
    RuntimeError with a user-facing message if no grid could be solved.

    Why several grids: which voxels count as material depends on where the
    grid falls on the part. With a few voxels across a wall one placement
    can be off by tens of percent in displacement; the median over shifted
    placements is much closer, and the spread shows how much a single number
    can be trusted. The fields shown in the viewport come from the sample
    whose max displacement is closest to the median; the key figures are
    medians with their min-max range.
    """
    import numpy as np

    part_open = _check_meshes(job)
    grids = _job_grids(job)
    K = len(grids)
    vsize = job["grid"]["vsize"]
    results, errors = [], []
    for k, (dims, origin) in enumerate(grids):
        def set_status(_k=k, **kw):
            if kw.get("phase") == "voxel":
                kw["frac"] = (_k + float(kw.get("frac", 0.0))) / K
            kw["sample"], kw["n_samples"] = _k + 1, K
            write_status(**kw)
        try:
            results.append(_solve_on_grid(job, dims, origin, vsize,
                                          set_status))
        except _SampleError as exc:
            errors.append(str(exc))
        yield k + 1, K
    if not results:
        raise RuntimeError(errors[0])

    if K == 1:
        final = results[0]
        final["ensemble"] = None
        final["part_open_edges"] = part_open
        return final
    disp = np.array([r["max_displacement_m"] for r in results])
    rep = int(np.argmin(np.abs(disp - np.median(disp))))
    final = dict(results[rep])

    def spread(key):
        v = [r[key] for r in results if r.get(key) is not None]
        if not v:
            return None
        return (float(np.min(v)), float(np.median(v)), float(np.max(v)))

    # Also with a single grid left: the skipped ones must not go unmentioned.
    ens = {"n": len(results), "n_failed": len(errors),
           "errors": list(dict.fromkeys(errors))}
    for key in ("max_stress_pa", "max_stress_all_pa", "max_displacement_m",
                "min_safety_factor"):
        ens[key] = spread(key)
        if ens[key] is not None:
            final[key] = ens[key][1]           # headline = median
    final["ensemble"] = ens
    final["reliable"] = all(r["reliable"] for r in results)
    final["cg_converged"] = all(r["cg_converged"] for r in results)
    final["cg_iters"] = int(max(r["cg_iters"] for r in results))
    final["part_open_edges"] = part_open
    return final


class InprocClient:
    """Same polling interface as SolverClient, but the job runs inside the
    calling process, one grid per ``poll()``: ('grid', (done, total)) after
    each grid, then ('done', result). Fallback for when the helper subprocess
    cannot be started; the Blender UI is blocked while one grid is being
    solved. Same code, same results."""

    def __init__(self):
        self._gen = None
        self._status = {}
        self._final = None

    def start(self, job):
        self._gen = run_job_steps(job, self._set)
        self._final = None

    def _set(self, **kw):
        self._status = kw

    def poll(self):
        if self._gen is None:
            return ("running", 1.0)
        try:
            return ("grid", next(self._gen))       # (grids done, total)
        except StopIteration as done:
            self._gen = None
            return ("done", done.value)
        except Exception as exc:  # noqa: BLE001
            self._gen = None
            return ("error", str(exc))

    def cancel(self):
        self._gen = None

    def cleanup(self):
        self._gen = None


def _worker_main(job_path, work_dir):
    """Child process: run the job and write status.json / final.pkl."""
    status_path = os.path.join(work_dir, "status.json")

    def write_status(**kw):
        _atomic_write_json(status_path, kw)

    write_status(phase="voxel", frac=0.0)
    with open(job_path, "rb") as fh:
        job = pickle.load(fh)

    gen = run_job_steps(job, write_status)
    try:
        while True:
            next(gen)
    except StopIteration as done:
        final = done.value
    except RuntimeError as exc:
        write_status(phase="error", error=str(exc))
        return
    _atomic_write_pickle(os.path.join(work_dir, "final.pkl"), final)
    write_status(phase="done", frac=1.0)


def _main(argv):
    job_path, work_dir = argv[1], argv[2]
    try:
        _worker_main(job_path, work_dir)
    except Exception as exc:
        import traceback
        try:
            _atomic_write_json(
                os.path.join(work_dir, "status.json"),
                {"phase": "error", "error": f"{exc}\n{traceback.format_exc()}"})
        except Exception:
            pass
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(_main(sys.argv))
