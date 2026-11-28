# SPDX-License-Identifier: GPL-3.0-or-later
"""
Geometric multigrid preconditioner for the voxel FEA.

A matrix-free V-cycle over a hierarchy of 2x-coarser grids with weighted-
Jacobi smoothing, trilinear prolongation/restriction and rediscretized
coarse operators. CG preconditioned by one V-cycle needs a nearly constant
number of iterations regardless of resolution, unlike the Jacobi
preconditioner of ``fea.py``.

The outer PCG always applies the true fine operator for its matvec and
residual, so the solution does not depend on preconditioner quality;
multigrid only changes the iteration count.

Works on the full regular grid index space. Void elements carry zero
stiffness, and grid nodes that touch no solid element are not DOFs, so the
system is exactly the one of ``fea.VoxelFEA``'s Jacobi path. Odd grid
dimensions are coarsened by rounding up; a coarse cell takes the mean
stiffness of the fine cells it covers. The coarsest level is solved
directly. Pure numpy (or CuPy).

``solve`` has a divergence/stagnation guard; when it triggers, the caller
(``fea.VoxelFEA._solve_multigrid``) falls back to Jacobi-PCG.
"""

import time

import numpy as np

from .fea import _hex8_KE, build_edof
from . import backend
from . import compute_plan


def _node_dims(nx, ny, nz):
    return (nx + 1, ny + 1, nz + 1)


def _prolong_axis(c, axis, n_fine, xp):
    """Linear interpolation along one axis: coarse node j sits on fine node
    2j, odd fine nodes take the mean of their two coarse neighbours."""
    c = xp.moveaxis(c, axis, 0)
    out = xp.zeros((n_fine, *c.shape[1:]))
    n_even = (n_fine + 1) // 2
    n_odd = n_fine // 2
    out[0::2] = c[:n_even]
    out[1::2] = 0.5 * (c[:n_odd] + c[1:n_odd + 1])
    return xp.moveaxis(out, 0, axis)


def _restrict_axis(f, axis, n_coarse, xp):
    """Transpose of _prolong_axis."""
    f = xp.moveaxis(f, axis, 0)
    out = xp.zeros((n_coarse, *f.shape[1:]))
    ev = f[0::2]
    out[:ev.shape[0]] += ev
    half = 0.5 * f[1::2]
    m = half.shape[0]
    out[:m] += half
    out[1:m + 1] += half
    return xp.moveaxis(out, 0, axis)


class MGSolver:
    """Multigrid-preconditioned CG on the full voxel grid."""

    # Route level-0 smoothing through DomainGPUMatVecPool.smooth(). Correct, but
    # slower than single-device smoothing in practice, so off by default.
    _TRY_POOLED_SMOOTH = False

    # Coarsest level is solved directly (dense inverse) at or below this
    # many DOFs; the hierarchy is built down to that size.
    COARSE_DIRECT_MAX = 1500

    def __init__(self, nx, ny, nz, fixed_dofs, nu=0.3, xp=None,
                 n_smooth=2, omega=0.5, min_elems=4, max_levels=12,
                 compute_mode="AUTO", cpu_threads=0, verbose=False):
        self.nx, self.ny, self.nz = nx, ny, nz
        self.nelem = nx * ny * nz
        self.ndof = 3 * (nx + 1) * (ny + 1) * (nz + 1)
        self.n_smooth = n_smooth
        self.omega = omega
        self.verbose = verbose
        self._pool = None
        # Always False here: parallel_cpu.CPUMatVecPool has no smooth()
        # method (only apply()/diagonal(), used by _apply_pooled), so there
        # is nothing for _init_pool to enable this for.
        self._pool_smooth_enabled = False

        # Wall-clock accounting, reset at the start of every solve() call and
        # printed at the end when verbose. Plain wall-clock sums (not
        # profiler-grade), but enough to tell whether time is going into the
        # pooled multi-device matvec (_t_pooled) or the un-pooled local
        # V-cycle work that runs on every level (_t_local, covering
        # _apply/_smooth plus _restrict/_prolongate).
        self._t_pooled = 0.0
        self._t_local = 0.0
        self._n_pooled_calls = 0
        self._n_local_calls = 0

        # Same threshold-based plan as fea.VoxelFEA, evaluated on the full
        # (level-0) grid's DOF count. Only level 0 -- the one actually
        # touched every V-cycle smoothing pass -- is ever parallelized;
        # coarser levels are tiny by construction (built by halving until
        # min_elems) so a pool there would be pure overhead.
        self._requested_mode = (compute_mode or "AUTO").upper()
        if xp is not None:
            # Caller pinned an array module explicitly (e.g. tests): honour
            # it and skip the auto plan/pool entirely.
            self.xp = xp
            self.plan = None
        else:
            self.plan = compute_plan.choose(self.ndof, mode=compute_mode,
                                            cpu_threads=cpu_threads,
                                            verbose=verbose)
            # self.xp is CuPy on device 0 (never pooled) for every plan, including
            # multi_gpu/multi_cpu. Only _apply_pooled (the outer CG matvec) goes through
            # the multi-device pool; V-cycle smoothing stays single-device.
            self.xp = self.plan.xp
        xp = self.xp

        KE = _hex8_KE(E=1.0, nu=nu)
        self.KE = xp.asarray(KE)
        self.diagKE = xp.asarray(np.diag(KE))
        self._KE_host = KE

        # Grid hierarchy: each level 2x coarser, odd dimensions rounded up,
        # until the coarsest level is small enough for a direct solve.
        self.levels = []
        dims = [(nx, ny, nz)]
        while len(dims) < max_levels:
            cx, cy, cz = dims[-1]
            if (3 * (cx + 1) * (cy + 1) * (cz + 1) <= self.COARSE_DIRECT_MAX
                    or max(cx, cy, cz) <= 1):
                break
            dims.append(((cx + 1) // 2, (cy + 1) // 2, (cz + 1) // 2))

        for lx, ly, lz in dims:
            edof = xp.asarray(build_edof(lx, ly, lz))
            self.levels.append({
                'dims': (lx, ly, lz),
                'ndof': 3 * (lx + 1) * (ly + 1) * (lz + 1),
                'edof': edof,
                'g': 1.0,            # geometric stiffness scale (filled below)
                'Evec': None,
                'Minv': None,
                'free': None,
            })
        for li, lv in enumerate(self.levels):
            lv['g'] = float(2 ** li)   # 3D element stiffness ~ h = 2^level

        self._build_free(fixed_dofs)

        if self.plan is not None:
            self._init_pool()

    def _init_pool(self):
        """Build the level-0 matvec pool if the plan calls for one, falling
        back one rung if it fails to construct (never lets a broken
        accelerator abort the solve -- see fea.VoxelFEA._init_pool, same
        pattern)."""
        plan = self.plan
        lv0 = self.levels[0]
        edof0_host = backend.asnumpy(lv0['edof'])
        # compute_plan.py can produce plan.kind == "multi_cpu" for large
        # single-shot solves. This only pools the outer CG matvec
        # (parallel_cpu.CPUMatVecPool.apply/diagonal), never V-cycle
        # smoothing -- CPUMatVecPool has no smooth() method to route to. A
        # broken/unavailable pool must never abort the solve, only make it
        # slower.
        if plan.kind == "multi_cpu":
            from . import parallel_cpu
            try:
                self._pool = parallel_cpu.CPUMatVecPool(
                    edof0_host, self._KE_host, lv0['ndof'], plan.n_workers,
                    verbose=self.verbose)
                return
            except Exception as exc:
                if self.verbose:
                    print(f"[VoxelSim FEA] MG: multi-CPU pool unavailable "
                          f"({exc}); using single-process CPU")
                self.plan = compute_plan.ComputePlan(
                    "cpu", np, 1, "CPU (multi-CPU fallback)")
                self.xp = np
        elif plan.kind == "multi_gpu":
            # Domain-decomposed pool first (core/parallel_gpu_domain.py):
            # only every device's own DOF slice is ever transferred, instead
            # of the full vector to every device. Only valid for the full
            # regular grid (level 0 always is), so it always applies here.
            # Falls back to the plain broadcast pool, then single GPU/CPU --
            # a broken/unavailable accelerator must never abort the solve,
            # only make it slower.
            from . import parallel_gpu_domain
            # The min-slab-size guard in DomainGPUMatVecPool only protects
            # the ghost-ring smoother's quality, which is irrelevant while
            # _TRY_POOLED_SMOOTH is False (the pool is only used for the
            # outer CG matvec here). It is also skipped whenever the caller
            # explicitly requested MULTI_GPU (as opposed to AUTO picking
            # it): an explicit choice must actually get multi-GPU, not a
            # silently-substituted single device.
            enforce_min_slab = (self._TRY_POOLED_SMOOTH
                                 and self._requested_mode != "MULTI_GPU")
            try:
                self._pool = parallel_gpu_domain.DomainGPUMatVecPool(
                    edof0_host, self._KE_host, lv0['ndof'], plan.n_workers,
                    dims=lv0['dims'], verbose=self.verbose,
                    enforce_min_slab=enforce_min_slab)
                return
            except Exception as exc:
                if self.verbose:
                    print(f"[VoxelSim FEA] MG: domain-decomposed multi-GPU pool "
                          f"unavailable ({exc}); trying plain multi-GPU pool")
            from . import parallel_gpu
            try:
                self._pool = parallel_gpu.GPUMatVecPool(
                    edof0_host, self._KE_host, lv0['ndof'], plan.n_workers,
                    verbose=self.verbose)
                return
            except Exception as exc:
                if self.verbose:
                    print(f"[VoxelSim FEA] MG: multi-GPU pool unavailable "
                          f"({exc}); using single GPU/CPU")
                self.plan = compute_plan.choose(
                    lv0['ndof'], mode="GPU", verbose=self.verbose)

    def close(self):
        """Release the level-0 matvec pool's workers/devices, if any."""
        if self._pool is not None:
            try:
                self._pool.close()
            except Exception:
                pass
            self._pool = None

    # -- boundary conditions per level --------------------------------------
    def _build_free(self, fixed_dofs):
        """Per-level BC masks ('free_bc'). A coarse node is fixed in a direction if ANY
        fine node in its 3x3x3 neighbourhood is, so a support covering only an odd
        node layer or a small patch does not vanish on the coarse grid. Fixing a bit
        more on the coarse levels only weakens the coarse correction near supports;
        the fine problem is untouched."""
        xp = self.xp
        free0 = np.ones(self.levels[0]['ndof'], dtype=bool)
        fd = np.asarray(fixed_dofs, dtype=np.int64)
        if fd.size:
            free0[fd] = False
        self.levels[0]['free_bc'] = free0
        prev = free0
        for li in range(1, len(self.levels)):
            Lfx, Lfy, Lfz = _node_dims(*self.levels[li - 1]['dims'])
            Lcx, Lcy, Lcz = _node_dims(*self.levels[li]['dims'])
            fixed_f = (~prev).reshape(Lfz, Lfy, Lfx, 3)       # node id x fastest
            fixed_c = np.zeros((Lcz, Lcy, Lcx, 3), dtype=bool)
            jz = np.arange(Lcz)[:, None, None]
            jy = np.arange(Lcy)[None, :, None]
            jx = np.arange(Lcx)[None, None, :]
            for dz in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        iz, iy, ix = 2 * jz + dz, 2 * jy + dy, 2 * jx + dx
                        ok = ((iz >= 0) & (iz < Lfz) & (iy >= 0) & (iy < Lfy)
                              & (ix >= 0) & (ix < Lfx))
                        izc = np.clip(iz, 0, Lfz - 1)
                        iyc = np.clip(iy, 0, Lfy - 1)
                        ixc = np.clip(ix, 0, Lfx - 1)
                        fixed_c |= fixed_f[izc, iyc, ixc] & ok[..., None]
            free = ~fixed_c.reshape(-1)
            self.levels[li]['free_bc'] = free
            prev = free
        for lv in self.levels:
            lv['free'] = xp.asarray(lv['free_bc'])

    # -- density: average down + per-level diagonal -------------------------
    def set_density(self, Evec_full):
        """Per-level stiffness, diagonal, free mask and coarse solve.

        Coarse cell stiffness = mean over the fine cells it covers (cells
        outside the fine grid, from rounding odd dimensions up, are not
        counted). Elements with zero stiffness are skipped in every operator
        application; nodes without any stiffness are not degrees of freedom.
        """
        xp = self.xp
        E = xp.asarray(np.asarray(Evec_full, dtype=float))
        last = len(self.levels) - 1
        for li, lv in enumerate(self.levels):
            lx, ly, lz = lv['dims']
            if li > 0:
                pe = self.levels[li - 1]['Evec']           # finer Evec (z-fastest)
                plx, ply, plz = self.levels[li - 1]['dims']
                pe3 = pe.reshape(plx, ply, plz)
                tot = xp.zeros((2 * lx, 2 * ly, 2 * lz))
                cnt = xp.zeros((2 * lx, 2 * ly, 2 * lz))
                tot[:plx, :ply, :plz] = pe3
                cnt[:plx, :ply, :plz] = 1.0
                E = (tot.reshape(lx, 2, ly, 2, lz, 2).sum(axis=(1, 3, 5))
                     / cnt.reshape(lx, 2, ly, 2, lz, 2).sum(axis=(1, 3, 5))).ravel()
            lv['Evec'] = E
            scaled = E * lv['g']
            act = scaled > 0
            lv['_scaled'] = scaled
            lv['_edof_a'] = lv['edof'][act]
            lv['_scaled_a'] = scaled[act]
            if li == 0 and self._pool is not None:
                # Keep the pool's density in sync (needed by _apply_pooled),
                # but compute the diagonal locally -- it's one O(nelem) call
                # per solve, not per CG/smoothing iteration.
                self._pool.set_density(backend.asnumpy(scaled))
            d = xp.bincount(lv['_edof_a'].ravel(),
                            weights=(lv['_scaled_a'][:, None]
                                     * self.diagKE[None, :]).ravel(),
                            minlength=lv['ndof'])
            lv['free'] = xp.asarray(lv['free_bc']) & (d > 0)
            lv['Minv'] = 1.0 / xp.where(d > 0, d, 1.0)
            if li == 0 and self._pool is not None and hasattr(self._pool, 'set_bc'):
                # Keep the pool's per-device Jacobi weight/free-mask in sync
                # for smooth() (see parallel_gpu_domain.DomainGPUMatVecPool
                # .set_bc/.smooth).
                self._pool.set_bc(backend.asnumpy(lv['Minv']),
                                   backend.asnumpy(lv['free']))
            lv['Kinv'] = None
            if li == last and li > 0:
                lv['Kinv'], lv['free_idx'] = self._coarse_inverse(lv)

    def _coarse_inverse(self, lv):
        """Dense inverse of the coarsest operator on its free DOFs (host
        numpy, moved to xp). Returns (None, None) if the level is too big or
        the matrix is not positive definite; the V-cycle then falls back to
        smoothing on that level."""
        xp = self.xp
        free = backend.asnumpy(lv['free'])
        idx = np.flatnonzero(free)
        n = idx.size
        if n == 0 or n > self.COARSE_DIRECT_MAX:
            return None, None
        edof = backend.asnumpy(lv['_edof_a'])
        sc = backend.asnumpy(lv['_scaled_a'])
        K = np.zeros((lv['ndof'], lv['ndof']))
        rows = np.repeat(edof, 24, axis=1).ravel()
        cols = np.tile(edof, (1, 24)).ravel()
        vals = (sc[:, None] * self._KE_host.ravel()[None, :]).ravel()
        np.add.at(K, (rows, cols), vals)
        Kff = K[np.ix_(idx, idx)]
        try:
            np.linalg.cholesky(Kff)
        except np.linalg.LinAlgError:
            return None, None
        return xp.asarray(np.linalg.inv(Kff)), xp.asarray(idx)

    # -- operators ----------------------------------------------------------
    def _apply(self, li, u):
        """Local (never pooled) matrix-free operator application on level ``li``. Used
        for the V-cycle residuals and by ``_smooth``. Splitting such small calls
        across devices costs more in dispatch/sync than it saves, so only the outer
        CG matvec (``_apply_pooled``) goes through a pool. Time spent here
        accumulates in ``self._t_local``."""
        t0 = time.perf_counter()
        xp = self.xp
        lv = self.levels[li]
        ue = u[lv['_edof_a']]
        ke = (ue @ self.KE.T) * lv['_scaled_a'][:, None]
        Ku = xp.bincount(lv['_edof_a'].ravel(), weights=ke.ravel(),
                         minlength=lv['ndof'])
        out = xp.where(lv['free'], Ku, 0.0)
        self._t_local += time.perf_counter() - t0
        self._n_local_calls += 1
        return out

    def _apply_pooled(self, u):
        """The level-0 operator application as called directly by the
        outer CG loop in solve() (initial residual + Ap) -- ~2x per outer
        CG iteration, not per smoothing pass, so it's the one call site
        with enough compute per call to be worth splitting across a
        multi-GPU/multi-CPU pool when the compute plan calls for one.

        Wall-clock time spent here accumulates into self._t_pooled -- see
        _apply's docstring."""
        t0 = time.perf_counter()
        lv = self.levels[0]
        xp = self.xp
        if self._pool is not None:
            Ku = xp.asarray(self._pool.apply(backend.asnumpy(u)))
        else:
            ue = u[lv['_edof_a']]
            ke = (ue @ self.KE.T) * lv['_scaled_a'][:, None]
            Ku = xp.bincount(lv['_edof_a'].ravel(), weights=ke.ravel(),
                             minlength=lv['ndof'])
        out = xp.where(lv['free'], Ku, 0.0)
        self._t_pooled += time.perf_counter() - t0
        self._n_pooled_calls += 1
        return out

    def _smooth(self, li, u, b, iters):
        """Weighted-Jacobi smoothing, ``iters`` sweeps. Level 0 can be routed to a
        domain pool's ``smooth()`` when enabled (see the gates below); this is off
        by default because per-call dispatch overhead outweighs the gain."""
        xp = self.xp
        lv = self.levels[li]
        free = lv['free']
        Minv = lv['Minv']
        w = self.omega
        # Two independent gates: _TRY_POOLED_SMOOTH (class level, GPU only) and
        # _pool_smooth_enabled (instance level, CPU only). Kept separate so enabling
        # one backend never re-enables the other.
        pooled_smooth_ok = (
            (self._TRY_POOLED_SMOOTH and getattr(self.plan, "kind", None) == "multi_gpu")
            or self._pool_smooth_enabled)
        if (pooled_smooth_ok and li == 0 and self._pool is not None
                and hasattr(self._pool, 'smooth')):
            t0 = time.perf_counter()
            u_host = self._pool.smooth(backend.asnumpy(u), backend.asnumpy(b),
                                        iters, w)
            u = xp.asarray(u_host)
            self._t_pooled += time.perf_counter() - t0
            self._n_pooled_calls += 1
            return u
        for _ in range(iters):
            r = b - self._apply(li, u)
            u = u + w * xp.where(free, Minv * r, 0.0)
        return u

    # Transfer operators: trilinear interpolation, applied as three 1D
    # passes on the (z, y, x, component) node array -- much cheaper than a
    # gather over 8 coarse nodes per fine node.
    def _restrict(self, li, r_fine):
        # R = P^T : scatter fine residual to coarse nodes.
        xp = self.xp
        Lfx, Lfy, Lfz = _node_dims(*self.levels[li]['dims'])
        Lcx, Lcy, Lcz = _node_dims(*self.levels[li + 1]['dims'])
        r = r_fine.reshape(Lfz, Lfy, Lfx, 3)
        r = _restrict_axis(r, 2, Lcx, xp)
        r = _restrict_axis(r, 1, Lcy, xp)
        r = _restrict_axis(r, 0, Lcz, xp)
        return xp.where(self.levels[li + 1]['free'], r.reshape(-1), 0.0)

    def _prolongate(self, li, e_coarse):
        xp = self.xp
        Lfx, Lfy, Lfz = _node_dims(*self.levels[li]['dims'])
        Lcx, Lcy, Lcz = _node_dims(*self.levels[li + 1]['dims'])
        e = e_coarse.reshape(Lcz, Lcy, Lcx, 3)
        e = _prolong_axis(e, 0, Lfz, xp)
        e = _prolong_axis(e, 1, Lfy, xp)
        e = _prolong_axis(e, 2, Lfx, xp)
        return xp.where(self.levels[li]['free'], e.reshape(-1), 0.0)

    def _vcycle(self, li, b):
        xp = self.xp
        if li == len(self.levels) - 1:
            lv = self.levels[li]
            if lv.get('Kinv') is not None:                     # direct solve
                u = xp.zeros_like(b)
                fi = lv['free_idx']
                u[fi] = lv['Kinv'] @ b[fi]
                return u
            return self._smooth(li, xp.zeros_like(b), b, 30)   # coarse "solve"
        u = self._smooth(li, xp.zeros_like(b), b, self.n_smooth)
        r = b - self._apply(li, u)
        rc = self._restrict(li, r)
        ec = self._vcycle(li + 1, rc)
        u = u + self._prolongate(li, ec)
        u = self._smooth(li, u, b, self.n_smooth)
        return u

    # -- public solve -------------------------------------------------------
    def solve(self, Evec_full, f, tol=1e-4, max_cg=None, x0=None,
             progress_cb=None):
        """progress_cb : optional ``callback(iteration, resid_ratio, tol)``,
        invoked after every CG iteration -- same contract as
        fea.VoxelFEA.solve()'s progress_cb, so a caller (core/solve_worker.py)
        can stream/plot convergence the same way regardless of which
        preconditioner ended up solving the problem.

        self.resid_history collects every iteration's resid_ratio (plain
        Python floats), mirroring VoxelFEA.solve() so a caller can render a
        full convergence plot after the fact even without progress_cb.
        """
        xp = self.xp
        self.resid_history = []
        t_solve0 = time.perf_counter()
        self._t_pooled = 0.0
        self._t_local = 0.0
        self._n_pooled_calls = 0
        self._n_local_calls = 0
        self.set_density(Evec_full)
        free = self.levels[0]['free']
        f = xp.asarray(np.asarray(f, dtype=float))
        f = xp.where(free, f, 0.0)

        if x0 is None:
            u = xp.zeros(self.ndof)
            r = f.copy()
        else:
            u = xp.where(free, xp.asarray(np.asarray(x0, dtype=float)), 0.0)
            r = f - self._apply_pooled(u)
        r = xp.where(free, r, 0.0)

        fnorm = float(xp.linalg.norm(f))
        if fnorm == 0.0:
            return np.zeros(self.ndof)
        z = self._vcycle(0, r)
        p = z.copy()
        rz = float(r @ z)
        # Default cap of 1000 is deliberately generous so a genuinely-
        # converging-but-slower solve finishes with a right answer instead
        # of bailing early; real divergence/stagnation is caught by the
        # guard below.
        max_cg = max_cg or 1000
        self.last_iters = 0
        self.last_converged = False
        self.last_resid_ratio = float("nan")
        # Divergence/stagnation guard. The PCG residual norm is not monotone and can
        # rise several-fold before dropping fast, so a rise alone is not an error.
        # Raise only on a non-finite or exploding residual, a non-SPD preconditioner
        # (r.z < 0), or no new best residual for _STALL_ITERS iterations.
        _best_resid = float("inf")
        _best_it = 0
        _BLOWUP = 1e4
        _STALL_ITERS = 150
        for it in range(max_cg):
            Ap = self._apply_pooled(p)
            pAp = float(p @ Ap)
            if pAp == 0.0:
                # p@Ap == 0: the search direction carries no more energy, so for an SPD
                # system CG is at numerical convergence. Stop instead of dividing by zero.
                self.last_converged = (self.last_resid_ratio < tol)
                break
            alpha = rz / pAp
            u = u + alpha * p
            r = r - alpha * Ap
            self.last_iters = it + 1
            self.last_resid_ratio = float(xp.linalg.norm(r)) / fnorm
            self.resid_history.append(self.last_resid_ratio)
            if progress_cb is not None:
                progress_cb(self.last_iters, self.last_resid_ratio, tol)
            if self.last_resid_ratio < tol:
                self.last_converged = True
                break
            if self.last_resid_ratio < 0.99 * _best_resid:
                _best_resid, _best_it = self.last_resid_ratio, self.last_iters
            if (not np.isfinite(self.last_resid_ratio)
                    or self.last_resid_ratio > _BLOWUP * max(_best_resid, 1.0)
                    or self.last_iters - _best_it > _STALL_ITERS):
                raise RuntimeError(
                    f"MG-PCG diverged/stagnated at iter {self.last_iters} "
                    f"(resid ratio {self.last_resid_ratio:.3e}, best "
                    f"{_best_resid:.3e} at iter {_best_it})")
            z = self._vcycle(0, r)
            rz_new = float(r @ z)
            if rz_new < 0.0:
                raise RuntimeError(
                    f"MG preconditioner not positive definite at iter "
                    f"{self.last_iters} (r.z = {rz_new:.3e})")
            if rz == 0.0:
                # r@z == 0: the preconditioned residual vanished. Restart the search
                # direction from z (a valid PCG restart) instead of dividing by zero.
                p = z.copy()
            else:
                p = z + (rz_new / rz) * p
            rz = rz_new
        u = xp.where(free, u, 0.0)
        if not self.last_converged:
            # Hitting max_cg without converging means the preconditioner is not helping
            # for this problem or, with a pooled plan, the pooled matvec disagrees with
            # the local operator. Always printed: the caller uses the result either way.
            print(f"[VoxelSim FEA] WARNING: MG-PCG did not converge in "
                  f"{max_cg} iterations (tol={tol:g}, final residual ratio="
                  f"{self.last_resid_ratio:.3e}, plan="
                  f"{self.plan.label if self.plan is not None else 'pinned xp'}"
                  f"). Returned displacement may be inaccurate; if this is "
                  f"reproducible for a size/mode that used to converge, "
                  f"suspect the pooled matvec (parallel_gpu_domain.py / "
                  f"parallel_gpu.py / parallel_cpu.py) rather than the "
                  f"multigrid math itself.")
        if self.verbose:
            t_total = time.perf_counter() - t_solve0
            t_other = t_total - self._t_pooled - self._t_local
            pool_label = (self._pool.__class__.__name__
                          if self._pool is not None else "none (local only)")
            print(f"[VoxelSim FEA] MG solve: {self.last_iters} CG iters "
                  f"(converged={self.last_converged}), "
                  f"total={t_total * 1e3:.1f}ms | "
                  f"pooled={self._t_pooled * 1e3:.1f}ms "
                  f"({self._n_pooled_calls} calls via {pool_label}) | "
                  f"local={self._t_local * 1e3:.1f}ms "
                  f"({self._n_local_calls} calls, _apply/_smooth across all "
                  f"levels) | other (CG vector ops, restrict/prolongate, "
                  f"set_density)={t_other * 1e3:.1f}ms")
        return u if xp is np else xp.asnumpy(u)
