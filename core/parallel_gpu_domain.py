# SPDX-License-Identifier: GPL-3.0-or-later
"""
Domain-decomposed multi-GPU matvec pool for the multigrid solver's level-0
operator (GPU edition only).

An alternative to ``parallel_gpu.GPUMatVecPool`` that avoids broadcasting the
full vector: ``multigrid.MGSolver`` constructs it when a multi-GPU plan is
selected. ``fea.VoxelFEA`` keeps using ``GPUMatVecPool``, because its
active-element subset has no clean spatial slabs.

Design
------
Nodes are numbered with ``ix`` fastest and ``iz`` slowest, so a contiguous
range of ``iz`` (a z-slab of the regular grid) is a contiguous range of DOF
ids. The elements are split into ``n_devices`` contiguous z-slabs. Slab k
owns the elements with ``iz in [a_k, b_k)`` and touches only the node planes
``[a_k, b_k]``, a DOF range one plane wider than its elements.

``apply(p)`` slices ``p`` to the device's DOF range, copies only that slice
to the device, computes the local gather/matmul/scatter with a rebased edof,
copies the local partial back and adds it into the host result. The node
plane shared by two slabs receives a partial from both neighbours, which
reproduces a whole-grid bincount. ``diagonal()`` works the same way. Total
host<->device traffic is O(ndof) instead of O(n_devices * ndof). Devices do
not talk to each other; everything is routed through the host.

Streams and pinned memory
-------------------------
Each device has a non-blocking stream and pinned host buffers, allocated
once. Copies and kernels are queued on the device's stream and all streams
are synchronized once, so the transfers of one device overlap the compute of
another. ``set_density()`` writes on the same stream as ``apply()`` and
``diagonal()``; CUDA's in-order execution within a stream guarantees that
they see the new density.

Smoother
--------
``smooth()`` runs weighted-Jacobi sweeps per device on a ghost-extended slab
(one extra element layer from each neighbour, overlapping Schwarz). Ghost
values are frozen during the sweeps; this only affects preconditioner
quality, never the solution (see the ``multigrid`` module docstring). It is
off by default (``MGSolver._TRY_POOLED_SMOOTH``).

Enable "Verbose solver log" to see the slab sizes.
"""

import numpy as np


def _element_iz(nx, ny, nz):
    """iz for every element in build_edof's flat order (ix slowest, iz
    fastest -- see fea.build_edof's meshgrid(..., indexing='ij').ravel())."""
    e = np.arange(nx * ny * nz)
    return e % nz


class DomainGPUMatVecPool:
    """Domain-decomposed (z-slab) multi-GPU matvec pool for a FULL regular
    voxel grid's level-0 operator. See module docstring for the design."""

    def __init__(self, edof, KE, ndof, n_devices, dims, verbose=False,
                 enforce_min_slab=True):
        import cupy as cp
        self._cp = cp

        nx, ny, nz = dims
        edof = np.ascontiguousarray(edof, dtype=np.int64)
        KE = np.ascontiguousarray(KE, dtype=np.float64)
        nelem = edof.shape[0]
        if nelem != nx * ny * nz:
            raise ValueError(
                "DomainGPUMatVecPool requires the FULL regular grid's edof "
                f"(got nelem={nelem}, expected {nx * ny * nz} from "
                f"dims={dims}) -- not usable for an active-element subset")

        n_devices = max(1, int(n_devices))
        bounds = np.linspace(0, nz, n_devices + 1).astype(np.int64)
        slabs = [(int(bounds[i]), int(bounds[i + 1]))
                 for i in range(n_devices) if bounds[i + 1] > bounds[i]]
        if len(slabs) < 2:
            raise ValueError(
                "DomainGPUMatVecPool needs at least 2 non-empty z-slabs "
                f"(got nz={nz}, n_devices={n_devices})")

        # A slab thinner than smooth()'s one-element ghost overlap makes the
        # ghost-ring smoother converge poorly, so refuse to build the pool; the
        # caller (multigrid.py's _init_pool) then falls back to the plain multi-GPU
        # pool or a single GPU. The threshold matches MGSolver's min_elems default.
        #
        # enforce_min_slab=False skips the check. It only protects the smoother, so
        # it is skipped while pooled smoothing is off and whenever MULTI_GPU was
        # requested explicitly: an explicit choice must actually get multi-GPU.
        MIN_SLAB_ELEMS_FOR_SMOOTHER = 4
        min_slab = min(b - a for a, b in slabs)
        if enforce_min_slab and min_slab < MIN_SLAB_ELEMS_FOR_SMOOTHER:
            raise ValueError(
                f"DomainGPUMatVecPool: smallest z-slab has only {min_slab} "
                f"element(s) (nz={nz}, n_devices={n_devices}) -- too thin "
                f"relative to smooth()'s 1-element ghost overlap to be a "
                f"useful preconditioner; falling back")

        iz = _element_iz(nx, ny, nz)
        plane_nodes = (nx + 1) * (ny + 1)
        dof_per_plane = 3 * plane_nodes

        self.ndof = int(ndof)
        self.n_devices = len(slabs)
        self.verbose = verbose
        self._closed = False
        self.device_ids = list(range(len(slabs)))
        self.slabs = slabs

        self._dof_lo = []
        self._dof_hi = []
        self._local_ndof = []
        self._masks = []           # per-device element mask into the ORIGINAL
                                    # (global) element order, for set_density
        self._edof_dev = []
        self._KE_dev = []
        self._evec_dev = []
        self._diagKE_dev = []
        self._streams = []         # one non-blocking stream per device
        self._p_dev = []           # preallocated device buffer for the
                                    # gathered p-slice (reused every call)
        self._p_pinned_mem = []    # kept alive: PinnedMemory objects
        self._p_pinned = []        # numpy views onto them (H2D source)
        self._out_pinned_mem = []
        self._out_pinned = []      # numpy views onto pinned buffers (D2H dest)

        # -- smooth()-only state: a ghost-extended element/dof range per device, one
        # element layer wider than (dof_lo, dof_hi) on each internal side.
        # apply()/diagonal() cannot reuse the plain z-slab partition here: their
        # merge of partial matvecs at the shared plane is right for a bincount but
        # wrong for a multi-sweep Jacobi smoother (the local matvec would carry only
        # half the true stiffness at that plane). Filled in the second loop below.
        self._sm_edof_dev = []
        self._sm_evec_dev = []      # set by set_density(), ghost-extended
        self._sm_masks = []         # per-device GLOBAL element mask for the
                                    # ghost-extended element set (own + one
                                    # neighbour layer each side), for
                                    # set_density's gather
        self._sm_minv_dev = []      # length sm_local_ndof; zero OUTSIDE the
                                    # owned (dof_lo,dof_hi) sub-range so the
                                    # Jacobi update never touches ghost DOFs
        self._sm_free_dev = []      # same shape/zero-outside-owned pattern
        self._sm_dof_lo = []
        self._sm_dof_hi = []
        self._sm_local_ndof = []
        self._u_sm_dev = []         # preallocated device buffer, sm-sized
        self._b_sm_dev = []
        self._u_sm_pinned_mem = []
        self._u_sm_pinned = []
        self._b_sm_pinned_mem = []
        self._b_sm_pinned = []

        for dev_id, (a, b) in enumerate(slabs):
            mask = (iz >= a) & (iz < b)
            edof_local_global = edof[mask]              # (n_local_elem, 24)
            lo = a * dof_per_plane
            hi = (b + 1) * dof_per_plane
            edof_local = edof_local_global - lo          # rebase to [0, hi-lo)
            local_ndof = hi - lo

            with cp.cuda.Device(dev_id):
                stream = cp.cuda.Stream(non_blocking=True)
                edof_d = cp.asarray(edof_local)
                ke_d = cp.asarray(KE)
                self._edof_dev.append(edof_d)
                self._KE_dev.append(ke_d)
                self._diagKE_dev.append(cp.diag(ke_d))
                self._evec_dev.append(
                    cp.zeros(edof_local.shape[0], dtype=cp.float64))
                self._p_dev.append(cp.empty(local_ndof, dtype=cp.float64))

                p_pin_mem = cp.cuda.alloc_pinned_memory(local_ndof * 8)
                p_pin = np.frombuffer(p_pin_mem, dtype=np.float64,
                                      count=local_ndof)
                out_pin_mem = cp.cuda.alloc_pinned_memory(local_ndof * 8)
                out_pin = np.frombuffer(out_pin_mem, dtype=np.float64,
                                        count=local_ndof)

            self._streams.append(stream)
            self._p_pinned_mem.append(p_pin_mem)
            self._p_pinned.append(p_pin)
            self._out_pinned_mem.append(out_pin_mem)
            self._out_pinned.append(out_pin)
            self._masks.append(mask)
            self._dof_lo.append(int(lo))
            self._dof_hi.append(int(hi))
            self._local_ndof.append(int(local_ndof))

        # -- second pass: smooth()'s ghost-extended (overlapping Schwarz) range per
        # device. Device k's element range [a_k, b_k) gains a read-only ghost row at
        # iz = a_k - 1 (if k > 0) and at iz = b_k (if k is not last): the
        # neighbours' elements that touch k's boundary node planes. The extended
        # range is the contiguous slab [a_k - 1, b_k + 1) clipped to [0, nz).
        self._sm_owned_off = []
        for dev_id, (a, b) in enumerate(slabs):
            sm_elem_lo = a - 1 if dev_id > 0 else a
            sm_elem_hi = b + 1 if dev_id < len(slabs) - 1 else b
            sm_mask = (iz >= sm_elem_lo) & (iz < sm_elem_hi)
            sm_edof_local_global = edof[sm_mask]
            sm_lo = sm_elem_lo * dof_per_plane
            sm_hi = (sm_elem_hi + 1) * dof_per_plane
            sm_edof_local = sm_edof_local_global - sm_lo
            sm_local_ndof = sm_hi - sm_lo

            own_lo, own_hi = self._dof_lo[dev_id], self._dof_hi[dev_id]
            # Where the (dof_lo, dof_hi) owned range sits inside the wider
            # ghost buffer -- e.g. own_off:own_off+local_ndof.
            own_off = own_lo - sm_lo

            with cp.cuda.Device(dev_id):
                sm_edof_d = cp.asarray(sm_edof_local)
                self._sm_edof_dev.append(sm_edof_d)
                self._sm_evec_dev.append(
                    cp.zeros(sm_edof_local.shape[0], dtype=cp.float64))
                self._sm_minv_dev.append(
                    cp.zeros(sm_local_ndof, dtype=cp.float64))
                self._sm_free_dev.append(
                    cp.zeros(sm_local_ndof, dtype=cp.bool_))
                self._u_sm_dev.append(cp.empty(sm_local_ndof, dtype=cp.float64))
                self._b_sm_dev.append(cp.empty(sm_local_ndof, dtype=cp.float64))

                u_pin_mem = cp.cuda.alloc_pinned_memory(sm_local_ndof * 8)
                u_pin = np.frombuffer(u_pin_mem, dtype=np.float64,
                                      count=sm_local_ndof)
                b_pin_mem = cp.cuda.alloc_pinned_memory(sm_local_ndof * 8)
                b_pin = np.frombuffer(b_pin_mem, dtype=np.float64,
                                      count=sm_local_ndof)

            self._u_sm_pinned_mem.append(u_pin_mem)
            self._u_sm_pinned.append(u_pin)
            self._b_sm_pinned_mem.append(b_pin_mem)
            self._b_sm_pinned.append(b_pin)
            self._sm_masks.append(sm_mask)
            self._sm_dof_lo.append(int(sm_lo))
            self._sm_dof_hi.append(int(sm_hi))
            self._sm_local_ndof.append(int(sm_local_ndof))
            # Where inside the sm buffer the true owned (dof_lo, dof_hi)
            # range starts, so set_bc() can write minv/free only there
            # (leaving the ghost region at its zero/False default, which
            # naturally freezes it -- see smooth()'s docstring).
            self._sm_owned_off.append(int(own_off))

        # Exclusive ownership ranges for smooth()'s output merge: every device keeps
        # its bottom shared plane (dof_lo) and cedes its top one to the next device.
        # Both neighbours compute the shared plane identically, so the choice does
        # not affect the result.
        own_lo = list(self._dof_lo)
        own_hi = list(self._dof_hi)
        for k in range(len(own_hi) - 1):
            own_hi[k] -= dof_per_plane
        self._own_lo = own_lo
        self._own_hi = own_hi

        if verbose:
            sizes = ", ".join(str(hi - lo) for lo, hi in
                               zip(self._dof_lo, self._dof_hi))
            print(f"[VoxelSim FEA] DomainGPUMatVecPool: {self.n_devices} CUDA "
                  f"devices, z-slabs {slabs}, local DOF sizes [{sizes}] "
                  f"(full ndof={self.ndof}) -- total transfer per apply() "
                  f"is O(ndof) once, not O(n_devices*ndof)")

    def set_density(self, evec):
        """evec: (nelem,) per-element scale, in build_edof's element order
        (same order the caller built ``edof`` from -- not remapped here).

        Issued on each device's OWN stream (not the default stream) so that
        CUDA's in-order-per-stream guarantee, not incidental timing, is what
        makes the next apply()/diagonal() on that device see this write --
        see the module docstring's "Correctness of the ordering" section.
        """
        cp = self._cp
        evec = np.asarray(evec, dtype=np.float64).ravel()
        for dev_id in self.device_ids:
            mask = self._masks[dev_id]
            sm_mask = self._sm_masks[dev_id]
            stream = self._streams[dev_id]
            with cp.cuda.Device(dev_id):
                self._evec_dev[dev_id].set(
                    np.ascontiguousarray(evec[mask]), stream=stream)
                # Ghost-extended copy for smooth(): same source array, wider element mask
                # (own elements plus one neighbour layer on each side).
                self._sm_evec_dev[dev_id].set(
                    np.ascontiguousarray(evec[sm_mask]), stream=stream)

    def set_bc(self, minv_full, free_full):
        """Push the level-0 inverse diagonal (``minv_full``) and free-DOF mask
        (``free_full``) needed by ``smooth()``; both have length ``ndof`` in the
        global DOF order. ``minv_full`` depends on the density, so call this right
        after ``MGSolver.set_density`` recomputes it.

        Only the owned (dof_lo, dof_hi) sub-range of each device's ghost buffer is
        written. The ghost region keeps its default (minv=0, free=False), so the
        Jacobi update leaves it unchanged: ghost DOFs are read-only boundary data."""
        cp = self._cp
        minv_full = np.asarray(minv_full, dtype=np.float64).ravel()
        free_full = np.asarray(free_full, dtype=bool).ravel()
        for dev_id in self.device_ids:
            lo, hi = self._dof_lo[dev_id], self._dof_hi[dev_id]
            local_ndof = hi - lo
            off = self._sm_owned_off[dev_id]
            stream = self._streams[dev_id]
            with cp.cuda.Device(dev_id):
                self._sm_minv_dev[dev_id][off:off + local_ndof].set(
                    np.ascontiguousarray(minv_full[lo:hi]), stream=stream)
                self._sm_free_dev[dev_id][off:off + local_ndof].set(
                    np.ascontiguousarray(free_full[lo:hi]), stream=stream)

    def smooth(self, u, b, iters, omega):
        """Run ``iters`` weighted-Jacobi sweeps for the level-0 operator on every GPU
        concurrently, with no host round trip between sweeps.

        Each device's element set is its slab plus a read-only ghost copy of the
        adjacent element row of each neighbour (refreshed by ``set_density``), so the
        local bincount is exact at the device's own boundary planes (overlapping
        Schwarz decomposition). Ghost DOF values are frozen for the whole sweep
        sequence (``set_bc`` leaves ``minv``/``free`` at 0/False there); stale
        boundary data only affects the iteration count, never the solution.
        Exchanging ghost values every sweep would cost a host round trip per sweep.

        After the sweeps each device's owned (dof_lo, dof_hi) range is copied back by
        non-overlapping slice assignment; both neighbours compute the shared plane
        identically, so which copy is kept does not matter."""
        cp = self._cp
        u_host = np.asarray(u, dtype=np.float64)
        b_host = np.asarray(b, dtype=np.float64)
        out = np.zeros(self.ndof, dtype=np.float64)

        for dev_id in self.device_ids:
            lo = self._sm_dof_lo[dev_id]
            sm_local_ndof = self._sm_local_ndof[dev_id]
            own_lo_ap, own_hi_ap = self._dof_lo[dev_id], self._dof_hi[dev_id]
            local_ndof = own_hi_ap - own_lo_ap
            off = self._sm_owned_off[dev_id]
            edof_d = self._sm_edof_dev[dev_id]
            ke_d = self._KE_dev[dev_id]
            evec_d = self._sm_evec_dev[dev_id]
            minv_d = self._sm_minv_dev[dev_id]
            free_d = self._sm_free_dev[dev_id]
            stream = self._streams[dev_id]
            u_pin = self._u_sm_pinned[dev_id]
            b_pin = self._b_sm_pinned[dev_id]
            out_pin = self._out_pinned[dev_id]     # sized local_ndof, reused
            with cp.cuda.Device(dev_id), stream:
                u_pin[:] = u_host[lo:lo + sm_local_ndof]
                b_pin[:] = b_host[lo:lo + sm_local_ndof]
                u_d = self._u_sm_dev[dev_id]
                b_d = self._b_sm_dev[dev_id]
                u_d.set(u_pin, stream=stream)
                b_d.set(b_pin, stream=stream)
                for _ in range(int(iters)):
                    ue = u_d[edof_d]
                    contrib = (ue @ ke_d.T) * evec_d[:, None]
                    Ku_d = cp.bincount(edof_d.ravel(), weights=contrib.ravel(),
                                        minlength=sm_local_ndof)
                    r_d = b_d - Ku_d
                    # free_d/minv_d are 0/False outside [off, off+local_ndof)
                    # (the true owned range) -- the ghost region's update
                    # term is always exactly zero, freezing it in place.
                    u_d = u_d + omega * cp.where(free_d, minv_d * r_d, 0.0)
                # Only the OWNED sub-range needs to come back -- ghost DOFs
                # were never updated and the neighbour will return its own
                # (now-exact) copy of any plane it owns.
                u_d[off:off + local_ndof].get(stream=stream, out=out_pin)
            # No synchronize here: same dispatch-all-then-sync-once pattern
            # as apply()/diagonal(), now amortized over `iters` sweeps
            # instead of just one matvec.

        for stream in self._streams:
            stream.synchronize()
        for dev_id in self.device_ids:
            own_lo_ap = self._dof_lo[dev_id]
            own_lo, own_hi = self._own_lo[dev_id], self._own_hi[dev_id]
            # Non-overlapping ownership write (see __init__/docstring above),
            # not the '+=' partial-sum merge apply()/diagonal() use.
            out[own_lo:own_hi] = self._out_pinned[dev_id][
                own_lo - own_lo_ap:own_hi - own_lo_ap]
        return out

    def apply(self, p):
        """Return K @ p (full ndof-length result), transferring only each device's own
        DOF slice. Every device's H2D copy, kernels and D2H copy are queued on its
        own stream and all streams are synchronized once at the end.

        The compute must run inside ``with stream:`` (``cp.cuda.Device`` only selects
        the device, not the stream); otherwise the kernels would use the default
        stream and race with the copies on the device's own stream."""
        cp = self._cp
        p_host = np.asarray(p, dtype=np.float64)
        out = np.zeros(self.ndof, dtype=np.float64)

        for dev_id in self.device_ids:
            lo, hi = self._dof_lo[dev_id], self._dof_hi[dev_id]
            local_ndof = self._local_ndof[dev_id]
            edof_d = self._edof_dev[dev_id]
            ke_d = self._KE_dev[dev_id]
            evec_d = self._evec_dev[dev_id]
            p_d = self._p_dev[dev_id]
            stream = self._streams[dev_id]
            p_pin = self._p_pinned[dev_id]
            out_pin = self._out_pinned[dev_id]
            with cp.cuda.Device(dev_id), stream:
                p_pin[:] = p_host[lo:hi]              # host->host, cheap
                p_d.set(p_pin, stream=stream)          # async H2D (pinned)
                ue = p_d[edof_d]
                contrib = (ue @ ke_d.T) * evec_d[:, None]
                part = cp.bincount(edof_d.ravel(), weights=contrib.ravel(),
                                    minlength=local_ndof)
                part.get(stream=stream, out=out_pin)   # async D2H (pinned)
            # No synchronize here: move on to the next device immediately so
            # its H2D/kernels can be dispatched (and overlap on the GPU
            # side) while this device is still mid-flight.

        for stream in self._streams:
            stream.synchronize()
        for dev_id in self.device_ids:
            lo, hi = self._dof_lo[dev_id], self._dof_hi[dev_id]
            out[lo:hi] += self._out_pinned[dev_id]
        return out

    def diagonal(self):
        """Return the (unclamped) diagonal contribution vector; same dispatch pattern
        as ``apply()``."""
        cp = self._cp
        out = np.zeros(self.ndof, dtype=np.float64)

        for dev_id in self.device_ids:
            lo, hi = self._dof_lo[dev_id], self._dof_hi[dev_id]
            local_ndof = self._local_ndof[dev_id]
            edof_d = self._edof_dev[dev_id]
            diagKE_d = self._diagKE_dev[dev_id]
            evec_d = self._evec_dev[dev_id]
            stream = self._streams[dev_id]
            out_pin = self._out_pinned[dev_id]
            with cp.cuda.Device(dev_id), stream:
                contrib = evec_d[:, None] * diagKE_d[None, :]
                part = cp.bincount(edof_d.ravel(), weights=contrib.ravel(),
                                    minlength=local_ndof)
                part.get(stream=stream, out=out_pin)

        for stream in self._streams:
            stream.synchronize()
        for dev_id in self.device_ids:
            lo, hi = self._dof_lo[dev_id], self._dof_hi[dev_id]
            out[lo:hi] += self._out_pinned[dev_id]
        return out

    def close(self):
        # Device arrays and pinned host buffers are released when this pool
        # (and its attribute references to them) is garbage collected;
        # there is no persistent OS-level resource (no separate processes),
        # same as parallel_gpu.GPUMatVecPool.
        self._closed = True
