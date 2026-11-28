# SPDX-License-Identifier: GPL-3.0-or-later
"""
Multi-GPU matvec for the matrix-free FEA (GPU edition only).

Mirrors ``parallel_cpu.CPUMatVecPool``: the element list is split into
contiguous chunks, one per CUDA device; each device computes a partial output
vector (gather -> 24x24 matmul -> density scale -> scatter-add) and the
partials are summed on the host. Because the scatter-add only writes by
index, the sum equals a single bincount over all elements up to
floating-point summation order.

Unlike the CPU pool this uses one process: CuPy drives several devices
through ``cp.cuda.Device(i)`` contexts. Each ``apply()`` broadcasts ``p`` to
every device via the host, computes the partials and copies them back.
Peer-to-peer transfers are not used, since enabling them can fail on some
topologies; host staging always works.

Multi-GPU is opt-in. It transfers full-length vectors on every call, so it is
usually not faster than a single GPU; AUTO only selects it above
``compute_plan.MULTI_GPU_DOF``. Enable "Verbose solver log" to see device
counts and timings.
"""

import numpy as np


class GPUMatVecPool:
    """Element-partitioned matrix-free matvec across CUDA devices."""

    def __init__(self, edof, KE, ndof, n_devices, verbose=False):
        import cupy as cp
        self._cp = cp

        edof = np.ascontiguousarray(edof, dtype=np.int64)
        KE = np.ascontiguousarray(KE, dtype=np.float64)
        nelem = edof.shape[0]
        n_devices = max(1, int(n_devices))
        bounds = np.linspace(0, nelem, n_devices + 1).astype(np.int64)
        chunks = [(int(bounds[i]), int(bounds[i + 1]))
                  for i in range(n_devices) if bounds[i + 1] > bounds[i]]
        if len(chunks) < 2:
            raise ValueError(
                "GPUMatVecPool needs at least 2 non-empty element chunks "
                f"(got nelem={nelem}, n_devices={n_devices})")

        self.ndof = int(ndof)
        self.verbose = verbose
        self.device_ids = list(range(len(chunks)))
        self._edof_dev = []
        self._KE_dev = []
        self._evec_dev = []
        self._diagKE_dev = []
        self._p_dev = []          # preallocated per-device copy of p (reused)

        for dev_id, (a, b) in zip(self.device_ids, chunks):
            with cp.cuda.Device(dev_id):
                self._edof_dev.append(cp.asarray(edof[a:b]))
                ke = cp.asarray(KE)
                self._KE_dev.append(ke)
                self._diagKE_dev.append(cp.diag(ke))
                self._evec_dev.append(cp.zeros(b - a, dtype=cp.float64))
                # Full-length (ndof) since each device gathers via its own
                # edof slice, which indexes into the whole p vector.
                self._p_dev.append(cp.empty(self.ndof, dtype=cp.float64))

        if verbose:
            print(f"[VoxelSim FEA] GPUMatVecPool: {len(chunks)} CUDA devices "
                  f"{self.device_ids} over {nelem} elements ({self.ndof} DOF) "
                  f"-- host-staged transfers (no P2P)")

    def set_density(self, evec):
        cp = self._cp
        evec = np.asarray(evec, dtype=np.float64).ravel()
        pos = 0
        for dev_id, buf in zip(self.device_ids, self._evec_dev):
            n = buf.shape[0]
            with cp.cuda.Device(dev_id):
                buf[:] = cp.asarray(evec[pos:pos + n])
            pos += n

    def _reduce(self, per_device_partials):
        # Each partial is a device array of length ndof, still resident on
        # its own device; bring each to host and sum there.
        out = None
        for part in per_device_partials:
            host = self._cp.asnumpy(part)
            out = host if out is None else out + host
        return out

    def apply(self, p):
        cp = self._cp
        p_host = np.ascontiguousarray(np.asarray(p, dtype=np.float64))
        partials = []
        for dev_id, edof_d, ke_d, evec_d, p_d in zip(
                self.device_ids, self._edof_dev, self._KE_dev,
                self._evec_dev, self._p_dev):
            with cp.cuda.Device(dev_id):
                # Copy into the preallocated device buffer instead of
                # cp.asarray(), which would allocate a fresh ndof-length
                # array every CG iteration -- this is called thousands of
                # times over a full solve, so the allocator churn adds up.
                p_d.set(p_host)
                ue = p_d[edof_d]
                contrib = (ue @ ke_d.T) * evec_d[:, None]
                part = cp.bincount(edof_d.ravel(), weights=contrib.ravel(),
                                   minlength=self.ndof)
                partials.append(part)
        return self._reduce(partials)

    def diagonal(self):
        cp = self._cp
        partials = []
        for dev_id, edof_d, diagKE_d, evec_d in zip(
                self.device_ids, self._edof_dev, self._diagKE_dev,
                self._evec_dev):
            with cp.cuda.Device(dev_id):
                contrib = evec_d[:, None] * diagKE_d[None, :]
                part = cp.bincount(edof_d.ravel(), weights=contrib.ravel(),
                                   minlength=self.ndof)
                partials.append(part)
        return self._reduce(partials)

    def close(self):
        """Drop all device buffers so their memory can be reclaimed."""
        for lst in (self._edof_dev, self._KE_dev, self._evec_dev,
                    self._diagKE_dev, self._p_dev):
            lst.clear()
