# SPDX-License-Identifier: Apache-2.0
"""TP8 (H=8192) Zero-CU 8-rank SDMA prefill sublayer boundary communicator for Amazon Ergo.

Uses 7 dedicated MI355X SDMA engines per GPU (one per peer) driven directly from a
single C++ call (`sdma_boundary_run` / `sdma_gather_run`) + 1-wave parallel `wait7`
kernel — ZERO Python ctypes loops, ZERO spinning multi-CU workgroups, ZERO HWS
livelock under DBO=1!
"""

from __future__ import annotations

import ctypes
import logging

import torch
import torch.distributed as dist

from .ergo_2stage_comm import H, WORLD, _exchange, _load_ext

logger = logging.getLogger(__name__)

SDMA_MIN_ROWS = 64
SDMA_MAX_ROWS = 8192
MAX_UBATCHES = 2
PARITIES = 2
REGIONS_PER_SLOT = 3  # 0=rs_branch, 1=rs_shared, 2=ag_next
TOTAL_REGIONS = MAX_UBATCHES * PARITIES * REGIONS_PER_SLOT  # 12
REGION_BYTES = SDMA_MAX_ROWS * H * 2  # 128 MiB per region -> 1.5 GiB coarse-grained pool
FLAG_STRIDE = 64
RING_SIZE = 128  # 16 layers in flight without stalling CPU
MAX_HELD = 12    # keep recent src tensors alive past SDMA completion without bloating HBM
PREFERRED_ENGINES = (2, 4, 6, 8, 10, 12, 14, 3, 5, 7, 9, 11, 13, 15)


class ErgoSdmaBoundary8:
    """Zero-CU 8-rank SDMA boundary communicator (RS + local FP32 norm + AG) for TP8 Ergo."""

    def __init__(self, rank: int, cpu_group: dist.ProcessGroup, device: torch.device):
        if dist.get_world_size(cpu_group) != WORLD:
            raise ValueError(f"ErgoSdmaBoundary8 requires world_size={WORLD}")
        self.rank = rank
        self.device = torch.device(device)
        if self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.ext = _load_ext()

        from amd_kernels.common import hip_runtime as ops
        from amd_kernels.collectives.pull_collectives_ranks4.host import _alloc_pool, _open_pool
        from amd_kernels.collectives.sdma_push_ranks4 import hsa_runtime as rt

        self._rt = rt
        self._hsa = rt.hsa()

        self.offsets = [k * REGION_BYTES for k in range(TOTAL_REGIONS)]
        pool_bytes = TOTAL_REGIONS * REGION_BYTES
        ptr, handle, self._pool = _alloc_pool(pool_bytes, self.device)

        nflags = ((TOTAL_REGIONS * WORLD * FLAG_STRIDE + 4095) // 4096) * 4096
        fptr, fhandle = ops.allocate_shared_buffer_and_handle(nflags)
        self._seq_words, _ = ops.allocate_shared_buffer_and_handle(RING_SIZE * 8)

        peers = _exchange((handle, fhandle, rt.pci_key(self.device)), rank, cpu_group)
        self.pool_ptrs = [
            ptr if r == rank else _open_pool(h, self.device)
            for r, (h, _, _) in enumerate(peers)
        ]
        self.flag_ptrs = [
            fptr if r == rank else ops.open_mem_handle(fh)
            for r, (_, fh, _) in enumerate(peers)
        ]

        amap = rt.gpu_agents()
        self.agents = [amap[key] for _, _, key in peers]
        self.engines = self._pick_engines()

        # Allocate RING_SIZE HSA signals owned by Python and register handles in C++ SdmaCtx
        self._signals = []
        ring_triggers = []
        ring_trigger_ptrs = []
        ring_done = []
        ring_fdone = []
        for _ in range(RING_SIZE):
            trig = rt.signal()
            self._signals.append(trig)
            ring_triggers.append(int(trig.handle))
            ring_trigger_ptrs.append(int(rt.value_pointer(trig)))
            for _p in range(WORLD):
                d = rt.signal()
                fd = rt.signal()
                self._signals.append(d)
                self._signals.append(fd)
                ring_done.append(int(d.handle))
                ring_fdone.append(int(fd.handle))

        hsa_path = rt._mapped("libhsa-runtime64.so") or "libhsa-runtime64.so.1"
        self._ctx = self.ext.sdma_create_ctx(
            hsa_path,
            int(rank),
            [int(x) for x in self.pool_ptrs],
            [int(x) for x in self.flag_ptrs],
            [int(a.handle) for a in self.agents],
            [int(e) for e in self.engines],
            [int(o) for o in self.offsets],
            int(self._seq_words),
            ring_triggers,
            ring_trigger_ptrs,
            ring_done,
            ring_fdone,
        )
        self._held: list[tuple] = []

        torch.cuda.synchronize(self.device)
        dist.barrier(group=cpu_group)
        logger.info(
            "ErgoSdmaBoundary8 (C++ fast-push): rank %d ready (%.0f MiB pool, engines=%s)",
            rank,
            pool_bytes / (1024 * 1024),
            self.engines,
        )

    def _pick_engines(self) -> list[int]:
        me = self.agents[self.rank]
        taken: set[int] = set()
        out = [0] * WORLD
        for p in range(WORLD):
            if p == self.rank:
                continue
            mask = ctypes.c_uint32()
            rc = self._hsa.hsa_amd_memory_copy_engine_status(
                self.agents[p], me, ctypes.byref(mask)
            )
            free = [e for e in range(32) if (mask.value >> e) & 1] if rc == 0 else []
            pick = next(
                (e for e in PREFERRED_ENGINES if e not in taken and (not free or e in free)),
                None,
            )
            if pick is None:
                pick = next(e for e in free if e not in taken)
            taken.add(pick)
            out[p] = 1 << pick
        return out

    def can_handle(self, branch: torch.Tensor, residual: torch.Tensor) -> bool:
        m = branch.shape[0]
        return (
            not torch.cuda.is_current_stream_capturing()
            and SDMA_MIN_ROWS <= m <= SDMA_MAX_ROWS
            and branch.ndim == 2
            and branch.shape[1] == H
            and branch.dtype == torch.bfloat16
            and branch.is_contiguous()
            and residual.dtype == torch.float32
            and residual.is_contiguous()
        )

    def allreduce_residual_norm(
        self,
        ubatch_id: int,
        branch: torch.Tensor,
        residual: torch.Tensor,
        post_weight: torch.Tensor,
        branch_coef: torch.Tensor,
        residual_coef: torch.Tensor,
        next_weight: torch.Tensor,
        eps: float,
        shared: torch.Tensor | None,
        shared_scale: torch.Tensor | None,
        residual_out: torch.Tensor,
        next_input: torch.Tensor,
    ) -> None:
        stream = torch.cuda.current_stream(self.device)
        branch.record_stream(stream)
        residual.record_stream(stream)
        residual_out.record_stream(stream)
        next_input.record_stream(stream)
        if shared is not None:
            shared.record_stream(stream)
            self._held.append((branch, shared))
        else:
            self._held.append((branch,))
        if len(self._held) > MAX_HELD:
            del self._held[: len(self._held) - MAX_HELD]

        self.ext.sdma_boundary_run(
            self._ctx,
            ubatch_id,
            branch,
            residual,
            post_weight,
            branch_coef,
            residual_coef,
            next_weight,
            float(eps),
            shared,
            shared_scale,
            residual_out,
            next_input,
        )

    def gather_owned_residual_bf16(self, ubatch_id: int, residual: torch.Tensor) -> torch.Tensor:
        stream = torch.cuda.current_stream(self.device)
        residual = residual.contiguous()
        residual.record_stream(stream)
        out = torch.empty((residual.shape[0], H), dtype=torch.bfloat16, device=self.device)
        out.record_stream(stream)
        self.ext.sdma_gather_run(self._ctx, ubatch_id, residual, out)
        return out
