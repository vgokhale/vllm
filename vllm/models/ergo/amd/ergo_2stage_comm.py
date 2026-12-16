# SPDX-License-Identifier: Apache-2.0
"""TP8 (H=8192) 2-stage warp-per-peer fused Ergo sublayer boundary communicator.

Covers M in [MIN_ROWS, MAX_ROWS] (default 145..4096) for both:
  - Post-Attention: RS(o_proj) + Ergo Residual-Norm (owned rows) + AG(ffn_input)
  - Post-MoE:       RS(routed, shared) + Shared Norm + Ergo Residual-Norm (owned rows)
                    + AG(next_input)  [50% fewer AG bytes than 2x AR!]

CUDA Graph safe via on-device monotonic dev_epoch[80] and GraphInputs IPC table.
"""

from __future__ import annotations

import contextlib
import ctypes
import functools
import importlib.util
import os
from typing import Any

import torch
import torch.distributed as dist

WORLD = 8
H = 8192
MIN_ROWS = 145
MAX_ROWS = 8192
MAX_BLOCKS = 80
MAX_ENTRIES = 1 << 15

IN_OFF = 0
OUT_OFF = 512 * 1024 * 1024   # 2 slots x 256 MiB in_stage
STAGE_BYTES = 544 * 1024 * 1024  # + 2 slots x 16 MiB out_stage
FLAG_BYTES = MAX_BLOCKS * 2 * 128


@functools.cache
def _load_ext():
    here = os.path.dirname(__file__)
    so_path = os.path.join(here, "_ergo_2stage_hip.so")
    if not os.path.exists(so_path):
        from torch.utils.cpp_extension import load as load_cpp_ext

        cu_path = os.path.join(here, "ergo_2stage_hip.cu")
        return load_cpp_ext(
            name="_ergo_2stage_hip",
            sources=[cu_path],
            extra_cuda_cflags=[
                "-O3",
                "-std=c++20",
                "-DUSE_ROCM",
                "-D__HIP_PLATFORM_AMD__",
                "--offload-arch=gfx950",
            ],
            extra_ldflags=["-ldl"],
            verbose=False,
        )
    spec = importlib.util.spec_from_file_location("_ergo_2stage_hip", so_path)
    assert spec is not None and spec.loader is not None, f"Missing {so_path}"
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _IpcHandle(ctypes.Structure):
    _fields_ = [("reserved", ctypes.c_char * 64)]


@functools.cache
def _hip():
    from amd_kernels.common.hip_runtime import load_hip_runtime

    lib = load_hip_runtime()
    lib.hipMemGetAddressRange.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_void_p,
    ]
    lib.hipIpcGetMemHandle.argtypes = [ctypes.POINTER(_IpcHandle), ctypes.c_void_p]
    lib.hipIpcOpenMemHandle.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        _IpcHandle,
        ctypes.c_uint,
    ]
    return lib


def _alloc_handle(ptr: int) -> tuple[int, bytes]:
    hip = _hip()
    base, size = ctypes.c_void_p(), ctypes.c_size_t()
    rc = hip.hipMemGetAddressRange(ctypes.byref(base), ctypes.byref(size), ptr)
    assert rc == 0, f"hipMemGetAddressRange failed: {rc}"
    h = _IpcHandle()
    rc = hip.hipIpcGetMemHandle(ctypes.byref(h), base)
    assert rc == 0, f"hipIpcGetMemHandle failed: {rc}"
    return base.value, ctypes.string_at(ctypes.addressof(h), ctypes.sizeof(h))


def _open_handle(raw: bytes) -> int:
    hip = _hip()
    h = _IpcHandle()
    ctypes.memmove(ctypes.addressof(h), raw, len(raw))
    ptr = ctypes.c_void_p()
    rc = hip.hipIpcOpenMemHandle(ctypes.byref(ptr), h, 1)  # lazy peer access
    assert rc == 0, f"hipIpcOpenMemHandle failed: {rc}"
    return ptr.value


def _exchange(obj: Any, rank: int, group: dist.ProcessGroup) -> list[Any]:
    out: list[list[Any]] = [[None] for _ in range(WORLD)]
    out[rank][0] = obj
    ranks = sorted(dist.get_process_group_ranks(group=group))
    for i, r in enumerate(ranks):
        dist.broadcast_object_list(out[i], src=r, group=group, device="cpu")
    return [o[0] for o in out]


class Ergo2StageComm:
    """TP8 H=8192 2-stage warp-per-peer fused boundary communicator."""

    def __init__(self, rank: int, group: dist.ProcessGroup, device: torch.device):
        if dist.get_world_size(group) != WORLD:
            raise ValueError(f"Ergo2StageComm requires world_size={WORLD}")
        self.rank = rank
        self.group = group
        self.device = torch.device(device)
        self.ext = _load_ext()

        from amd_kernels.common import hip_runtime as ops

        fptr, fhandle = ops.allocate_shared_buffer_and_handle(FLAG_BYTES)
        fpeers = _exchange(fhandle, rank, group)
        fptrs = [fptr if r == rank else ops.open_mem_handle(fpeers[r]) for r in range(WORLD)]
        self.flag_ptrs = torch.tensor(fptrs, dtype=torch.int64, device=self.device)

        sptr, shandle = ops.allocate_shared_buffer_and_handle(STAGE_BYTES)
        speers = _exchange(shandle, rank, group)
        sptrs = [sptr if r == rank else ops.open_mem_handle(speers[r]) for r in range(WORLD)]
        self.stage_ptrs = torch.tensor(sptrs, dtype=torch.int64, device=self.device)

        self.dev_epoch = torch.zeros(MAX_BLOCKS, dtype=torch.int32, device=self.device)
        self.table = torch.zeros((MAX_ENTRIES, WORLD), dtype=torch.int64, device=self.device)
        self._inputs: list[int] = []
        self._filled: int = 0
        self._opened: dict[bytes, int] = {}
        self.capturing: bool = False

        torch.cuda.synchronize(self.device)
        dist.barrier(group=group)

    @contextlib.contextmanager
    def capture(self):
        self.capturing = True
        try:
            yield
        finally:
            self.capturing = False
            self.register_graph_buffers()

    def _row(self, x: torch.Tensor) -> int:
        n = len(self._inputs)
        assert n < MAX_ENTRIES, "Ergo2StageComm: IPC address table full"
        self._inputs.append(x.data_ptr())
        return self.table.data_ptr() + n * WORLD * 8

    def register_graph_buffers(self) -> None:
        new = self._inputs[self._filled :]
        counts = _exchange(len(new), self.rank, self.group)
        assert len(set(counts)) == 1, f"Ergo2StageComm: captured calls differ {counts}"
        if not new:
            return
        handles: list[bytes] = []
        index: dict[int, int] = {}
        metas: list[tuple[int, int]] = []
        for p in new:
            base, raw = _alloc_handle(p)
            if base not in index:
                index[base] = len(handles)
                handles.append(raw)
            metas.append((index[base], p - base))
        every = _exchange((handles, metas), self.rank, self.group)
        rows = torch.empty((len(new), WORLD), dtype=torch.int64)
        for r, (hs, ms) in enumerate(every):
            if r == self.rank:
                rows[:, r] = torch.tensor(new, dtype=torch.int64)
                continue
            bases = []
            for raw in hs:
                if raw not in self._opened:
                    self._opened[raw] = _open_handle(raw)
                bases.append(self._opened[raw])
            rows[:, r] = torch.tensor([bases[i] + off for i, off in ms], dtype=torch.int64)
        self.table[self._filled : self._filled + len(new)].copy_(rows)
        torch.cuda.synchronize(self.device)
        self._filled += len(new)

    def can_handle(self, branch: torch.Tensor, residual: torch.Tensor) -> bool:
        m = branch.shape[0]
        return (
            MIN_ROWS <= m <= MAX_ROWS
            and branch.ndim == 2
            and branch.shape[1] == H
            and branch.dtype == torch.bfloat16
            and branch.is_contiguous()
            and residual.dtype == torch.float32
            and residual.is_contiguous()
        )

    def allreduce_residual_norm(
        self,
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
        shared_is_shard: bool = False,
    ) -> None:
        is_reg = self.capturing and torch.cuda.is_current_stream_capturing()
        if is_reg:
            b_addr = self._row(branch)
            s_addr = self._row(shared) if (shared is not None and not shared_is_shard) else 0
        else:
            b_addr = 0
            s_addr = 0
        if shared is not None:
            mode = 3 if shared_is_shard else 2
        else:
            mode = 0
        self.ext.launch(
            mode,
            is_reg,
            self.rank,
            self.dev_epoch,
            b_addr,
            s_addr,
            branch,
            shared,
            shared_scale,
            post_weight,
            branch_coef,
            residual_coef,
            residual,
            next_weight,
            float(eps),
            residual_out,
            next_input,
            None,
            None,
            self.stage_ptrs,
            self.flag_ptrs,
            IN_OFF,
            OUT_OFF,
        )

    def gather_owned_residual_bf16(self, residual: torch.Tensor) -> torch.Tensor:
        out = torch.empty(
            residual.shape, dtype=torch.bfloat16, device=residual.device
        )
        self.ext.gather_owned_residual_bf16(
            self.rank,
            self.dev_epoch,
            residual.contiguous(),
            out,
            self.stage_ptrs,
            self.flag_ptrs,
            OUT_OFF,
        )
        return out
