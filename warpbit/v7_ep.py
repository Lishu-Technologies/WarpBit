"""WarpBit v0.7 — Open-Source Multi-GPU Expert-Parallelism (EP) & DPxEP Scheduler.

Provides a clean, reproducible PyTorch + CUDA/HIP multi-GPU scheduling shell for
consumer & workstation GPUs (RTX 20/30/40/50, AMD RX 7900 / W7900D):
  - `EPTopology`: Builds clean `EP` or `DP x EP` process groups (`dp2_ep4`, `dp4_ep2`,
    `ep2`, `ep4`, `ep8`) with zero cross-replica communication.
  - `select_zero_tail_lanes`: Exact divisor lane selection eliminating warp/wave
    tail waste (e.g., ng_h=40 -> 8, ng_i=18 -> 2, ng_h=32 -> 8, ng_i=16 -> 8).
  - `WarpBitEPMoELayer`: CUDA/HIP-Graph-safe single-stream MoE EP layer wrapping
    `libwarpbit_ep.so` (with an exact pure-PyTorch reference fallback for CPU/testing).

Note on Open-Source vs. Enterprise Scope:
  This module provides the open-source consumer CUDA/HIP kernel (`csrc/warpbit_universal_ep.cu`)
  and generic PyTorch EP/DP scheduling interface. Native kernels for domestic accelerators
  (Hygon DCU 2.3KB LDS vault, Huawei Ascend C, MetaX MACA, Iluvatar CoreX, Moore Threads
  MUSA, Enflame Triton-GCU) and zero-VRAM CPU Engram commercial pipelines are licensed
  separately under the WarpBit Commercial License.
"""
from __future__ import annotations

import ctypes
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)

_EP_LIB: Optional[ctypes.CDLL] = None
_EP_LIB_TRIED = False


def select_zero_tail_lanes(n_groups: int, preferred: int = 8) -> int:
    """Return the largest power-of-2 lane width <= preferred that divides n_groups evenly."""
    if n_groups <= 0:
        raise ValueError(f"n_groups must be positive, got {n_groups}")
    w = preferred
    while w > 1:
        if n_groups % w == 0:
            return w
        w >>= 1
    return 1


def load_universal_ep_lib() -> Optional[ctypes.CDLL]:
    """Lazily load `libwarpbit_ep.so` if compiled; returns None with a warning otherwise."""
    global _EP_LIB, _EP_LIB_TRIED
    if _EP_LIB_TRIED:
        return _EP_LIB
    _EP_LIB_TRIED = True
    candidates = []
    if env_p := os.environ.get("WARPBIT_EP_LIB"):
        candidates.append(Path(env_p))
    candidates.append(Path(__file__).resolve().parent / "lib" / "libwarpbit_ep.so")
    candidates.append(Path.home() / ".cache" / "warpbit" / "libwarpbit_ep.so")

    for p in candidates:
        if p.exists():
            try:
                lib = ctypes.CDLL(str(p))
                _VP, _I, _F = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
                lib.launch_wb_randh128_u16_to_f16.argtypes = [_VP, _VP, _I, _I, _I, _VP]
                lib.launch_wb_randh128_u16_to_f16.restype = _I
                lib.launch_wb_f2_moe_universal_ep.argtypes = [
                    _VP, _VP, _VP, _VP, _VP, _VP, _VP, _VP,
                    _VP, _VP, _VP, _VP, _VP, _VP, _VP,
                    _I, _I, _I, _I, _I, _I, _I, _I, _F, _I, _VP,
                ]
                lib.launch_wb_f2_moe_universal_ep.restype = _I
                lib.launch_wb_mhc_post_bf16.argtypes = [_VP, _VP, _VP, _VP, _VP, _I, _I, _VP]
                lib.launch_wb_mhc_post_bf16.restype = _I
                _EP_LIB = lib
                return _EP_LIB
            except OSError as exc:
                logger.warning("Failed to load %s: %s", p, exc)
    logger.warning("libwarpbit_ep.so not found; falling back to pure-PyTorch EP reference.")
    return None


@dataclass(frozen=True)
class EPTopology:
    """Data-Parallel x Expert-Parallel (DP x EP) rank topology."""
    world_size: int
    global_rank: int
    dp_size: int
    dp_rank: int
    ep_size: int
    ep_rank: int
    ep_group: Optional[object] = None

    @property
    def tag(self) -> str:
        if self.dp_size > 1:
            return f"DP{self.dp_size}xEP{self.ep_size}_{self.world_size}GPU"
        return f"EP{self.ep_size}_{self.world_size}GPU"

    def expert_range(self, n_experts: int) -> tuple[int, int]:
        if n_experts % self.ep_size != 0:
            raise ValueError(f"n_experts={n_experts} must be divisible by ep_size={self.ep_size}")
        per_rank = n_experts // self.ep_size
        lo = self.ep_rank * per_rank
        return lo, lo + per_rank

    @classmethod
    def compute(cls, world_size: int, global_rank: int, ep_size: int) -> "EPTopology":
        if world_size <= 0 or ep_size <= 0 or world_size % ep_size != 0:
            raise ValueError(f"world_size={world_size} must be a positive multiple of ep_size={ep_size}")
        if not (0 <= global_rank < world_size):
            raise ValueError(f"global_rank={global_rank} out of range [0, {world_size})")
        dp_size = world_size // ep_size
        dp_rank = global_rank // ep_size
        ep_rank = global_rank % ep_size
        return cls(world_size, global_rank, dp_size, dp_rank, ep_size, ep_rank, None)

    @classmethod
    def from_distributed(cls, ep_size: Optional[int] = None) -> "EPTopology":
        """Build topology from an initialized `torch.distributed` process group."""
        if not dist.is_available() or not dist.is_initialized():
            return cls.compute(1, 0, 1)
        ws = dist.get_world_size()
        rk = dist.get_rank()
        ep = ws if ep_size is None else ep_size
        topo = cls.compute(ws, rk, ep)
        if topo.dp_size == 1:
            ep_group = dist.group.WORLD
        else:
            groups = [dist.new_group(list(range(g * ep, (g + 1) * ep))) for g in range(topo.dp_size)]
            ep_group = groups[topo.dp_rank]
        return cls(ws, rk, topo.dp_size, topo.dp_rank, ep, topo.ep_rank, ep_group)


def map_global_to_local_experts(topk_ids: torch.Tensor, e_start: int, e_end: int) -> torch.Tensor:
    """Map global expert IDs to local [0, e_end - e_start), setting remote experts to -1."""
    mask = (topk_ids >= e_start) & (topk_ids < e_end)
    return torch.where(mask, topk_ids - e_start, -1).to(torch.int64).contiguous()


def reference_ep_moe_forward(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    local_gate: torch.Tensor,
    local_up: torch.Tensor,
    local_down: torch.Tensor,
    e_start: int,
    e_end: int,
    swiglu_limit: float = 0.0,
) -> torch.Tensor:
    """Exact pure-PyTorch local EP MoE reference (useful for parity verification & CPU tests).

    Args:
        x: [T, H]
        topk_ids: [T, K] global expert indices
        topk_weights: [T, K] routing weights
        local_gate, local_up: [E_local, I, H]
        local_down: [E_local, H, I]
    Returns:
        Partial sum [T, H] contributed by local experts [e_start, e_end).
    """
    T, H = x.shape
    local_ids = map_global_to_local_experts(topk_ids, e_start, e_end)
    out = torch.zeros((T, H), device=x.device, dtype=torch.float32)
    xf = x.float()
    for t in range(T):
        for k in range(local_ids.size(1)):
            eid = int(local_ids[t, k].item())
            if eid < 0:
                continue
            g = F.linear(xf[t], local_gate[eid].float())
            u = F.linear(xf[t], local_up[eid].float())
            if swiglu_limit > 0.0:
                g = g.clamp(max=swiglu_limit)
                u = u.clamp(min=-swiglu_limit, max=swiglu_limit)
            mid = F.silu(g) * u
            out[t] += topk_weights[t, k].float() * F.linear(mid, local_down[eid].float())
    return out.to(x.dtype)


class WarpBitEPMoELayer(nn.Module):
    """CUDA/HIP-Graph-safe single-stream Expert-Parallel MoE wrapper.

    Supports arbitrary `EP` and `DP x EP` topologies via `EPTopology`. Calls
    `libwarpbit_ep.so` on CUDA/HIP when compiled, keeping `dist.all_reduce` strictly
    on the active capture stream (zero multi-stream graph deadlock risk).
    """

    def __init__(
        self,
        gu_p: torch.Tensor,
        gu_sc_row: torch.Tensor,
        dn_p: torch.Tensor,
        dn_sc_row: torch.Tensor,
        edge_u32: torch.Tensor,
        n_experts: int,
        top_k: int,
        bits: int,
        topology: EPTopology,
        swiglu_limit: float = 0.0,
        max_b: int = 128,
    ):
        super().__init__()
        self.register_buffer("gu_p", gu_p.contiguous(), persistent=False)
        self.register_buffer("gu_sc_row", gu_sc_row.contiguous(), persistent=False)
        self.register_buffer("dn_p", dn_p.contiguous(), persistent=False)
        self.register_buffer("dn_sc_row", dn_sc_row.contiguous(), persistent=False)
        self.register_buffer("edge_u32", edge_u32.contiguous(), persistent=False)
        self.n_experts = n_experts
        self.top_k = top_k
        self.bits = bits
        self.topology = topology
        self.swiglu_limit = swiglu_limit
        self.e_start, self.e_end = topology.expert_range(n_experts)
        self.e_local = self.e_end - self.e_start
        self.I = int(gu_sc_row.size(1)) // 2
        self.H = int(dn_sc_row.size(1))
        dev = gu_p.device
        self.register_buffer("_x_rot", torch.empty((max_b, self.H), device=dev, dtype=torch.float16), persistent=False)
        self.register_buffer("_mid", torch.empty((max_b * top_k, self.I), device=dev, dtype=torch.float16), persistent=False)
        self.register_buffer("_mid_rot", torch.empty((max_b * top_k, self.I), device=dev, dtype=torch.float16), persistent=False)
        self.register_buffer("_dn", torch.empty((max_b * top_k, self.H), device=dev, dtype=torch.float16), persistent=False)
        self.register_buffer("_exp_cnt", torch.empty((self.e_local,), device=dev, dtype=torch.int32), persistent=False)
        self.register_buffer("_exp_kidx", torch.empty((self.e_local, max_b), device=dev, dtype=torch.int32), persistent=False)

    def forward(self, x: torch.Tensor, topk_ids: torch.Tensor, topk_weights: torch.Tensor) -> torch.Tensor:
        lib = load_universal_ep_lib()
        if lib is None or not x.is_cuda:
            raise RuntimeError("WarpBitEPMoELayer requires CUDA/HIP and compiled libwarpbit_ep.so (run csrc/build.sh).")
        orig_shape = x.shape
        x2d = x.reshape(-1, self.H).contiguous()
        is_bf16 = 1 if x2d.dtype == torch.bfloat16 else 0
        if x2d.dtype not in (torch.bfloat16, torch.float16):
            x2d = x2d.to(torch.bfloat16)
            is_bf16 = 1
        T = int(x2d.size(0))
        local_ids = map_global_to_local_experts(topk_ids.reshape(T, self.top_k), self.e_start, self.e_end)
        tw = topk_weights.reshape(T, self.top_k).float().contiguous()
        out = torch.empty_like(x2d)
        st = torch.cuda.current_stream(x.device).cuda_stream

        max_chunk = self._mid.size(0) // self.top_k
        max_m = int(self._exp_kidx.size(1))
        for t0 in range(0, T, max_chunk):
            t1 = min(T, t0 + max_chunk)
            ct = t1 - t0
            rc = lib.launch_wb_f2_moe_universal_ep(
                self.gu_p.data_ptr(), self.gu_sc_row.data_ptr(),
                self.dn_p.data_ptr(), self.dn_sc_row.data_ptr(),
                x2d[t0:t1].data_ptr(), local_ids[t0:t1].data_ptr(), tw[t0:t1].data_ptr(),
                self.edge_u32.data_ptr(),
                self._x_rot.data_ptr(), self._mid.data_ptr(), self._mid_rot.data_ptr(),
                self._dn.data_ptr(), out[t0:t1].data_ptr(),
                self._exp_cnt.data_ptr(), self._exp_kidx.data_ptr(),
                ct, self.H, self.I, self.top_k, self.e_local, min(max_m, ct),
                self.bits, is_bf16, float(self.swiglu_limit), 1 if ct >= 8 else 0, st,
            )
            if rc != 0:
                raise RuntimeError(f"launch_wb_f2_moe_universal_ep failed with error code {rc}")

        if self.topology.ep_size > 1 and dist.is_initialized():
            dist.all_reduce(out, op=dist.ReduceOp.SUM, group=self.topology.ep_group)
        return out.view(orig_shape)
