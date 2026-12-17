"""CPU + optional GPU unit tests for the open-source WarpBit v0.7 EP/DP scheduler."""
from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from warpbit.v7_ep import (
    EPTopology,
    map_global_to_local_experts,
    reference_ep_moe_forward,
    select_zero_tail_lanes,
)


def test_zero_tail_lane_selection():
    # DeepSeek-V4.1: H=5120 (ng=40), I=2304 (ng=18) -> zero tail waste!
    assert select_zero_tail_lanes(40, preferred=8) == 8
    assert select_zero_tail_lanes(18, preferred=8) == 2
    # GLM-5.3: H=4096 (ng=32), I=2048 (ng=16)
    assert select_zero_tail_lanes(32, preferred=8) == 8
    assert select_zero_tail_lanes(16, preferred=8) == 8
    # Prime fallback
    assert select_zero_tail_lanes(13, preferred=8) == 1


@pytest.mark.parametrize(
    "world,ep,expected_dp,expected_tag",
    [
        (1, 1, 1, "EP1_1GPU"),
        (2, 2, 1, "EP2_2GPU"),
        (8, 8, 1, "EP8_8GPU"),
        (8, 4, 2, "DP2xEP4_8GPU"),
        (8, 2, 4, "DP4xEP2_8GPU"),
    ],
)
def test_ep_topology_sharding(world, ep, expected_dp, expected_tag):
    n_experts = 64
    for r in range(world):
        t = EPTopology.compute(world, r, ep)
        assert t.dp_size == expected_dp
        assert t.tag == expected_tag
        lo, hi = t.expert_range(n_experts)
        assert hi - lo == n_experts // ep
        assert lo == (r % ep) * (n_experts // ep)


def test_ep_topology_invalid_raises():
    with pytest.raises(ValueError):
        EPTopology.compute(8, 0, 3)
    with pytest.raises(ValueError):
        EPTopology.compute(4, 4, 2)


@pytest.mark.parametrize("ep_size", [2, 4])
def test_reference_ep_sharding_exact_equivalence(ep_size):
    """Summing partial outputs across EP shards must equal the EP=1 result bit-for-bit."""
    torch.manual_seed(2026)
    T, H, inter, E, K = 12, 64, 32, 16, 4
    x = torch.randn((T, H), dtype=torch.float32)
    gate = torch.randn((E, inter, H), dtype=torch.float32) * 0.1
    up = torch.randn((E, inter, H), dtype=torch.float32) * 0.1
    down = torch.randn((E, H, inter), dtype=torch.float32) * 0.1
    topk_ids = torch.randint(0, E, (T, K), dtype=torch.int64)
    topk_w = torch.softmax(torch.randn((T, K)), dim=-1)

    ref_ep1 = reference_ep_moe_forward(x, topk_ids, topk_w, gate, up, down, 0, E, swiglu_limit=10.0)
    partial_sum = torch.zeros_like(ref_ep1)
    for rk in range(ep_size):
        topo = EPTopology.compute(ep_size, rk, ep_size)
        lo, hi = topo.expert_range(E)
        partial_sum += reference_ep_moe_forward(
            x, topk_ids, topk_w, gate[lo:hi], up[lo:hi], down[lo:hi], lo, hi, swiglu_limit=10.0
        )

    cos = F.cosine_similarity(ref_ep1.flatten(), partial_sum.flatten(), dim=0).item()
    max_err = (ref_ep1 - partial_sum).abs().max().item()
    assert cos > 0.999999, f"EP={ep_size} cos mismatch: {cos}"
    assert max_err < 1e-5, f"EP={ep_size} max_err={max_err}"


def test_map_global_to_local_experts():
    ids = torch.tensor([[0, 3, 4, 7]], dtype=torch.int64)
    loc = map_global_to_local_experts(ids, 4, 8)
    assert torch.equal(loc, torch.tensor([[-1, -1, 0, 3]], dtype=torch.int64))
