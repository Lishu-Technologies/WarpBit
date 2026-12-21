"""Unit tests for WarpBit domestic-accelerator Triton backend (`warpbit.triton_domestic`)."""
from __future__ import annotations

import torch
import torch.nn as nn

from warpbit import backends, triton_domestic as td


def demand(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def test_chirp128_orthogonality() -> None:
    c = td.get_chirp128("cpu", torch.float32)
    eye = c @ c.t()
    err = (eye - torch.eye(128)).abs().max().item()
    demand(err < 1e-5, f"Chirp-128 not orthogonal: max_err={err}")


def test_h4_and_2b_non_pow2_k_parity() -> None:
    torch.manual_seed(7)
    # Test non-power-of-2 K (1536 = 12*128, padded to 2048 for H4/2b)
    lin = nn.Linear(1536, 512, bias=True).half()
    x = torch.randn(3, 1536, dtype=torch.float16)
    y_ref = lin(x)

    q4 = td.WarpBitDomesticLinear.from_linear(lin, bits=4, use_chirp128=True)
    y4 = q4(x)
    cos4 = torch.nn.functional.cosine_similarity(
        y4.float().flatten().unsqueeze(0),
        y_ref.float().flatten().unsqueeze(0),
    ).item()
    demand(cos4 > 0.990, f"H4 cosine similarity too low: {cos4:.6f}")

    q2 = td.WarpBitDomesticLinear.from_linear(lin, bits=2, use_chirp128=True)
    y2 = q2(x)
    cos2 = torch.nn.functional.cosine_similarity(
        y2.float().flatten().unsqueeze(0),
        y_ref.float().flatten().unsqueeze(0),
    ).item()
    demand(cos2 > 0.90, f"2-bit cosine similarity too low: {cos2:.6f}")


def test_quantize_model_and_enflame_backend_registered() -> None:
    model = nn.Sequential(
        nn.Linear(2048, 1024),
        nn.ReLU(),
        nn.Linear(1024, 512),
    ).half()
    stats = td.quantize_model_warpbit_domestic(model, bits=4, use_chirp128=True)
    demand(stats["layers_replaced"] == 2, f"Expected 2 replaced layers, got {stats}")
    demand(float(stats["compression_ratio"]) > 3.8, f"Unexpected ratio: {stats}")

    names = [row["name"] for row in backends.list_backends()]
    demand("enflame_gcu" in names, f"enflame_gcu missing from backends: {names}")
    demand("metax_maca" in names, f"metax_maca missing from backends: {names}")
    demand("ascend_npu" in names, f"ascend_npu missing from backends: {names}")
