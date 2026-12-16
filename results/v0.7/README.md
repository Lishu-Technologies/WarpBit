# WarpBit v0.7 Raw Hardware Verification Telemetry

All JSON files in this directory are unmodified raw outputs produced directly on live silicon by WarpBit v0.7 (`Rand-Sign H_128` 1× FWHT + fixed `s0=0` + per-row FP16 `sc_row`, reducing TCQ side-info overhead from `0.25 b/w` to `0.004–0.010 b/w`).

## Summary Table (Single-Card NVIDIA RTX PRO 6000 Blackwell 96 GB, `sm_120`, CUDA 13.0)

| Checkpoint | Source Params | Effective Bitrate | Loaded / Peak VRAM | 45L CUDA Graph (`n=5` median / IQR) | WT2 PPL (`16,352` tok, `ctx=512`, `0` NaN) | H4 LM-Head | Raw JSON |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`GLM-5.3-Flash-WarpBit-v0.7-T2.0`** | 328B (45L, 288E) | `~2.006 b/w` (`2.0039` @ K=4096) | **`76.37 GiB` / `80.57 GiB`** | **`46.76 tok/s`** (`IQR=0.22`) | **`5.4342`** *(`-40.9%` vs v0.6 T1.5 `9.1973`)* | `1,446.0 GB/s` (`0.226 ms`) | [verify_blackwell_g4_glm53_v7_t20.json](verify_blackwell_g4_glm53_v7_t20.json) · [glm53_v7_t20_summary.json](glm53_v7_t20_summary.json) |
