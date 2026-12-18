<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo_dark.svg">
  <img src="docs/assets/logo_light.svg" width="340" alt="WarpBit">
</picture>

### 免校准 1.25–4.125-bit 寄存器级大模型、MoE 与视频 DiT 推理引擎
### 原生支持消费级 NVIDIA / AMD GPU 与国产异构算力集群

[![CI](https://github.com/Lishu-Technologies/WarpBit/actions/workflows/ci.yml/badge.svg)](https://github.com/Lishu-Technologies/WarpBit/actions/workflows/ci.yml)
[![Release](https://img.shields.io/badge/release-v0.8.0-0ea5e9.svg)](CHANGELOG.md)
[![License](https://img.shields.io/badge/license-AGPL_3.0_%2F_Commercial-2563eb.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25173684.svg)](https://doi.org/10.5281/zenodo.25173684)
[![ModelScope](https://img.shields.io/badge/ModelScope-29_模型权重-6366f1.svg)](https://modelscope.cn/organization/jugan96)

[快速开始](#快速开始) · [v0.8 架构说明](docs/ARCHITECTURE_V8.md) · [平台集成与插件 SDK](docs/INTEGRATIONS.md) · [完整模型库](docs/MODEL_ZOO.md) · [硬件适配矩阵](docs/HARDWARE.md) · [多卡 DP×EP](docs/MULTI_GPU_EP.md) · [原始实测 JSON](results/README.md) · [English](README.md)

</div>

<br>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/hero_v07_dark.png">
  <img src="docs/assets/hero_v07_light.png" width="100%" alt="WarpBit v0.7 实机显存与吞吐总览">
</picture>

| 12 GB 消费卡跑 27B | RTX 3060 达 415 tok/s | 单卡 96 GB 跑 328B | 覆盖 NVIDIA · AMD · 6 大国产芯片 |
| :--- | :--- | :--- | :--- |
| 8.14 GiB（2.50 b/w），22.4 tok/s | Qwen3.5-9B H4（4.125 b/w），B=16 | GLM-5.3 v0.7，46.8 tok/s，PPL 5.43 | 原生底层适配，跨 4 芯 PPL 误差 < 0.003 |

*WarpBit v0.7 是一套免校准（无校准集、无蒸馏，量化器闭源）QTIP 类 TCQ 与 H4 寄存器级推理系统。上图所有数据均由 [`docs/assets/make_figures.py`](docs/assets/make_figures.py) 直接读取仓库 [`results/`](results/README.md) 原始 JSON 日志生成。*

---

## 快速开始

**环境要求**：Linux / WSL2，NVIDIA CUDA 12.x/13.x（`sm_80`–`sm_120`）、AMD ROCm 6.4+/7.x 或海光 DTK 25.04+（`gfx1100`、`gfx1201`、`gfx936`），Python >= 3.10，PyTorch >= 2.5，Triton >= 3.0，vLLM >= 0.30（实测版本 0.34）。当前需采用源码可编辑安装（`-e .`）以便 `warpbit build` 定位 `csrc/`。

```bash
git clone https://github.com/Lishu-Technologies/WarpBit.git && cd WarpBit
pip install --no-build-isolation -e .
warpbit build && warpbit doctor
```

```bash
# 一键硬件体检（含按显存自动推荐模型，支持 --json 给 Agent 调用）与查看 29 个官方短名
warpbit doctor --json
warpbit models
warpbit pull qwen3.8-27b --source ms

# 单条命令直接跑推理（支持管道输入与 --json 结构化输出，免写加载脚本）
warpbit run qwen3.8-27b "用两句话解释 Rand-Sign H_128" --json

# 一键启动 OpenAI 兼容服务（直连 Dify / Open WebUI / LangChain / Cursor / AI Agent）
warpbit serve qwen3.8-27b --auto-pull --host 0.0.0.0 --port 8000 --max-model-len 4096

# 查看内置与第三方硬件后端插件（`warpbit.backends`）并运行单测
warpbit backends && pytest -v tests/unit
```

完整第三方平台接入（OpenAI SDK / LangChain / Dify）、Docker 容器模板（`docker/`）及国产芯片厂商后端插件开发协议见 **[`docs/INTEGRATIONS.md`](docs/INTEGRATIONS.md)**。

---

## 核心技术路线与开源 / 商业分层

- **v0.8 全栈架构（`Rand-Sign H_128` + `ShortChain-16` + 零数据异常列保护，有效 `2.166 / 2.666 b/w`）**：单遍 `Rand-Sign H_128` 旋转、16 步/32 权重独立短链（零跨 lane 依赖、`zero-s0`、逐行 `sc_row`、16 KB SMEM/LDS 常驻），配合独立免 JIT `libwarpbit_v08.so` 零泄漏异常列保护（RTX 3060 实测 2.0b WT2 PPL 降 `-73.65%`，延迟仅增 `+8.33%`，详见 [`docs/ARCHITECTURE_V8.md`](docs/ARCHITECTURE_V8.md)）。
- **H4-Chirp（有效码率 4.125 b/w）**：零查找表 Tensor Core 算子，全量压缩线性层、Embedding 与 `lm_head`（`csrc/h4_kernels.cu`）。
- **256S Dual-Pipe（2.00 / 2.50 b/w）**：4 线程/组 SMEM+ALU 双流水线解码器（`csrc/f2_256s_dualpipe.cu`），支持单张 12 GB 显卡零卸载运行 27B–31B 稠密模型。
- **1024S TCQ & v0.7 极简 2-Bit（v0.6 有效 1.25 / 1.75 / 2.25 b/w；v0.7 有效 ~2.006 b/w）**：单遍 `Rand-Sign H_128` 旋转 + 零 `s0` + 逐行 FP16 尺度，配套开源跨平台多卡 `DP x EP` 算子（`csrc/warpbit_universal_ep.cu`、`warpbit/v7_ep.py`）。
- **WarpInf-F2 分层长上下文（`csrc/warpinf_f2_kv.cu`）**：有界 Tier-1 显存 2-bit/4-bit 旋转压缩 KV 池 + Quest 风格逐通道 min/max 选页路由 + Tier-2 锁页内存 / NVMe `os.pread` 溢出。

### 国产算力集群实测摘要（商业版实机数据）

完整 7 平台明细与诚实边界声明见 **[`docs/HARDWARE.md`](docs/HARDWARE.md)**：

| 平台与拓扑 | 关键实测成绩 | 开源 / 商业边界 |
| :--- | :--- | :--- |
| **8×海光 DCU BW**（单台 512 GB） | 2×DeepSeek-V4.1 763B（**1.526 万亿**）同机双开 **212.73 tok/s**（WT2 PPL 4.5309）；4×GLM-5.3 328B（**1.312 万亿**）四开 **247.21 tok/s**；1.091 万亿双旗舰同机混部；0 重压缩纯算子提速 **+76.6%** | 开源仓支持 `build_hip.sh` 编译 `libwarpbit_ep.so` 验算子；v4 LDS 自动寻优与万亿集群服务管线属商业授权 |
| **华为昇腾 910B2**（4×64 GB） | 原生 Ascend C + ACL Graph：4 卡 HCCL 8 KB 延迟 `0.299 → 0.0376 ms`（**降 7.9×**）；1M 扫描 `0.0725 ms` | 原生 Ascend C 后端属商业授权 |
| **沐曦 C550 / 天数 BI-V150 / 摩尔 S4000 / 燧原 S60**（2 卡实机） | 天数单卡反超原生 FP16 **2.44×**（IXCL `13.4 µs`）；摩尔反超 **1.23×**；同一份 Qwen3-8B H4 权重跨沐曦/摩尔/燧原/RTX 5090 四种架构 PPL 为 `12.9635–12.9665`（**最大偏差 < 0.003**） | 开源仓含纯 PyTorch 多卡调度参考；原生 MACA / CoreX / MUSA / Triton-GCU 加速核属商业授权 |

> **口径透明声明**：763B/328B 满参数多副本实测在 8×64 GB 海光 DCU 节点完成；其余 5 款国产加速卡及 RTX 5090 在 2 卡/4 卡实机完成原生底层算子、288 专家 MoE EP 线性扩展、通信微延迟与 Qwen3-8B/4B/1.7B 端到端闭环，不做未经实测的线性外推。

---

## 开源免费边界与商业分层授权

- **社区开源版（免费 · [GNU AGPL-3.0-or-later](LICENSE)）**：个人学习、高校科研、可复现基准评测以及遵守 AGPL-3.0 的开源项目免费使用（涵盖 NVIDIA CUDA、AMD ROCm/HIP 与海光 HIP 参考算子、CLI 与插件 SDK）。
- **企业商业授权（去 AGPL · 详见 [COMMERCIAL_LICENSE.md](COMMERCIAL_LICENSE.md)）**：适用于以下场景——
  1. **闭源商业产品 / 私有化一体机 / 商业托管推理 API 服务**（无需按 AGPL-3.0 开源上层业务代码）；
  2. **6 大国产 AI 芯片原生商业加速包与万亿参数多副本集群交付**（海光 v4 LDS + 1.526T 集群、华为昇腾 910B2 Ascend C、沐曦 MACA、天数 CoreX、摩尔 MUSA、燧原 Triton-GCU）；
  3. **私有免校准量化工厂定制**（7B–1T+ 全模态模型）与高强度二进制 **WarpBit Vault** 权保 SDK。
- **7 天黑盒 PoC / 商务对接**：邮箱 [founder@lishudijun.com](mailto:founder@lishudijun.com) · 微信 `MG31t96` · 门户 [github.lishudijun.com](https://github.lishudijun.com)
