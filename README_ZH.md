<div align="center">

# WarpBit

**让大模型在普通显卡上高效运行**

通过模型压缩与原生 GPU 运行库，显著降低显存占用，同时尽量保持文本、视频、图像与音频模型原有的表现与输出质量。

[English](README.md) · [简体中文](README_ZH.md)

[快速开始](#快速上手与自行验证) · [查看可用模型](#可体验的模型) · [支持的消费级显卡](#支持的消费级显卡) · [定制与适配咨询](docs/SERVICES_ZH.md)

</div>

---

## 项目简介

在本地部署大语言模型或多模态生成模型时，真正的瓶颈往往不是算力，而是显存容量与显存带宽。

WarpBit 提供紧凑的单文件 GGUF 压缩模型，以及 Apache-2.0 轻量推理适配层与预编译原生 GPU 运行库，帮助文本、MoE、视频、图像和音频模型在普通消费级 **NVIDIA（RTX 20 / 30 / 40 / 50 系）** 与 **AMD（RX 7000 / 9000 系）** 显卡上稳定、高效地运行。

---

## 可体验的模型

以下所有模型级速度与显存数据均在 **NVIDIA L4（24 GB，Ada Lovelace 消费级架构）** 上实测采集，全程原生算子执行，零静默慢速回退（`fallback_launches == 0`）。各模型详细规格见 [`model_cards/`](model_cards/)。

| 模型 | 运行要求 | 实测表现（NVIDIA L4） | 质量参考 | 获取方式 |
| :--- | :--- | :--- | :--- | :--- |
| **[Qwen4-35B-A3B](model_cards/Qwen4-35B-A3B-3.25b.md)**（`3.25b`）<br>*文本 + 视觉 / MoE* | 文件大小：`25.20 GiB` + `480 MiB` 视觉塔<br>峰值显存：`15.74 GiB` + 约 `10.1 GiB` 内存 | 解码（`M=1`, CUDA Graph）：**`27.07 tok/s`**<br>预填充（`2048`）：**`1,493.3 tok/s`** | GSM8K `92.5%` · HumanEval `84.15%`<br>ARC-C `59.98%` · GPQA-D `41.41%`<br>MMLU-Pro `46.90%` · WT2 PPL `7.70` | [HuggingFace](https://huggingface.co/Jugan1996/Qwen4-35B-A3B-WarpBit-3.25b-GGUF)<br>[魔搭 ModelScope](https://modelscope.cn/models/jugan96/Qwen4-35B-A3B-WarpBit-HT-3.25b-GGUF) |
| **[Qwen3.8-27B](model_cards/Qwen3.8-27B-2.5b.md)**（`2.5b`）<br>*文本 + 视觉 / Dense* | 文件大小：`12.70 GiB` + `308 MiB` 视觉塔<br>峰值显存：`13.28 GiB`（16 GB 显卡可运行） | 解码（`M=1`, CUDA Graph）：**`14.76 tok/s`**（端到端 `68.3%` 带宽）<br>预填充（`2048`）：**`669.4 tok/s`** | WikiText-2 PPL `7.86`（全量）<br>`6.39`（8×2048）· 视觉 `4/4` 全一致 | [HuggingFace](https://huggingface.co/Jugan1996/Qwen3.8-27B-WarpBit-2.5b-GGUF)<br>[魔搭 ModelScope](https://modelscope.cn/models/jugan96/Qwen3.8-27B-WarpBit-v6) |
| **[Wan2.2-I2V-A14B](model_cards/Wan2.2-I2V-A14B-4b.md)**（`4b`）<br>*视频 / 双专家 DiT* | 文件大小：`7.40 + 6.01 = 13.41 GiB`<br>双 14B + 双 LoRA 常驻显存：`14.87 GiB`<br>480P×49f 峰值：`18.96 GiB`（单专家：`12.37 GiB`） | 480P×49f（8 步，双常驻）：**`26.7s / 27.1s`** 每步<br>480P×81f（单专家）：`48.95s/步`<br>720P×49f（单专家）：`78.89s/步` | 重载误差 `0.0`；支持 ComfyUI 一键节点与运行时零合并 8 步 LoRA | [HuggingFace](https://huggingface.co/Jugan1996/Wan2.2-I2V-A14B-WarpBit-4b-GGUF) |
| **[Z-Image-Turbo](model_cards/Z-Image-Turbo-6.5b.md)**（`6.5b`）<br>*图像 / DiT* | 文件大小：`4.80 GiB`<br>DiT 显存：`4.84 GiB`（较 BF16 降低 `57.8%`）<br>全流程峰值：`13.04 GiB`（原版 `19.77 GiB`） | 1024×1024（9 步）：**`14.65s`**（原版 **`96.0%`** 速度）<br>2048×1024（9 步）：**`30.40s`**（原版 **`98.9%`** 速度） | 同种子潜空间余弦相似度：**`0.971`**<br>重载误差 `0.0` | [HuggingFace](https://huggingface.co/Jugan1996/Z-Image-Turbo-WarpBit-6.5b-GGUF) |
| **[ACE-Step 1.5 XL Turbo](model_cards/ACE-Step-1.5-XL-Turbo-7.35b.md)**（`7.35b`）<br>*音频 / DiT* | 文件大小：`3.67 GiB`<br>峰值显存：`3.70 GiB`（较 BF16 降低 `52.6%`） | 20 秒立体声（8 步）：**`111.9 ms/步`**（总计 `0.90s`，原版 `78.4%` 速度） | 同种子潜空间余弦相似度：**`0.978`**<br>重载误差 `0.0` | [HuggingFace](https://huggingface.co/Jugan1996/ACE-Step-1.5-XL-Turbo-WarpBit-7.35b-GGUF) |

> **评测口径说明**：`Qwen4-35B-A3B` 的 `ARC-Challenge`（1,172 题）、`GPQA-Diamond`（198 题）和 `HumanEval`（164 题）为全量评测；`GSM8K`（200 题）与 `MMLU-Pro`（420 题）为固定样本集评测，均通过标准 `lm-evaluation-harness` 接口运行。

---

## 支持的消费级显卡

预编译原生运行库（`libwarpbit_consumer_<arch>.so`，通过 GitHub Releases 分发）已在 **6 代消费级 GPU 架构** 上完成真机编译与自检验证（`wb_op_selftest() == 0`）。完整分档实测数据见 [docs/HARDWARE_SUPPORT.md](docs/HARDWARE_SUPPORT.md)。

| 显卡系列 / 实测卡 | 架构 | 运行后端 / 精度 | 实测 STREAM | H4–H8 反量化（% STREAM） | T20 / T3B2 反量化 | 对应预编译库 |
| :--- | :---: | :--- | :---: | :---: | :---: | :--- |
| **NVIDIA RTX 20 系**（`RTX 2080 Ti`） | `sm_75` | CUDA 12.8 · 原生 FP16 | `543.4 GB/s` | **478–491 GB/s**（`88.0%–92.5%`） | `419` / `339 GB/s` | `libwarpbit_consumer_sm_75.so` |
| **NVIDIA RTX 30 系**（`RTX 3060`） | `sm_86` | CUDA 12.8 · FP16 + BF16 | `333.7 GB/s` | **327–329 GB/s**（`97.9%–98.6%`） | `300` / `235 GB/s` | `libwarpbit_consumer_sm_86.so` |
| **NVIDIA RTX 40 系 / L4**（`RTX 4090`） | `sm_89` | CUDA 12.8 · FP16 + BF16 | `913.4 GB/s` | **852–860 GB/s**（`91.3%–94.2%`） | `859` / `850 GB/s` | `libwarpbit_consumer_sm_89.so` |
| **NVIDIA RTX 50 系**（`RTX 5090`） | `sm_120` | CUDA 12.8 · FP16 + BF16 | `~1,460 GB/s` | **1,378–1,425 GB/s**（`93.1%–108.8%`） | `1,151` / `1,141 GB/s` | `libwarpbit_consumer_sm_120.so` |
| **AMD Radeon RX 7000**（`RX 7900 XTX`） | `gfx1100` | ROCm 7.2 · FP16 + BF16 | `~834 GB/s` | **606–649 GB/s**（`72.5%–77.7%`） | `295` / `489 GB/s` | `libwarpbit_consumer_gfx1100.so` |
| **AMD Radeon RX 9000**（`RX 9070 XT`） | `gfx1201` | ROCm 7.2 · FP16 + BF16 | `616.4 GB/s` | **531–549 GB/s**（`86.2%–89.5%`） | `293` / `357 GB/s` | `libwarpbit_consumer_gfx1201.so` |

---

## 快速上手与自行验证

### 1. ComfyUI 一键安装（Windows & Linux · NVIDIA & AMD 全兼容）

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/Lishu-Technologies/WarpBit.git ComfyUI-WarpBit
```

重启 ComfyUI 后，将任意 WarpBit `.gguf` 扩散模型放入 `ComfyUI/models/unet/`，在画布中添加 **`WarpBit GGUF Diffusion Loader`**（`WarpBitLoaderGGUF`）与 **`WarpBit Zero-Merge Runtime LoRA`**（`WarpBitRuntimeLoRALoader`）节点即可运行。首次加载会自动识别显卡（NVIDIA RTX 20/30/40/50 或 AMD RX 7000/9000），并从 [GitHub Releases](https://github.com/Lishu-Technologies/WarpBit/releases) 自动拉取并通过 SHA-256 校验对应平台的原生二进制库（Windows `.dll` / Linux `.so`），零手动编译。

### 2. Python 运行适配层

```bash
git clone https://github.com/Lishu-Technologies/WarpBit.git
cd WarpBit
pip install -e .
```

支持环境：**Windows x64**（NVIDIA CUDA 12.x `warpbit_consumer_cuda_win64.dll` / AMD HIP 6.4+ `warpbit_consumer_hip_win64.dll`）与 **Linux / WSL2**（CUDA 12.x 或 ROCm 7.2+ `libwarpbit_consumer_<arch>.so`），Python 3.10+。

```python
from warpbit_runtime import ConsumerRuntime

# 自动识别当前显卡架构并加载（或自动下载）对应原生运行库
with ConsumerRuntime() as rt:
    info = rt.device_info()
    print(f"Active GPU: {info.device_name} ({info.arch_name}, bf16={info.has_bf16})")
    rt.selftest()
```

关于 `ComfyUI`、`PyTorch`、`Diffusers` 与 `GGUF` 文件头校验接入，请参考 [`comfyui_warpbit/nodes.py`](comfyui_warpbit/nodes.py)、[`python/warpbit_runtime/gguf_loader.py`](python/warpbit_runtime/gguf_loader.py) 与 C-ABI 头文件 [`csrc/include/warpbit_abi.h`](csrc/include/warpbit_abi.h)。

### 3. 自行验证

开发者可在自己的显卡上运行公开验证脚本，独立核对原生算子自检、有效带宽与运行遥测状态：

```bash
warpbit-verify --check-bandwidth --json report.json
# 可选：手动指定本地二进制库或校验 WarpBit GGUF 权重文件头
warpbit-verify --model /path/to/model.gguf --lib /path/to/runtime_binary
```

验证脚本会直接输出：
- 当前 GPU 硬件参数（架构名、SM/CU 数、L2 缓存、总显存、原生 FP16/BF16 支持）；
- 内置精度自检结果（`wb_op_selftest() == 0`）与遥测计数（`fallback_launches == 0`、`hot_path_mallocs == 0`）；
- 相对于当前显卡实测 STREAM 带宽的有效带宽利用率。

---

## WarpBit 的特点

- **在压缩的同时，关注输出质量的保持**：面向不同模型结构与模态进行针对性压缩配置，尽量保持推理、代码与多模态生成的原有质量。
- **关注实际运行效率，而不只是缩小体积**：原生 GPU 算子覆盖 NVIDIA 与 AMD 主流消费级架构，支持 CUDA/HIP Graph 与零热路径内存分配。
- **支持在私有环境中使用，尊重用户的模型与数据**：模型以独立本地文件运行，不依赖云端回传，适合对数据隐私与离线部署有要求的环境。

---

## 需要针对你的模型做适配？

除了上述已公开的模型外，我们也面向不同硬件环境与业务场景，提供私有模型的压缩与运行适配支持（包括垂直小模型、多模态生成工作流以及更大规模的模型部署）。

如果你希望结合自身模型与硬件条件做可行性评估，可查阅 [模型定制与适配说明](docs/SERVICES_ZH.md) 并联系沟通。

---

## 开源范围与许可说明

| 模块 | 许可协议 / 条款 | 说明 |
| :--- | :--- | :--- |
| 推理适配层、C-ABI 头文件（`warpbit_abi.h`）与公开验证脚本（本仓库） | **Apache-2.0** | 可自由使用、修改与集成（详见 [`LICENSE`](LICENSE) 与 [`NOTICE`](NOTICE)）。 |
| 预编译原生推理运行库（`libwarpbit_consumer_<arch>.so`） | **免费二进制使用许可** | 通过 GitHub Releases 免费提供，用于运行官方公开发布的模型；闭源二进制，禁止反编译或商业二次打包分发。 |
| 压缩引擎与私有模型定制适配 | **闭源商业服务** | 不开源源码；按需提供定制压缩与商业授权支持。 |

使用各公开模型权重时，请同时遵守对应上游基础模型的原始许可协议及模型仓库页面上的授权说明。
