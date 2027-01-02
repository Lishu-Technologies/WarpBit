![WarpBit 品牌首屏封面](assets/hero_banner.png)

<div align="center">

<img src="assets/warpbit_logo.png" alt="WarpBit Logo" width="68" />

# WarpBit

**让旗舰级文本、视频、图像与音乐大模型在普通消费级显卡上高效运行**

[![License](https://img.shields.io/badge/License-Apache--2.0-16a34a.svg)](LICENSE)
[![Models](https://img.shields.io/badge/已上线模型-5_款旗舰-2563eb.svg)](#可体验的模型)
[![ComfyUI](https://img.shields.io/badge/ComfyUI-一键部署节点-10b981.svg)](#快速上手)
[![Platforms](https://img.shields.io/badge/平台支持-Windows_%7C_Linux-0ea5e9.svg)](https://github.com/Lishu-Technologies/WarpBit/releases)
[![NVIDIA](https://img.shields.io/badge/NVIDIA-RTX_20%E2%80%9350_系-76b900.svg)](#支持的消费级显卡)
[![AMD](https://img.shields.io/badge/AMD-RX_7000_%26_9000_系-ed1c24.svg)](#支持的消费级显卡)
[![Portal](https://img.shields.io/badge/官方门户-lishudijun.com-8A2BE2.svg)](https://lishudijun.com/)

[English](README.md) · [简体中文](README_ZH.md)

[眼见为实对比](#眼见为实同种子原版-bf16-vs-warpbit) · [可体验的模型](#可体验的模型) · [快速上手](#快速上手) · [支持的显卡](#支持的消费级显卡) · [定制与适配](docs/SERVICES_ZH.md) · [官方门户](https://lishudijun.com/)

</div>

---

## 为什么选择 WarpBit？

本地部署大语言模型和多模态生成模型，真正的瓶颈往往不是算力，而是**显存容量与显存带宽**。

WarpBit 将旗舰级文本、视觉、视频、图像与 48 kHz 音乐模型的体积压缩 **53%–76%**，同时在画质、听感与推理能力上尽量保持接近原版 BF16；配套 **Apache-2.0** 轻量运行适配层与 **ComfyUI 一键节点**，首次运行自动拉取对应 Windows / Linux 预编译原生运行库，全兼容 **NVIDIA** 与 **AMD** 消费级显卡。

> [!TIP]
> **零 C++/CUDA 手动编译。** 只需把本仓库克隆进 `ComfyUI/custom_nodes/ComfyUI-WarpBit`（或执行 `pip install -e .`），系统会自动识别你的显卡，并从 [GitHub Releases](https://github.com/Lishu-Technologies/WarpBit/releases) 拉取经 SHA-256 校验的原生运行库。

---

## 眼见为实：同种子原版 BF16 vs WarpBit

### 1. 视频生成 — Wan2.2-I2V-A14B（单张 24 GB 卡双 14B 专家常驻）

*左：官方原版 BF16（20 步） · 右：WarpBit 4b + 8 步 LoRA（双专家共 `13.41 GiB`，同种子 `832×480 × 49f`）*

| 电影人像（逆光发丝与皮肤质感） | 赛博雨夜（暗部霓虹与水面反射） |
| :---: | :---: |
| ![Wan2.2 人像并排对比](https://huggingface.co/Jugan1996/Wan2.2-I2V-A14B-WarpBit-4b-GGUF/resolve/main/assets/hero_1_portrait_bf16_vs_warpbit4b.gif) | ![Wan2.2 赛博雨夜并排对比](https://huggingface.co/Jugan1996/Wan2.2-I2V-A14B-WarpBit-4b-GGUF/resolve/main/assets/hero_2_cyberpunk_bf16_vs_warpbit4b.gif) |

### 2. 图像生成 — Z-Image-Turbo（300% 局部像素放大 · 同种子 9 步）

*左：官方原版 BF16（`11.46 GiB` 主干） · 右：WarpBit 6.5b（`4.84 GiB` 主干，实测 **`96%–99%`** 原版速度）*

| 中英双语海报文字边缘 | 逆光人像（眼部与发丝） | 玻璃香水瓶反射与微标签 |
| :---: | :---: | :---: |
| ![海报 300% 局部对比](https://huggingface.co/Jugan1996/Z-Image-Turbo-WarpBit-6.5b-GGUF/resolve/main/assets/zoom300_1_bilingual_poster.png) | ![人像 300% 局部对比](https://huggingface.co/Jugan1996/Z-Image-Turbo-WarpBit-6.5b-GGUF/resolve/main/assets/zoom300_2_portrait_macro.png) | ![香水瓶 300% 局部对比](https://huggingface.co/Jugan1996/Z-Image-Turbo-WarpBit-6.5b-GGUF/resolve/main/assets/zoom300_3_perfume_product.png) |

### 3. 显存压缩幅度与 6 代消费级显卡实测效率

![WarpBit 显存压缩与消费级显卡效率实测](assets/showcase_vram_speed.png)

---

## 可体验的模型

以下实测数据均采集于 **NVIDIA L4（24 GB 消费级架构）**。点击任意模型名可查看完整评测图表、48 kHz 试听播放器与现成 ComfyUI 工作流。

| 模型 | 体积与显卡门槛 | 实测速度 | 质量表现 | 获取方式 |
| :--- | :--- | :--- | :--- | :---: |
| **[Qwen4-35B-A3B](model_cards/Qwen4-35B-A3B-3.25b.md)**<br>*文本 + 视觉（MoE）* | `25.2 GiB`（省 `76%`）<br>16–24 GB 显卡（占 `15.7 GiB` 显存） | **`27.1 tok/s`** 解码<br>`1,493 tok/s` 预填充 | GSM8K `92.5%` · HumanEval `84.2%`<br>自带 `480 MiB` 视觉塔 | [HF](https://huggingface.co/Jugan1996/Qwen4-35B-A3B-WarpBit-3.25b-GGUF) · [魔搭](https://modelscope.cn/models/jugan96/Qwen4-35B-A3B-WarpBit-3.25b-GGUF) |
| **[Qwen3.8-27B](model_cards/Qwen3.8-27B-2.5b.md)**<br>*文本 + 视觉（Dense）* | 64 层骨干仅 **`7.75 GiB`**（完整文件 `12.7 GiB`，省 `75%`）<br>**12 GB 显卡可跑**（词表放 CPU 含视觉塔峰值 `9.96 GiB`；全显存 `13.3 GiB`） | **`14.8 tok/s`** 解码<br>`669 tok/s` 预填充 | 数学与原版一致率 `94.1%`<br>看图任务 `4/4` 逐字一致（`308 MiB`） | [HF](https://huggingface.co/Jugan1996/Qwen3.8-27B-WarpBit-2.5b-GGUF) · [魔搭](https://modelscope.cn/models/jugan96/Qwen3.8-27B-WarpBit-2.5b-GGUF) |
| **[Wan2.2-I2V-A14B](model_cards/Wan2.2-I2V-A14B-4b.md)**<br>*双 14B 视频生成* | 双专家共 `13.4 GiB`（省 `75%`）<br>24 GB 双常驻 / 16 GB 单专家 | **`26.7 秒/步`**（`480P×49f`）<br>支持 8 步零合并 LoRA | 肉眼观感接近原版 BF16<br>附带 ComfyUI 一键工作流 | [HF](https://huggingface.co/Jugan1996/Wan2.2-I2V-A14B-WarpBit-4b-GGUF) · [魔搭](https://modelscope.cn/models/jugan96/Wan2.2-I2V-A14B-WarpBit-4b-GGUF) |
| **[Z-Image-Turbo](model_cards/Z-Image-Turbo-6.5b.md)**<br>*6B 旗舰图像生成* | `4.8 GiB`（主干省 `58%`）<br>8 GB 可跑主干 / 16 GB 全链免卸载 | **`14.7 秒`**（`1024×1024`）<br>原版 **`96%–99%`** 速度 | 高频细节保留 `99.5%`<br>中英文字不糊、皮肤自然、玻璃通透 | [HF](https://huggingface.co/Jugan1996/Z-Image-Turbo-WarpBit-6.5b-GGUF) · [魔搭](https://modelscope.cn/models/jugan96/Z-Image-Turbo-WarpBit-6.5b-GGUF) |
| **[ACE-Step 1.5 XL](model_cards/ACE-Step-1.5-XL-Turbo-7.35b.md)**<br>*48 kHz 立体声音乐* | `3.7 GiB`（省 `53%`）<br>6–8 GB 普通显卡可跑 | **`0.90 秒`** 出 20 秒立体声<br>`22 倍` 实时速度 | `CLAP 0.993` · 咬字差异 `1.9%–7.4%`<br>高频空气感、混响尾音与声场完整 | [HF](https://huggingface.co/Jugan1996/ACE-Step-1.5-XL-Turbo-WarpBit-7.35b-GGUF) · [魔搭](https://modelscope.cn/models/jugan96/ACE-Step-1.5-XL-Turbo-WarpBit-7.35b-GGUF) |

> [!NOTE]
> **低显存自动分层加载说明**：上表推荐显存为全显存常驻全速口径，保持不变。对于视频 / 图像 / 音乐模型（`Wan2.2`、`Z-Image-Turbo`、`ACE-Step`），当空闲显存不足以容纳“模型 + 激活余量”时，`ComfyUI-WarpBit`（默认 `memory_mode: auto`）会**自动切换为双缓冲锁页内存按层流式加载**（加载时读 1 次进 pinned-RAM → 推理每步经 PCIe DMA 异步搬入 GPU 2 槽暂存区），**避免 OOM 但生成速度会降低**。对于大模型，当前已支持 `PLE` 零拷贝 `mmap` 与 `embed`/`lm_head` CPU 分块流式（同样显存更低、速度略降）；`Qwen4` 路由专家动态热/冷换入将在后续原生运行库版本补齐。

> [!NOTE]
> **评测口径说明**：`Qwen4-35B-A3B` 的 `HumanEval`（164 题）、`ARC-Challenge`（1,172 题）与 `GPQA-Diamond`（198 题）为全量集实测；`GSM8K`（200 题）与 `MMLU-Pro`（420 题）为固定样本子集，均通过标准 `lm-evaluation-harness` 实测。

---

## 快速上手

### 方式一 · ComfyUI 一键安装（视频 / 图像 / 音乐）

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/Lishu-Technologies/WarpBit.git ComfyUI-WarpBit
```

1. 重启 ComfyUI，将任意 WarpBit `.gguf` 模型放入 `ComfyUI/models/unet/`。
2. 从上方模型卡下载现成工作流 `.json`（覆盖 `Wan2.2`、`Z-Image-Turbo`、`ACE-Step`），直接拖进 ComfyUI 画布点击 **Queue Prompt** 即可出片。
3. 首次加载时 `WarpBitLoaderGGUF` 会自动识别系统与显卡（Windows / Linux · NVIDIA / AMD）并下载经 SHA-256 校验的原生运行库。

### 方式二 · 本地大模型对话与 OpenAI 兼容服务（`warpbit-chat` / `warpbit-serve`）

在 Windows 与 Linux 的 NVIDIA / AMD 消费级显卡上直接运行 `Qwen3.8-27B`（**12 GB 显卡自动将词表放 CPU 内存即可流畅运行**）或 `Qwen4-35B-A3B`——**免装 `fla`、免装 `causal-conv1d`、零 C++ 编译**：

```bash
git clone https://github.com/Lishu-Technologies/WarpBit.git
cd WarpBit && pip install -e ".[llm]"

# 终端对话（首次运行自动拉取 SHA-256 校验的 v1.1.1 原生运行库，并自动识别同目录 mmproj-*.gguf）
warpbit-chat --model /path/to/Qwen3.8-27B-WarpBit-T-2.5b.gguf

# 多模态看图问答（自动挂载配套 mmproj 视觉塔）
warpbit-chat --model /path/to/Qwen3.8-27B-WarpBit-T-2.5b.gguf --image photo.png --prompt "描述这张图的内容"

# 或一键启动本地 OpenAI 兼容接口（/v1/chat/completions，支持纯文本与 image_url 看图）
warpbit-serve --model /path/to/Qwen3.8-27B-WarpBit-T-2.5b.gguf --port 8000
```

### 方式三 · Python 适配层与独立验真

```python
from warpbit_runtime import ConsumerRuntime

with ConsumerRuntime() as rt:  # 自动识别显卡并加载对应原生运行库
    info = rt.device_info()
    print(f"当前显卡: {info.device_name} ({info.backend})")
    rt.selftest()
    rt.llm_selftest()
```

在自己的显卡上独立核对精度与带宽表现：

```bash
warpbit-verify --check-bandwidth --json report.json
```

---

## 支持的消费级显卡

预编译原生运行库覆盖 **Windows x64** 与 **Linux / WSL2** 下的 **6 代主流消费级显卡**：

| 显卡分档 | 已实测消费级显卡 | 推荐运行模型 |
| :--- | :--- | :--- |
| **入门档（`6–12 GB`）** | NVIDIA RTX 20 / 30 / 40 系（`RTX 2080 Ti`、`RTX 3060 12G`、`RTX 4070 12G`） | **`Qwen3.8-27B`**（含视觉塔峰值 `9.96 GiB`）、`ACE-Step` 48 kHz 音乐、`Z-Image-Turbo` 主干 |
| **主流档（`16 GB`）** | NVIDIA RTX 40 / 50 系 · AMD Radeon RX 9000（`RX 9070 XT`） | `Qwen3.8-27B`（全显存 `13.3 GiB`）、`Qwen4-35B-A3B`（配合内存映射）、`Z-Image` 全流程、`Wan2.2` 单专家 |
| **旗舰档（`24–32 GB`）** | NVIDIA RTX 4090 / 5090 / L4 · AMD Radeon RX 7000（`RX 7900 XTX`） | **全部 5 款旗舰模型全开**，支持 `Wan2.2` 双 14B 专家 + 双 8 步 LoRA 同卡常驻 |

<details>
<summary><b>展开查看底层工程硬件矩阵（架构代号、实测带宽 GB/s 与 Release 二进制对应）</b></summary>

完整分档实测数据与零寄存器溢出校验详见 [docs/HARDWARE_SUPPORT.md](docs/HARDWARE_SUPPORT.md)。

| 真机实测显卡 | 架构 | 工具链 | 实测带宽上限 | 有效反量化速度（占比） | 对应发布库 |
| :--- | :---: | :--- | :---: | :---: | :--- |
| **NVIDIA RTX 2080 Ti** | `sm_75` | CUDA 12.8 | `543 GB/s` | **478–491 GB/s**（`88%–93%`） | `win64.dll` / `sm_75.so` |
| **NVIDIA RTX 3060** | `sm_86` | CUDA 12.8 | `334 GB/s` | **327–329 GB/s**（`98%–99%`） | `win64.dll` / `sm_86.so` |
| **NVIDIA RTX 4090** | `sm_89` | CUDA 12.8 | `913 GB/s` | **852–860 GB/s**（`91%–94%`） | `win64.dll` / `sm_89.so` |
| **NVIDIA RTX 5090** | `sm_120` | CUDA 12.8 | `~1,460 GB/s` | **1,378–1,425 GB/s**（`93%–98%`） | `win64.dll` / `sm_120.so` |
| **AMD RX 7900 XTX** | `gfx1100` | ROCm 7.2 / HIP 6.4 | `~834 GB/s` | **606–649 GB/s**（`73%–78%`） | `hip_win64.dll` / `gfx1100.so` |
| **AMD RX 9070 XT** | `gfx1201` | ROCm 7.2 / HIP 6.4 | `616 GB/s` | **531–549 GB/s**（`86%–90%`） | `hip_win64.dll` / `gfx1201.so` |

</details>

---

## 需要针对你的私有模型做适配？

除上述 5 款公开模型外，**离枢科技（Lishu Technologies）** 面向垂直小模型（1B–35B）、商业多模态工作流与百亿/千亿级私有化部署，提供按业务指标验收的定制压缩与硬件适配支持。

- **官方门户**：[https://lishudijun.com/](https://lishudijun.com/)
- **定制范围与联系方式**：[模型定制与适配说明](docs/SERVICES_ZH.md)

> [!IMPORTANT]
> **隐私与开源边界说明**：所有模型均在本地离线运行，零遥测、零云端回传。本仓库中的推理适配层、ComfyUI 节点、C-ABI 头文件（`csrc/include/warpbit_abi.h`）及验真脚本采用 **Apache-2.0** 协议开源（见 [`LICENSE`](LICENSE)）；GitHub Releases 提供的预编译原生运行库可免费用于运行官方公开模型（闭源二进制，详见 [`NOTICE`](NOTICE)）；底层压缩引擎为闭源商业技术。
