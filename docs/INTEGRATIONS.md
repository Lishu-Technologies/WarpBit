# WarpBit v0.7 Developer & Ecosystem Integrations Guide

This guide covers the developer-facing integration layer: CLI model management (`models` / `pull` / `serve`), OpenAI-compatible platform integrations (Dify, Open WebUI, LangChain, LlamaIndex, Cursor), Docker deployment, and the **Third-Party Hardware Backend Plugin ABI (`warpbit.backends`)**.

---

## 1. Agent-First CLI Flow (`doctor` → `models` → `pull` → `run` / `serve`)

```bash
# Machine-readable hardware & VRAM diagnostics (auto-recommends fitting models)
warpbit doctor --json

# List all 29 official checkpoints with short aliases & VRAM requirements
warpbit models
warpbit models --category flagship

# Download from ModelScope (fast in China) or HuggingFace
warpbit pull qwen3.8-27b --source ms
# warpbit pull qwen3.8-27b --source hf

# One-shot prompt execution for scripts & AI Agents (supports stdin piping & --json)
warpbit run qwen3.8-27b "Explain Rand-Sign H_128 in two sentences." --json
echo "Write a binary search in Python." | warpbit run qwen3.8-27b --max-tokens 256

# Launch OpenAI-compatible vLLM API server (supports aliases, --auto-pull, --api-key, --served-model-name)
warpbit serve qwen3.8-27b --auto-pull --source ms --host 0.0.0.0 --port 8000 --max-model-len 4096

# Preview the resolved launch command without starting the server
warpbit serve qwen3.8-27b --port 8000 --served-model-name warpbit-27b --print-cmd
```

---

## 2. Calling WarpBit from External Apps & Frameworks

Once `warpbit serve` is running on `http://localhost:8000/v1`, any OpenAI-compatible client works immediately:

### A. OpenAI Python SDK
```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="not-needed")
resp = client.chat.completions.create(
    model="Qwen3.8-27B-WarpBit-v6",
    messages=[{"role": "user", "content": "Explain Rand-Sign H_128 in two sentences."}],
    temperature=0.2,
)
print(resp.choices[0].message.content)
```

### B. LangChain / LlamaIndex
```python
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(
    base_url="http://localhost:8000/v1",
    api_key="not-needed",
    model="Qwen3.8-27B-WarpBit-v6",
)
print(llm.invoke("Write a Python binary search function.").content)
```

### C. Dify · Open WebUI · Cursor · Cherry Studio · n8n
- **Provider**: OpenAI-API-Compatible / Custom OpenAI
- **Base URL**: `http://<server-ip>:8000/v1`
- **API Key**: any non-empty placeholder string (or pass `--api-key <secret>` to `warpbit serve`)
- **Model Name**: exact checkpoint folder name or served model name (`--served-model-name warpbit-27b`)

---

## 3. Docker Deployment

```bash
# Build and serve Qwen3.8-27B (12 GB GPU) via Docker Compose
CUDA_ARCH=sm_86 WARPBIT_MODEL=qwen3.8-27b WARPBIT_MIRROR=ms \
  docker compose -f docker/docker-compose.yml up --build
```

For AMD ROCm / Hygon HIP environments, build `docker/Dockerfile.rocm` with `--build-arg ROCM_ARCH=gfx1100` (or `gfx936`).

---

## 4. Third-Party Hardware Backend Plugin ABI (`warpbit.backends`)

Hardware vendors, research groups, and commercial extension packages (such as `warpbit-ascend`, `warpbit-dcu-pro`, `warpbit-maca`, `warpbit-corex`, or `warpbit-musa`) can plug native kernels into WarpBit **without modifying open-source core**.

### Step 1: Implement `WarpBitBackend`
```python
from warpbit.backends import BackendCapabilities, WarpBitBackend


class MyAcceleratorBackend(WarpBitBackend):
    @property
    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            name="my_npu",
            vendor="My Silicon Corp",
            device_type="npu",
            supports_h4=True,
            supports_v7_ep=True,
            is_commercial=True,
            version="1.0.0",
        )

    def is_available(self) -> bool:
        return True  # Probe your runtime / driver here

    def device_summary(self) -> str:
        return "MyNPU-910 (64 GiB)"


def create_backend() -> WarpBitBackend:
    return MyAcceleratorBackend()
```

### Step 2: Expose via Python Entry Point (`pyproject.toml`)
```toml
[project.entry-points."warpbit.backends"]
my_npu = "my_warpbit_plugin.backend:create_backend"
```

### Step 3: Verify Auto-Discovery
```bash
warpbit backends          # Lists built-in + installed third-party backends
WARPBIT_BACKEND=my_npu warpbit doctor
```
