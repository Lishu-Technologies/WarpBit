"""Auto-loaded Python sitecustomize hook that activates WarpBit inside vLLM worker processes."""

from warpbit.vllm_plugin import install_vllm_patch

install_vllm_patch()
