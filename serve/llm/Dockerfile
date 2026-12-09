# Hyperion's language-model worker for RunPod Serverless: vLLM, serve/llm/handler.py and peachytime (the preloader).
# One image for every big model: the endpoint's LLM_PRESET says which (kimi-k3, the default: the full Kimi K3 on
# 8 B300s; or phaethon-nyx, phaethon-code-nyx, phaethon-aether, phaethon-code-aether). Build it from the repo's top
# folder:
#
#     docker build -f serve/llm/Dockerfile -t YOU/hyperion-llm .
#
# or let RunPod build it from GitHub (Serverless > New Endpoint > GitHub repo, Dockerfile path serve/llm/Dockerfile).
# vllm/vllm-openai:kimi-k3 is vLLM's image with Kimi K3 support. It's built for CUDA 13, so the endpoint's
# "Allowed CUDA versions" must be 13.0 or newer. For Nyx's or Aether's models only, any recent vLLM image works too:
#     --build-arg VLLM_IMAGE=vllm/vllm-openai:latest
# (Unsloth's 2-bit Kimi K3 on llama.cpp is Dockerfile.llama instead.)

ARG VLLM_IMAGE=vllm/vllm-openai:kimi-k3
FROM ${VLLM_IMAGE}
RUN python3 -m pip install --no-cache-dir runpod huggingface_hub hf_transfer
WORKDIR /app
COPY peachytime /app/peachytime
COPY serve/llm/handler.py /app/serve/llm/handler.py
ENV PYTHONUNBUFFERED=1 LLM_PRESET=kimi-k3 HF_HUB_ENABLE_HF_TRANSFER=1
ENTRYPOINT []
CMD ["python3", "-u", "/app/serve/llm/handler.py"]
