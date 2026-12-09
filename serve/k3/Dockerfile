# Phaethon-Aegis's own Kimi K3 worker for RunPod Serverless: llama.cpp's server (with NVIDIA GPUs: H200, B200, B300)
# and serve/k3/handler.py. Build it from the repo's top folder:
#
#     docker build -f serve/k3/Dockerfile -t YOU/hyperion-k3 .
#
# or let RunPod build it from GitHub (Serverless > New Endpoint > GitHub repo, Dockerfile path serve/k3/Dockerfile).
# If llama.cpp's main branch can't load Kimi K3 yet, build from the branch Unsloth's Kimi K3 guide names:
#     --build-arg LLAMA_CPP_REF=that-branch (and LLAMA_CPP_REPO=its repo)

FROM nvidia/cuda:12.9.1-devel-ubuntu24.04 AS build
ARG LLAMA_CPP_REPO=https://github.com/ggml-org/llama.cpp
ARG LLAMA_CPP_REF=master
RUN apt-get update && apt-get install -y --no-install-recommends git cmake build-essential ca-certificates && rm -rf /var/lib/apt/lists/*
RUN git clone --depth 1 --branch "$LLAMA_CPP_REF" "$LLAMA_CPP_REPO" /src
# 90: H200 / H100, 100: B200, 103: B300
RUN cmake -S /src -B /src/build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="90;100;103" -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release \
 && cmake --build /src/build --target llama-server -j"$(nproc)"

FROM nvidia/cuda:12.9.1-runtime-ubuntu24.04
RUN apt-get update && apt-get install -y --no-install-recommends python3 python3-pip libgomp1 ca-certificates && rm -rf /var/lib/apt/lists/*
RUN pip3 install --no-cache-dir --break-system-packages runpod huggingface_hub hf_transfer
COPY --from=build /src/build/bin/ /opt/llama/
ENV PATH=/opt/llama:$PATH LD_LIBRARY_PATH=/opt/llama:$LD_LIBRARY_PATH LLAMA_SERVER=/opt/llama/llama-server \
    HF_HUB_ENABLE_HF_TRANSFER=1 PYTHONUNBUFFERED=1
COPY serve/k3/handler.py /app/handler.py
CMD ["python3", "-u", "/app/handler.py"]
