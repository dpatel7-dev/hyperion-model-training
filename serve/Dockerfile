# Hyperion's models on RunPod's API: Kepler, Hermes and Orion (every line), and the sim. No GPU needed.
# RunPod builds this from GitHub (serve/README.md): Dockerfile path serve/Dockerfile, build context: the repo's root.
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir runpod numpy huggingface_hub
# The Aegis endpoint (built with --build-arg AEGIS=1) also answers with Orion-Aegis's solver and Kepler-Aegis's quant
ARG AEGIS=0
RUN if [ "$AEGIS" = 1 ]; then pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu; fi
WORKDIR /app
# the models' own code (public; Phaethon's for its tools); their trained files come from your private Hugging Face repos when it starts
ARG MODELS_REF=main
RUN for r in Kepler Hermes Orion Phaethon; do git clone --depth 1 --branch "$MODELS_REF" "https://github.com/dpatel7-dev/$r" "$r"; done
COPY common /app/hyperion-model-training/common
COPY peachytime /app/hyperion-model-training/peachytime
COPY simulator /app/hyperion-model-training/simulator
COPY serve /app/hyperion-model-training/serve
COPY train_aegis /app/hyperion-model-training/train_aegis
COPY sim.py /app/hyperion-model-training/sim.py
ENV PYTHONUNBUFFERED=1
CMD ["python3", "-u", "/app/hyperion-model-training/serve/handler.py"]
