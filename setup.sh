#!/usr/bin/env bash
# Get everything ready on a fresh machine (a RunPod pod, a mini PC): the model repos next to this one, and
# the Python packages. Run it from this folder:  bash setup.sh
set -e
cd "$(dirname "$0")"
for repo in Kepler Hermes Orion Phaethon Phaetheon-Code; do
  if [ -d "../$repo" ]; then
    echo "== $repo is there: updating it"
    git -C "../$repo" pull --ff-only || true
  else
    echo "== getting $repo"
    git clone "https://github.com/dpatel7-dev/$repo" "../$repo"
  fi
done
echo "== Python packages"
python3 -m pip install -q -r requirements.txt
python3 - <<'PY'
import torch
print('PyTorch %s; GPU: %s' % (torch.__version__, torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none (CPU only)'))
PY
echo "Ready. See the README for what to run next."
