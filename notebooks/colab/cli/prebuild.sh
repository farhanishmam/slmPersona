#!/bin/bash
# Clone the pinned code and build the locked venv (same commands as colab_campaign.py setup).
set -euo pipefail
unset PYTHONPATH PYTHONHOME PYTHONSTARTUP MPLBACKEND
cd /content
rm -rf /content/venv /content/venv.ready
if [ ! -d /content/slmPersona/.git ]; then
  git clone --quiet --branch pipeline/matrix-fix-reruns /content/slmPersona.bundle /content/slmPersona
  git -C /content/slmPersona remote set-url origin https://github.com/farhanishmam/slmPersona.git
fi
git -C /content/slmPersona fetch --quiet /content/slmPersona.bundle pipeline/matrix-fix-reruns
git -C /content/slmPersona checkout --quiet f424ceee5f6f5bd6fc1e6a25775a169cdd46a2db
git -C /content/slmPersona rev-parse HEAD
git -C /content/slmPersona status --porcelain
python3 -m pip install --quiet uv==0.11.19
python3 -m uv venv /content/venv --python 3.12.13
python3 -m uv pip sync --require-hashes --python /content/venv/bin/python /content/slmPersona/container/requirements.lock
/content/venv/bin/python -c "import sys; print(sys.version)"
touch /content/venv.ready
echo PREBUILD_DONE
