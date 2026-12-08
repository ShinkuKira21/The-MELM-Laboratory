#!/usr/bin/env bash

# ----------------------------------------
# Config
# ----------------------------------------
PROJECT_NAME=$(basename "$(dirname "$PWD")")
CONTAINER_NAME="rocm-$PROJECT_NAME"

HOST_WORKSPACE=$(pwd)

PIP_CACHE_VOL="rocm-pip-cache"
HF_CACHE_VOL="rocm-hf-cache"

# Fix docker config permission noise
if [ -e "$HOME/.docker/config.json" ] && [ ! -r "$HOME/.docker/config.json" ]; then
  export DOCKER_CONFIG="$HOST_WORKSPACE/.docker_config"
  mkdir -p "$DOCKER_CONFIG"
fi

docker volume create "$PIP_CACHE_VOL" >/dev/null
docker volume create "$HF_CACHE_VOL" >/dev/null

# ----------------------------------------
# Clean old container
# ----------------------------------------
echo "🧹 Cleaning old container..."
docker stop "$CONTAINER_NAME" 2>/dev/null || true
docker rm "$CONTAINER_NAME" 2>/dev/null || true

# ----------------------------------------
# Start container
# ----------------------------------------
echo "🚀 Starting ROCm container..."
docker run -d \
  --name "$CONTAINER_NAME" \
  --cpuset-cpus=0-15 \
  --device=/dev/kfd \
  --device=/dev/dri \
  --group-add=video \
  --group-add=render \
  --ipc=host \
  -p 8888:8888 \
  -v "$HOST_WORKSPACE":/workspace \
  -v "$PIP_CACHE_VOL":/root/.cache/pip \
  -v "$HF_CACHE_VOL":/root/.cache/huggingface \
  -v /mnt/ext_drives/M2Drive/.docker/volumes/rocm-hf-cache:/mnt/ext_drives/M2Drive/.docker/volumes/rocm-hf-cache \
  -v /mnt/ext_drives/ExternalStorage/.docker/volumes/rocm-hf-cache:/mnt/ext_drives/ExternalStorage/.docker/volumes/rocm-hf-cache \
  -w /workspace \
  rocm/dev-ubuntu-24.04:7.1.1-complete \
  sleep infinity

sleep 3

# ----------------------------------------
# Install Python (clean, no PPA)
# ----------------------------------------
echo "🐍 Setting up Python venv..."

docker exec "$CONTAINER_NAME" bash -c "
export DEBIAN_FRONTEND=noninteractive

apt update &&
apt install -y --no-install-recommends \
  python3 \
  python3-venv \
  python3-dev \
  python3-pip \
  build-essential \
  cmake \
  git &&

python3 -m venv /opt/rocm-venv &&

/opt/rocm-venv/bin/python -m pip install --upgrade pip setuptools wheel
"

# ----------------------------------------
# Install PyTorch ROCm (cached + optimized)
# ----------------------------------------
echo "📦 Installing PyTorch ROCm..."

docker exec "$CONTAINER_NAME" bash -c "
export PATH=/opt/rocm-venv/bin:\$PATH
export PIP_CACHE_DIR=/root/.cache/pip

pip config set global.cache-dir /root/.cache/pip
pip config set global.disable-pip-version-check true

pip uninstall -y torch torchvision torchaudio 2>/dev/null || true

# Optional: prewarm cache (first run only helps future runs)
pip download torch torchvision torchaudio \
  --index-url https://download.pytorch.org/whl/rocm7.1 \
  -d /root/.cache/pip || true

pip install --prefer-binary --no-input --progress-bar off \
  torch torchvision torchaudio \
  --index-url https://download.pytorch.org/whl/rocm7.1
"

# ----------------------------------------
# Install llama-cpp-python with ROCm support
# ----------------------------------------
echo "🦙 Installing llama-cpp-python with ROCm support..."

docker exec "$CONTAINER_NAME" bash -c "
export PATH=/opt/rocm-venv/bin:\$PATH
export PIP_CACHE_DIR=/root/.cache/pip

# Set ROCm paths
export ROCM_PATH=/opt/rocm
export HIP_PATH=/opt/rocm/hip

# Install dependencies for llama-cpp
apt install -y --no-install-recommends \
  rocm-dev \
  rocm-libs \
  hipblas \
  hipsparse \
  rocblas

# Install llama-cpp-python with ROCm HIPBLAS support
CMAKE_ARGS=\"-DGGML_HIPBLAS=ON -DCMAKE_C_COMPILER=/opt/rocm/bin/amdclang -DCMAKE_CXX_COMPILER=/opt/rocm/bin/amdclang++\" \
pip install --prefer-binary --no-input --progress-bar off \
  llama-cpp-python

# Verify installation
python -c \"import llama_cpp; print('✅ llama-cpp-python installed successfully')\"
"

# ----------------------------------------
# Install additional Python packages for LLM work
# ----------------------------------------
echo "📦 Installing additional Python packages..."

docker exec "$CONTAINER_NAME" bash -c "
export PATH=/opt/rocm-venv/bin:\$PATH
export PIP_CACHE_DIR=/root/.cache/pip

pip install --prefer-binary --no-input --progress-bar off \
  transformers \
  accelerate \
  bitsandbytes \
  sentencepiece \
  tokenizers \
  huggingface-hub \
  python-dotenv \
  scipy \
  protobuf
"

# ----------------------------------------
# Python wrapper (FIXED NAME)
# ----------------------------------------
echo "🔧 Creating ROCm Python wrapper..."

docker exec "$CONTAINER_NAME" bash -c "
cat > /opt/rocm-venv/bin/python_wrapper.sh << 'EOF'
#!/usr/bin/env bash

# RDNA override
export HSA_OVERRIDE_GFX_VERSION=12.0.1

# Ensure GPU selection
if [ -z \"\${HIP_VISIBLE_DEVICES:-}\" ] && [ -z \"\${ROCR_VISIBLE_DEVICES:-}\" ]; then
  export ROCR_VISIBLE_DEVICES=0
fi

# Memory tuning
if [ -z \"\${PYTORCH_HIP_ALLOC_CONF:-}\" ]; then
  export PYTORCH_HIP_ALLOC_CONF=\"garbage_collection_threshold:0.6,max_split_size_mb:128\"
fi

# ROCm paths for llama-cpp
export ROCM_PATH=/opt/rocm
export HIP_PATH=/opt/rocm/hip

exec /opt/rocm-venv/bin/python \"\$@\"
EOF

chmod +x /opt/rocm-venv/bin/python_wrapper.sh
"

# ----------------------------------------
# Install useful Python libs
# ----------------------------------------
echo "📦 Installing Python packages..."

docker exec "$CONTAINER_NAME" bash -c "
export PATH=/opt/rocm-venv/bin:\$PATH
export PIP_CACHE_DIR=/root/.cache/pip

pip install --prefer-binary --no-input --progress-bar off \
  numpy pandas tqdm psutil scipy scikit-learn matplotlib \
  jupyter ipykernel
"

# ----------------------------------------
# Temporary aliases (UNCHANGED STRUCTURE)
# ----------------------------------------
echo "🔧 Setting up temporary aliases for this session..."

alias rocm-python="docker exec -it -w /workspace $CONTAINER_NAME /opt/rocm-venv/bin/python_wrapper.sh"
alias rocm-jupyter="docker exec -w /workspace $CONTAINER_NAME /opt/rocm-venv/bin/python_wrapper.sh -m jupyter notebook --ip=0.0.0.0 --port=8888 --no-browser --allow-root --NotebookApp.token='' --NotebookApp.password=''"
alias rocm-pip="docker exec -w /workspace $CONTAINER_NAME /opt/rocm-venv/bin/pip"
alias rocm-bash="docker exec -it $CONTAINER_NAME bash"

echo "✅ Aliases set:"
alias rocm-python 2>/dev/null && echo "  rocm-python ✓" || echo "  rocm-python ✗"
alias rocm-jupyter 2>/dev/null && echo "  rocm-jupyter ✓" || echo "  rocm-jupyter ✗"
alias rocm-pip 2>/dev/null && echo "  rocm-pip ✓" || echo "  rocm-pip ✗"
alias rocm-bash 2>/dev/null && echo "  rocm-bash ✓" || echo "  rocm-bash ✗"

# ----------------------------------------
# Test (UNCHANGED, but now works)
# ----------------------------------------
echo "🧪 Testing PyTorch..."

docker exec "$CONTAINER_NAME" /opt/rocm-venv/bin/python_wrapper.sh - << 'EOF'
import torch

print(f"PyTorch: {torch.__version__}")
print(f"ROCm available: {torch.cuda.is_available()}")

if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    x = torch.randn(3,3).cuda()
    print(f"Tensor device: {x.device}")
else:
    print("❌ GPU not detected")
    exit(1)
EOF

# ----------------------------------------
# Test llama-cpp-python
# ----------------------------------------
echo "🧪 Testing llama-cpp-python..."

docker exec "$CONTAINER_NAME" /opt/rocm-venv/bin/python_wrapper.sh - << 'EOF'
try:
    import llama_cpp
    print("✅ llama-cpp-python imported successfully")
    
    # Check if we can create a basic instance (without loading a model)
    from llama_cpp import Llama
    print("✅ Llama class available")
except Exception as e:
    print(f"❌ llama-cpp-python test failed: {e}")
    exit(1)
EOF

# ----------------------------------------
# Done
# ----------------------------------------
echo ""
echo "========================================"
echo "✅ CLEAN ROCm ENV READY"
echo "========================================"
echo ""
echo "Use:"
echo "  rocm-python script.py"
echo "  rocm-jupyter"
echo "  rocm-pip install <pkg>"
echo "  rocm-bash"
echo ""
echo "Jupyter: http://localhost:8888"
echo ""
echo "Installed LLM packages:"
echo "  - PyTorch ROCm"
echo "  - llama-cpp-python (ROCm/HIPBLAS)"
echo "  - transformers, accelerate, bitsandbytes"
echo "  - sentencepiece, tokenizers, huggingface-hub"
echo ""