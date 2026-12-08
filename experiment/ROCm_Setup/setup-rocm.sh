#!/usr/bin/env bash

# ----------------------------------------
# Config
# ----------------------------------------
PROJECT_NAME=$(basename "$(dirname "$PWD")")
CONTAINER_NAME="rocm-$PROJECT_NAME"

HOST_WORKSPACE=$(pwd)

PIP_CACHE_VOL="rocm-pip-cache"
HF_CACHE_VOL="rocm-hf-cache"

# Fix docker config permission noise. Use a project-local Docker config whenever
# the default config exists but may not be readable by this user/session.
if [ -z "${DOCKER_CONFIG:-}" ] && [ -e "$HOME/.docker/config.json" ]; then
  export DOCKER_CONFIG="$HOST_WORKSPACE/.docker_config"
  mkdir -p "$DOCKER_CONFIG"
  printf '{}\n' > "$DOCKER_CONFIG/config.json"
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
  -p 127.0.0.1:8000:8000 \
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
set -euo pipefail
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
set -euo pipefail
export PATH=/opt/rocm-venv/bin:\$PATH
export PIP_CACHE_DIR=/root/.cache/pip

pip config set global.cache-dir /root/.cache/pip
pip config set global.disable-pip-version-check true

pip uninstall -y torch torchvision torchaudio 2>/dev/null || true

pip download torch torchvision torchaudio \
  --index-url https://download.pytorch.org/whl/rocm7.1 \
  -d /root/.cache/pip || true

pip install --prefer-binary --no-input --progress-bar off \
  torch torchvision torchaudio \
  --index-url https://download.pytorch.org/whl/rocm7.1
"

# ----------------------------------------
# Install llama-cpp-python with ROCm support - FIXED!
# ----------------------------------------
echo "🦙 Installing llama-cpp-python with ROCm HIP support..."

docker exec "$CONTAINER_NAME" bash -c "
set -euo pipefail
export PATH=/opt/rocm-venv/bin:\$PATH
export PIP_CACHE_DIR=/root/.cache/pip

# ===== CRITICAL: ROCm 7.x uses /opt/rocm, not /opt/rocm/hip =====
export ROCM_PATH=/opt/rocm
export HIP_PATH=/opt/rocm
export HSA_OVERRIDE_GFX_VERSION=12.0.0
export CMAKE_PREFIX_PATH=/opt/rocm

# Install dependencies for llama-cpp
apt install -y --no-install-recommends \
  rocm-dev \
  rocm-libs \
  hipblas \
  hipsparse \
  rocblas \
  ninja-build \
  pkg-config

# Uninstall any existing version
/opt/rocm-venv/bin/pip uninstall -y llama-cpp-python 2>/dev/null || true

# ===== FIX: Use HIP_ROOT_DIR and correct HIP path =====
FORCE_CMAKE=1 \
CMAKE_ARGS=\"-DGGML_HIP=ON -DGGML_HIPBLAS=ON -DGGML_HIP_GRAPHS=OFF -DGGML_CUDA_GRAPHS=OFF -DCMAKE_C_COMPILER=/opt/rocm/bin/amdclang -DCMAKE_CXX_COMPILER=/opt/rocm/bin/amdclang++ -DAMDGPU_TARGETS=gfx1201 -DHIP_ROOT_DIR=/opt/rocm -DROCM_ROOT_DIR=/opt/rocm\" \
/opt/rocm-venv/bin/pip install --force-reinstall --no-cache-dir --no-binary llama-cpp-python --no-input --progress-bar off \
  llama-cpp-python

# Verify installation
/opt/rocm-venv/bin/python -c \"
import llama_cpp
from llama_cpp import llama_cpp as lib
print('✅ llama-cpp-python installed successfully')
if hasattr(lib, 'llama_supports_gpu_offload'):
    print('llama.cpp GPU offload support:', bool(lib.llama_supports_gpu_offload()))
\"

# Test GPU detection
/opt/rocm-venv/bin/python -c \"
import torch
print(f'PyTorch GPU: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'GPU: {torch.cuda.get_device_name(0)}')
\"
"

# ----------------------------------------
# Install additional Python packages for LLM work
# ----------------------------------------
echo "📦 Installing additional Python packages..."

docker exec "$CONTAINER_NAME" bash -c "
set -euo pipefail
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
set -euo pipefail
cat > /opt/rocm-venv/bin/python_wrapper.sh << 'EOF'
#!/usr/bin/env bash

# RDNA override (updated for RX 9070 XT)
export HSA_OVERRIDE_GFX_VERSION=12.0.0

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
export HIP_PATH=/opt/rocm

# Runtime belt-and-suspenders; llama.cpp HIP graphs are disabled at build time above.
export GGML_CUDA_GRAPHS=0
export GGML_HIP_GRAPHS=0

exec /opt/rocm-venv/bin/python \"\$@\"
EOF

chmod +x /opt/rocm-venv/bin/python_wrapper.sh
"

# ----------------------------------------
# Install useful Python libs
# ----------------------------------------
echo "📦 Installing Python packages..."

docker exec "$CONTAINER_NAME" bash -c "
set -euo pipefail
export PATH=/opt/rocm-venv/bin:\$PATH
export PIP_CACHE_DIR=/root/.cache/pip

pip install --prefer-binary --no-input --progress-bar off \
  numpy pandas tqdm psutil scipy scikit-learn matplotlib \
  jupyter ipykernel
"

# ----------------------------------------
# Temporary commands for this session
# ----------------------------------------
echo "🔧 Setting up temporary aliases for this session..."

# Keep existing ROCm Python behavior for general scripts. The authenticated
# AgentIShip API has a fixed non-root service identity requirement.
unalias rocm-python 2>/dev/null || true
rocm-python() {
    local service_user=()
    local arg
    case "${1:-}" in
        AgentIShip/agentiship.py|./AgentIShip/agentiship.py|/workspace/AgentIShip/agentiship.py)
            for arg in "$@"; do
                if [[ "$arg" == --serve ]]; then
                    service_user=(-u ubuntu)
                    break
                fi
            done
            ;;
    esac
    docker exec -it "${service_user[@]}" -w /workspace "$CONTAINER_NAME" \
        /opt/rocm-venv/bin/python_wrapper.sh "$@"
}
alias rocm-jupyter="docker exec -w /workspace $CONTAINER_NAME /opt/rocm-venv/bin/python_wrapper.sh -m jupyter notebook --ip=0.0.0.0 --port=8888 --no-browser --allow-root --NotebookApp.token='' --NotebookApp.password=''"
alias rocm-pip="docker exec -w /workspace $CONTAINER_NAME /opt/rocm-venv/bin/pip"
alias rocm-bash="docker exec -it $CONTAINER_NAME bash"

echo "✅ Aliases set:"
type rocm-python >/dev/null 2>&1 && echo "  rocm-python ✓" || echo "  rocm-python ✗"
alias rocm-jupyter 2>/dev/null && echo "  rocm-jupyter ✓" || echo "  rocm-jupyter ✗"
alias rocm-pip 2>/dev/null && echo "  rocm-pip ✓" || echo "  rocm-pip ✗"
alias rocm-bash 2>/dev/null && echo "  rocm-bash ✓" || echo "  rocm-bash ✗"

# ----------------------------------------
# Test PyTorch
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
# Test llama-cpp-python GPU support
# ----------------------------------------
echo "🧪 Testing llama-cpp-python GPU support..."

docker exec "$CONTAINER_NAME" /opt/rocm-venv/bin/python_wrapper.sh - << 'EOF'
try:
    import llama_cpp
    from llama_cpp import llama_cpp as llama_cpp_lib
    print("✅ llama-cpp-python imported successfully")
    
    from llama_cpp import Llama
    print("✅ Llama class available")
    if hasattr(llama_cpp_lib, "llama_supports_gpu_offload"):
        supports_gpu = bool(llama_cpp_lib.llama_supports_gpu_offload())
        print(f"llama.cpp GPU offload support: {supports_gpu}")
        if not supports_gpu:
            raise RuntimeError("llama-cpp-python was installed without GPU offload support")
    
    # Check if GPU is available in llama-cpp
    import torch
    if torch.cuda.is_available():
        print(f"✅ GPU available for llama-cpp: {torch.cuda.get_device_name(0)}")
    else:
        print("⚠️  No GPU detected for llama-cpp")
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
echo "Model API: http://127.0.0.1:8000"
echo ""
echo "Installed LLM packages:"
echo "  - PyTorch ROCm"
echo "  - llama-cpp-python (ROCm/HIP with gfx1200 support)"
echo "  - transformers, accelerate, bitsandbytes"
echo "  - sentencepiece, tokenizers, huggingface-hub"
echo ""
