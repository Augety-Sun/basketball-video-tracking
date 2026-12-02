#!/usr/bin/env bash
set -euo pipefail
cd "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source scripts/activate_project.sh
export MAX_JOBS=4
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export TORCH_CUDA_ARCH_LIST="8.0;8.6"
export XFORMERS_DISABLED=1
git clone https://github.com/facebookresearch/sam2.git third_party/sam2 > logs/phase1/sam2_clone.log 2>&1
git clone https://github.com/facebookresearch/dinov2.git third_party/dinov2 > logs/phase1/dinov2_clone.log 2>&1
git -C third_party/sam2 rev-parse HEAD > reports/phase1_sam2_commit.txt
git -C third_party/dinov2 rev-parse HEAD > reports/phase1_dinov2_commit.txt
curl -fL --retry 3 -o checkpoints/sam2.1_hiera_large.pt https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt > logs/phase1/sam2_download.log 2>&1 &
SAM_DL=$!
curl -fL --retry 3 -o checkpoints/dinov2_vitl14_pretrain.pth https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_pretrain.pth > logs/phase1/dinov2_download.log 2>&1 &
DINO_DL=$!
conda --no-plugins install --solver classic -p "$CONDA_PREFIX" --override-channels -c nvidia/label/cuda-12.4.1 -c https://repo.anaconda.com/pkgs/main cuda-nvcc cuda-cudart-dev cuda-cccl cuda-driver-dev -y > logs/phase1/cuda_toolkit_install.log 2>&1
export CUDA_HOME="$CONDA_PREFIX"
export PATH="$CUDA_HOME/bin:$PATH"
nvcc --version > logs/phase1/nvcc.log
gcc --version > logs/phase1/gcc.log
printf 'torch==2.5.1+cu124\ntorchvision==0.20.1+cu124\n' > reports/phase1_constraints.txt
python -m pip install -c reports/phase1_constraints.txt hydra-core==1.3.2 iopath==0.1.10 tqdm ninja setuptools wheel > logs/phase1/dependencies_install.log 2>&1
SAM2_BUILD_ALLOW_ERRORS=0 python -m pip install --no-build-isolation -v -e third_party/sam2 -c reports/phase1_constraints.txt > logs/phase1/sam2_install.log 2>&1
wait "$SAM_DL"
wait "$DINO_DL"
sha256sum checkpoints/*.pt checkpoints/*.pth > reports/phase1_weights_sha256.txt
curl -fL --retry 3 -o assets/phase1/truck.jpg https://raw.githubusercontent.com/facebookresearch/sam2/main/notebooks/images/truck.jpg > logs/phase1/sample_download.log 2>&1
python -m pip check > logs/phase1/pip_check.log 2>&1
python -m pip freeze --all > reports/phase1_pip_freeze.txt
conda --no-plugins env export -p "$CONDA_PREFIX" > reports/phase1_environment.yml 2>logs/phase1/conda_export.log
printf 'DEPLOY_SUCCESS\n'
