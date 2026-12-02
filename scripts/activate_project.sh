# Source this file from bash; CONDA_SH can override the conda installation.
_PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if ! declare -F conda >/dev/null; then
    if [[ -n "${CONDA_SH:-}" ]]; then
        source "$CONDA_SH"
    else
        source "$(conda info --base)/etc/profile.d/conda.sh"
    fi
fi
export CONDA_NO_PLUGINS=true
export CONDA_PKGS_DIRS="$_PROJECT_ROOT/.cache/conda/pkgs"
export PIP_CACHE_DIR="$_PROJECT_ROOT/.cache/pip"
export TORCH_HOME="$_PROJECT_ROOT/.cache/torch"
export HF_HOME="$_PROJECT_ROOT/.cache/huggingface"
conda activate "$_PROJECT_ROOT/envs/basketball-sam21"
cd "$_PROJECT_ROOT"
unset _PROJECT_ROOT
