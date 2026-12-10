#!/bin/bash
#SBATCH --job-name=stage_1_paraphrase
#SBATCH --gpus-per-node=h100:1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=124000M
#SBATCH --time=0-08:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err

# Add your own allocation, for example: #SBATCH --account=def-yourpi
#
# Stage 1 of the BDD-SceneDesc pipeline: paraphrase generation with one
# LLM and one prompt version, followed by the four-tier quality gate.
# One job runs one of the eight runs in the table below.
#
# How to run:
#   1. Download the LLM and the two embedding models on a login node.
#   2. Set the four run settings below and the GPU count above.
#   3. sbatch job_stage_1_paraphrase.sh
#
# Run     MODEL_NAME                                     PROMPT  BATCH  GPUs
# L-v1    meta-llama/Llama-3.3-70B-Instruct              v1      16     2
# L-v2    meta-llama/Llama-3.3-70B-Instruct              v2      16     2
# Q-v1    Qwen/Qwen3-32B                                 v1      32     1
# Q-v2    Qwen/Qwen3-32B                                 v2      32     1
# M-v1    mistralai/Mistral-Small-3.2-24B-Instruct-2506  v1      32     1
# M-v2    mistralai/Mistral-Small-3.2-24B-Instruct-2506  v2      32     1
# MoE-v1  Qwen/Qwen3.6-35B-A3B                           v1      64     1
# MoE-v2  Qwen/Qwen3.6-35B-A3B                           v2      64     1
#
# The #SBATCH values and module versions are those of the Nibi cluster
# (Digital Research Alliance of Canada); adapt them to your cluster.

# ----------------------------------------------------------------------
# Environment
# ----------------------------------------------------------------------

set -eo pipefail

: "${RUN_CONFIG:?Set RUN_CONFIG to a file in configs/stage1/ (use submit_stage1.sh).}"

export PYTHONUNBUFFERED=1

# Temp / cache on local NVMe.
export TMPDIR=$SLURM_TMPDIR
export TEMP=$SLURM_TMPDIR
export TMP=$SLURM_TMPDIR

# PyTorch CUDA memory allocator.
export PYTORCH_ALLOC_CONF=expandable_segments:True,max_split_size_mb:128

# Compile CUDA kernels only for the H100 architecture.
export TORCH_CUDA_ARCH_LIST="9.0"

# CUDA cache.
export CUDA_CACHE_PATH=$SLURM_TMPDIR/.nv/ComputeCache
mkdir -p $CUDA_CACHE_PATH

# Hugging Face cache. Compute nodes have no internet access, so all
# models must be downloaded on a login node first. Gated models, such as
# Llama-3.3-70B-Instruct, need a Hugging Face token only for that
# download, not for this job.
export HF_HOME=$HOME/scratch/.cache/huggingface
export HF_HUB_CACHE=$HF_HOME/hub
export HF_DATASETS_CACHE=$HF_HOME/datasets
mkdir -p $HF_HUB_CACHE $HF_DATASETS_CACHE
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export HF_HUB_OFFLINE=1
export HF_HUB_ENABLE_HF_TRANSFER=1
export TOKENIZERS_PARALLELISM=false
export TRANSFORMERS_NO_ADVISORY_WARNINGS=1

module purge
module load StdEnv/2023
module load gcc/12.3
module load java/1.8.0_292
module load python/3.14.2
module load cuda/12.9

# Virtual environment created from `requirements.txt`.
source "${VENV_DIR:-$HOME/venvs/bdd-scenedesc}/bin/activate"

# Run from the repository root, where the job was submitted.
cd "${SLURM_SUBMIT_DIR:-.}"

source $HOME/.secrets/hf_token.sh

# ----------------------------------------------------------------------

# ----------------------------------------------------------------------
# Inputs and Outputs
# ----------------------------------------------------------------------

OUT_DIR="outputs/stage1"
mkdir -p "$OUT_DIR"
export INPUT_CSV="data/captions/captions_primary.csv"
export OUTPUT_CSV="$OUT_DIR/${RUN_ID}.csv"
export SIMILARITY_CSV="$OUT_DIR/${RUN_ID}_similarities.csv"

# ----------------------------------------------------------------------

# ----------------------------------------------------------------------
# Settings and Hyperparameters
# ----------------------------------------------------------------------

# Available options for `MODEL_NAME`:
# - meta-llama/Llama-3.3-70B-Instruct
# - Qwen/Qwen3-32B
# - mistralai/Mistral-Small-3.2-24B-Instruct-2506
# - Qwen/Qwen3.6-35B-A3B
export MODEL_NAME="meta-llama/Llama-3.3-70B-Instruct"

# Available options for `PROMPT_VERSION`:
# - v1
# - v2
export PROMPT_VERSION="v2"

# Available options for `BATCH_SIZE`:
# - 16 for `MODEL_NAME="meta-llama/Llama-3.3-70B-Instruct"`
# - 32 for `MODEL_NAME="Qwen/Qwen3-32B"`
# - 32 for `MODEL_NAME="mistralai/Mistral-Small-3.2-24B-Instruct-2506"`
# - 64 for `MODEL_NAME="Qwen/Qwen3.6-35B-A3B"`
export BATCH_SIZE=16

export MAX_INPUT_TOKENS=1152  # 64 * 18 = 1,152
export MAX_NEW_TOKENS=256  # 64 * 4 = 256
export DO_SAMPLE=1
export TEMPERATURE=0.75
export TOP_P=0.90
export REPETITION_PENALTY=1.05
export NO_REPEAT_NGRAM_SIZE=4
export RETRY_IF_COPY=4
export METRIC_1_MODEL_NAME="sentence-transformers/paraphrase-mpnet-base-v2"
export METRIC_1_FLOOR_MIN=0.25
export METRIC_1_FLOOR_MAX=0.70

# Available options for `METRIC_2_MODEL_NAME`:
# - BAAI/bge-large-en-v1.5
# - ROUGE-L
export METRIC_2_MODEL_NAME="BAAI/bge-large-en-v1.5"

# Available options for `METRIC_2_FLOOR_MIN`:
# - 0.25  for `METRIC_2_MODEL_NAME="BAAI/bge-large-en-v1.5"`
# - 0.10  for `METRIC_2_MODEL_NAME="ROUGE-L"`
export METRIC_2_FLOOR_MIN=0.25

# Available options for `METRIC_2_FLOOR_MAX`:
# - 0.70  for `METRIC_2_MODEL_NAME="BAAI/bge-large-en-v1.5"`
# - 0.30  for `METRIC_2_MODEL_NAME="ROUGE-L"`
export METRIC_2_FLOOR_MAX=0.70

export FLOOR_MIDPOINT=14.0
export FLOOR_STEEPNESS=0.267
export METRIC_MAX=1.0
export RETRY_IF_LOW_METRIC=4

# ----------------------------------------------------------------------

python src/stage_1_paraphrase_captions.py
