#!/bin/bash
#SBATCH --job-name=DS_GTA
#SBATCH --partition=d
#SBATCH --nodes=1
#SBATCH --nodelist=oniwaka
#SBATCH --exclude=antelope
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=70G
#SBATCH --time=48:00:00
#SBATCH --output=/nashome/nurul/PGMT_Code/logs/phase1/ds_gta/ds_gta_%j.log

set -e

# Override at submit time, e.g.:
#   sbatch --export=ALL,PROTOCOL=xsub,ZSL_CLASSES=0 phase1/slurm/train_ds_gta.slurm
PROTOCOL="${PROTOCOL:-xsub}"
ZSL_CLASSES="${ZSL_CLASSES:-0}"
EPOCHS="${EPOCHS:-200}"
BATCH_SIZE="${BATCH_SIZE:-128}"
WINDOW_SIZE="${WINDOW_SIZE:-20}"
W_VIS="${W_VIS:-4}"
LR="${LR:-3e-4}"

BASE_DIR="/nashome/nurul/PGMT_Code"
NAS_SKELETON_DIR="/nashome/nurul/datasets/ntu_rgbd/skeleton/"
NAS_FEATURE_DIR="/nashome/nurul/PGMT_Code/offline_features/ntu/"
SAVE_DIR="${BASE_DIR}/checkpoints/phase1/ds_gta"

LOCAL_SKEL_DIR="/tmp/skeleton_cache"
LOCAL_FEAT_DIR="/tmp/feature_cache"

# Cluster & Numerical Safety Guardrails (oniwaka asymmetric NVL/PCIe + 80GB RAM)
export OMP_NUM_THREADS=1
export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HOME="${BASE_DIR}/hf_cache"
export TORCH_HOME="${BASE_DIR}/torch_cache"
export HF_HUB_OFFLINE=1
export PATH="${BASE_DIR}/env/bin:$PATH"
export PYTHONPATH="${BASE_DIR}:${PYTHONPATH:-}"

cd "${BASE_DIR}"
mkdir -p "${BASE_DIR}/logs/phase1/ds_gta" "${SAVE_DIR}" "${LOCAL_SKEL_DIR}"

echo "=========================================================="
echo "Phase 1 DS-GTA DDP Training on Node: $SLURMD_NODENAME"
echo "Protocol: ${PROTOCOL} | ZSL: ${ZSL_CLASSES} | Local BS: ${BATCH_SIZE} | W=${WINDOW_SIZE} (w_vis=${W_VIS}) | Epochs: ${EPOCHS}"
echo "Save Dir: ${SAVE_DIR}"
echo "=========================================================="

echo "[*] Staging skeletons to local NVMe (${LOCAL_SKEL_DIR})..."
rsync -a "${NAS_SKELETON_DIR}" "${LOCAL_SKEL_DIR}/"

AVAIL_GB=$(df -BG --output=avail /tmp | tail -n 1 | tr -dc '0-9')
STAGED_COUNT=$(ls -1 "${LOCAL_FEAT_DIR}"/ntu_v2_shard_*.pt 2>/dev/null | wc -l)
if [ "${STAGED_COUNT}" -ge 23 ]; then
    echo "[*] Reusing already-staged 23 feature shards on NVMe: ${LOCAL_FEAT_DIR}"
    FEATURE_DIR="${LOCAL_FEAT_DIR}"
elif [ "${AVAIL_GB}" -ge 135 ]; then
    echo "[*] /tmp has ${AVAIL_GB} GB free -> staging feature shards to local NVMe (${LOCAL_FEAT_DIR})..."
    mkdir -p "${LOCAL_FEAT_DIR}"
    rsync -a "${NAS_FEATURE_DIR}" "${LOCAL_FEAT_DIR}/"
    FEATURE_DIR="${LOCAL_FEAT_DIR}"
else
    echo "[!] /tmp has only ${AVAIL_GB} GB free (< 135 GB). Reading feature shards from NAS via mmap."
    FEATURE_DIR="${NAS_FEATURE_DIR}"
fi

echo "[*] Launching 2-GPU DDP Training (phase1/train.py)..."
torchrun --standalone --nproc_per_node=2 phase1/train.py \
    --protocol "${PROTOCOL}" \
    --zsl_classes "${ZSL_CLASSES}" \
    --epochs "${EPOCHS}" \
    --batch_size "${BATCH_SIZE}" \
    --window_size "${WINDOW_SIZE}" \
    --w_vis "${W_VIS}" \
    --lr "${LR}" \
    --num_workers 4 \
    --feature_dir "${FEATURE_DIR}" \
    --skeleton_dir "${LOCAL_SKEL_DIR}" \
    --save_dir "${SAVE_DIR}"

echo "=========================================================="
echo "DS-GTA Training Complete on Node: $SLURMD_NODENAME"
echo "=========================================================="
