#!/bin/bash
#SBATCH --job-name=PGMT_Extract
#SBATCH --partition=d
#SBATCH --nodes=1
#SBATCH --nodelist=imawaka,oniwaka
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=70G
#SBATCH --output=/nashome/nurul/PGMT_Code/logs/phase1/ds_gta/extract_features_%j.log

set -e

BASE_DIR="/nashome/nurul/PGMT_Code"
DATA_ROOT="/nashome/nurul/datasets/ntu_rgbd"
OUTPUT_DIR="${BASE_DIR}/offline_features/ntu"
LOCAL_SKEL_DIR="/tmp/skeleton_cache"

export OMP_NUM_THREADS=1
export HF_HOME="${BASE_DIR}/hf_cache"
export TORCH_HOME="${BASE_DIR}/torch_cache"
export HF_HUB_OFFLINE=1
export PATH="${BASE_DIR}/env/bin:$PATH"
export PYTHONPATH="${BASE_DIR}:${PYTHONPATH:-}"

cd "${BASE_DIR}"
mkdir -p "${BASE_DIR}/logs/phase1/ds_gta" "${OUTPUT_DIR}" "${LOCAL_SKEL_DIR}"

echo "=========================================================="
echo "Starting Phase 1 Offline Dual-Vision Feature Extraction"
echo "Node: $SLURMD_NODENAME | GPUs: $CUDA_VISIBLE_DEVICES"
echo "Config: T=6, 6x6 Raw Grids + Native 24x24 Key Joints"
echo "Output: ${OUTPUT_DIR}"
echo "=========================================================="

echo "[*] Staging skeletons to local NVMe cache (${LOCAL_SKEL_DIR})..."
rsync -a "${DATA_ROOT}/skeleton/" "${LOCAL_SKEL_DIR}/"
echo "[*] Skeleton staging complete."

IFS=',' read -r -a GPU_IDS <<< "${CUDA_VISIBLE_DEVICES:-0,1}"
GPU0="${GPU_IDS[0]}"
GPU1="${GPU_IDS[1]:-${GPU_IDS[0]}}"

echo "[*] Launching 2-GPU parallel shard extraction (GPUs: ${GPU0}, ${GPU1} | --resume enabled)..."
CUDA_VISIBLE_DEVICES="${GPU0}" python phase1/extract_features.py \
    --data_root "${DATA_ROOT}" \
    --skeleton_dir "${LOCAL_SKEL_DIR}" \
    --output_dir "${OUTPUT_DIR}" \
    --num_frames 6 \
    --grid_size 6 \
    --pad_ratio 0.25 \
    --shard_size 5000 \
    --batch_size 48 \
    --num_workers 7 \
    --prefetch_factor 3 \
    --seed 42 \
    --world_size 2 \
    --rank 0 \
    --resume &
PID0=$!

CUDA_VISIBLE_DEVICES="${GPU1}" python phase1/extract_features.py \
    --data_root "${DATA_ROOT}" \
    --skeleton_dir "${LOCAL_SKEL_DIR}" \
    --output_dir "${OUTPUT_DIR}" \
    --num_frames 6 \
    --grid_size 6 \
    --pad_ratio 0.25 \
    --shard_size 5000 \
    --batch_size 48 \
    --num_workers 7 \
    --prefetch_factor 3 \
    --seed 42 \
    --world_size 2 \
    --rank 1 \
    --resume &
PID1=$!

RC0=0
RC1=0
wait $PID0 || RC0=$?
wait $PID1 || RC1=$?

if [ "$RC0" -ne 0 ] || [ "$RC1" -ne 0 ]; then
    echo "[!] ERROR: Extraction worker failed (Rank0 RC=$RC0, Rank1 RC=$RC1)."
    exit 1
fi

echo "[*] Both GPU workers finished cleanly. Running full shard integrity audit..."
python phase1/extract_features.py --verify_only --output_dir "${OUTPUT_DIR}"

echo "=========================================================="
echo "Phase 1 Offline Feature Extraction Complete & Verified."
echo "=========================================================="
