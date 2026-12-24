export MEGATRON_BRIDGE_ROOT=/workspace/storage-shared/nlp/projects/vai-1.4-30b/megatron-bridge/code/sft/vai_code/Megatron-Bridge
export PYTHONPATH="$MEGATRON_BRIDGE_ROOT/src:$MEGATRON_BRIDGE_ROOT/3rdparty/Megatron-LM:$PYTHONPATH"

# export MEGATRON_BRIDGE_ROOT=/opt/Megatron-Bridge
export NEMOTRON_ROOT=/workspace/storage-shared/nlp/projects/vai-1.4-30b/megatron-bridge/code/utils/data-packing/Nemotron-main
export PYTHONPATH="\
${NEMOTRON_ROOT}/src:\
${PYTHONPATH:-}"

export SFT_HF_MODEL_DIR=/workspace/storage-shared/nlp/projects/vai-1.4-30b/megatron-bridge/ckpts/mid/vai-1.4-071226/step_1200 #/workspace/storage-shared/models/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Base-BF16 #/workspace/storage-shared/nlp/projects/vai-1.4-30b/megatron-bridge/ckpts/mid/vai-1.4-071226/step_1200 # /workspace/storage-shared/models/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
export SFT_BASE_CHECKPOINT=/workspace/storage-shared/nlp/projects/vai-1.4-30b/megatron-bridge/runs/mid/vai-1.4-recovery-091226/checkpoints/iter_0001200 # /workspace/storage-shared/nlp/projects/vai-1.4-30b/megatron-bridge/ckpts/mid/vai-1.4-recovery-091226/iter_0001200
export SFT_FREEZE_MOE_ROUTER=1
NODE_RANK=${NODE_RANK:-${SLURM_NODEID:-}${RANK:-}}

export SFT_DATA_DIR=/workspace/storage-shared/nlp/projects/vai-1.4-30b/megatron-bridge/data_ready_2_train/sft/vai-1.4-sft-p1-512k-first-fit-shuffle-debug/splits
export SFT_RUN_ROOT=/workspace/storage-shared/nlp/projects/vai-1.4-30b/megatron-bridge/runs/sft/vai-1.4-sft-p1-512k-161226-debug-spike-n-unstable

export NNODES=8
export NPROC_PER_NODE=8

# export SFT_MTP_SOURCE_HF=${SFT_HF_MODEL_DIR} # comment this to skip load mtp from SFT_HF_MODEL_DIR
export LOGDIR=${SFT_RUN_ROOT}/logs
mkdir -p "${LOGDIR}"

torchrun --nnodes=${NNODES} --nproc_per_node=${NPROC_PER_NODE} \
  --log-dir "${LOGDIR}/torchrun" \
  --redirects 3 \
  --tee 3 \
  /workspace/storage-shared/nlp/projects/vai-1.4-30b/megatron-bridge/code/utils/data-packing/Nemotron-main/src/nemotron/recipes/lightning35/stage1_sft/train.py \
  --config /workspace/storage-shared/nlp/projects/vai-1.4-30b/megatron-bridge/code/sft/train/vai-1.4-sft-p1-512k/config_8n_8g.yaml \
  2>&1 | tee -a "${LOGDIR}/log-r${NODE_RANK}-$(date +%Y%m%d-%H%M%S).log"
