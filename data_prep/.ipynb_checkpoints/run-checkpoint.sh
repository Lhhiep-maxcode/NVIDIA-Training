# cd /workspace/storage-shared/nlp/vai-1.4-30b/megatron-bridge/code/Nemotron-main

# export SFT_BLEND_JSON=/workspace/storage-shared/nlp/vai-1.4-30b/megatron-bridge/code/sft/data_prep/data_blend.json
# export SFT_DATA_OUT=/workspace/storage-shared/nlp/vai-1.4-30b/megatron-bridge/data/sft/vai1x-sft-phase1-256k-packed
# export SFT_HF_MODEL_DIR=/workspace/storage-shared/models/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Base-BF16

# export HF_HUB_OFFLINE=1
# export TRANSFORMERS_OFFLINE=1
# export WANDB_MODE=disabled

# PYTHONPATH="/workspace/storage-shared/nlp/vai-1.4-30b/megatron-bridge/code/Nemotron-main/src" python \
#   /workspace/storage-shared/nlp/vai-1.4-30b/megatron-bridge/code/Nemotron-main/src/nemotron/recipes/lightning35/stage1_sft/data_prep.py \
#   --config /workspace/storage-shared/nlp/vai-1.4-30b/megatron-bridge/code/sft/data_prep/config.yaml

#/workspace/storage-shared/nlp/data/POST-TRAINING/SFT/sft-4-vai-1x-30b/data-4-vai-1x-30b-phase-2/training.jsonl
cd /workspace/storage-shared/nlp/projects/vai-1.4-30b/megatron-bridge/code/utils/data-packing/Nemotron-main

export SFT_BLEND_JSON=/workspace/storage-shared/nlp/projects/vai-1.4-30b/megatron-bridge/code/sft/data_prep/vai-1.4-sft-p1-512k/data_blend.json
export SFT_DATA_OUT=/workspace/storage-shared/nlp/projects/vai-1.4-30b/megatron-bridge/data_ready_2_train/sft/vai-1.4-sft-p1-512k-first-fit-shuffle-debug
export SFT_HF_MODEL_DIR=/workspace/storage-shared/models/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Base-BF16

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export WANDB_MODE=disabled

PYTHONPATH="/workspace/storage-shared/nlp/projects/vai-1.4-30b/megatron-bridge/code/utils/data-packing/Nemotron-main/src" python \
  /workspace/storage-shared/nlp/projects/vai-1.4-30b/megatron-bridge/code/utils/data-packing/Nemotron-main/src/nemotron/recipes/lightning35/stage1_sft/data_prep.py \
  --config /workspace/storage-shared/nlp/projects/vai-1.4-30b/megatron-bridge/code/sft/data_prep/vai-1.4-sft-p1-512k/config.yaml 2>&1 | tee "/workspace/storage-shared/nlp/projects/vai-1.4-30b/megatron-bridge/code/sft/data_prep/vai-1.4-sft-p1-512k/packing.log"
