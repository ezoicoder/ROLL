#!/bin/bash
# Run DeepSeek-R1-Distill-1.5B Boba GRPO training on 8 GPUs

set +x

# export PYTHONPATH=/workspace/ROLL/mcore_adapter/src:$PYTHONPATH

# Training configuration for Boba 106k dataset
# - Dataset: 106,109 samples (AReaL-boba-106k)
# - GPUs: 8 (6 for training, 2 for inference)
# - Max steps: 2000
# - Response length: 16000 tokens (long reasoning chains)

CONFIG_PATH=$(basename $(dirname $0))
echo "CONFIG_PATH: $CONFIG_PATH"
python examples/$CONFIG_PATH/test_import.py
python examples/start_rlvr_pipeline.py \
  --config_path $CONFIG_PATH --config_name boba_grpo_8gpu_tp2_pp2

