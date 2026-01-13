#!/bin/bash
# Run DeepSeek-R1-Distill-1.5B GSM8K GRPO training on 8 GPUs

set +x

export PYTHONPATH=/workspace/ROLL:$PYTHONPATH


# Choose configuration:
# 1. 6+2 GPU split (recommended for 1.5B model - more training power)

# 2. 4+4 GPU split (balanced - uncomment to use)
# CONFIG="examples/deepseek-r1-distill-1.5B-gsm8k-grpo/gsm8k_grpo_async_8gpu_balanced.yaml"
CONFIG_PATH=$(basename $(dirname $0))
python examples/start_rlvr_pipeline.py \
  --config_path $CONFIG_PATH --config_name gsm8k_grpo_async_8gpu



