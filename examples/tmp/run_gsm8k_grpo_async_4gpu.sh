#!/bin/bash
set +x

# Async training uses GPU 0-3 with Ray cluster on port 6379
export CUDA_VISIBLE_DEVICES=0,1,2,3
export RAY_ADDRESS="127.0.0.1:6379"

# Start Ray cluster if not already running on this port
if ! ray status --address=127.0.0.1:6379 2>/dev/null; then
    echo "Starting Ray cluster on port 6379 for async training..."
    ray start --head --port=6379 --num-gpus=4
    sleep 2
fi

CONFIG_PATH=$(basename $(dirname $0))
python examples/start_rlvr_pipeline.py --config_path $CONFIG_PATH --config_name gsm8k_grpo_async_4gpu


