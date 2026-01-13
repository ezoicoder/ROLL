#!/bin/bash
set +x

# Sync training uses GPU 4-7 with independent Ray cluster on port 6380
export CUDA_VISIBLE_DEVICES=4,5,6,7

# Check if Ray is already running on port 6380
if ! ray status --address=127.0.0.1:6380 2>/dev/null; then
    echo "Starting Ray cluster on port 6380 for sync training (GPU 4-7)..."
    # Start Ray with explicit CUDA_VISIBLE_DEVICES
    CUDA_VISIBLE_DEVICES=4,5,6,7 ray start --head --port=6380 --num-gpus=4 --include-dashboard=false
    sleep 3
fi

export RAY_ADDRESS="127.0.0.1:6380"

CONFIG_PATH=$(basename $(dirname $0))
# Ensure CUDA_VISIBLE_DEVICES is passed to Python and all subprocesses
CUDA_VISIBLE_DEVICES=4,5,6,7 python examples/start_rlvr_pipeline.py --config_path $CONFIG_PATH --config_name gsm8k_grpo_sync_4gpu


