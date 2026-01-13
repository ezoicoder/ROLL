#!/bin/bash
set +x

# Set PYTHONPATH to include ROLL root directory
export PYTHONPATH=/workspace/ROLL:$PYTHONPATH

CONFIG_PATH=$(basename $(dirname $0))
python examples/start_rlvr_pipeline.py --config_path $CONFIG_PATH --config_name rlvr_config_async



