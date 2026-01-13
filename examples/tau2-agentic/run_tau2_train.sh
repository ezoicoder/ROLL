#!/bin/bash
# 启动Tau2训练 (需先运行 start_user_sim.sh)
# GPU 2-3: 训练, GPU 4-7: Rollout

set -e

CONFIG_PATH=$(basename $(dirname $0))

python examples/start_agentic_pipeline.py \
  --config_path $CONFIG_PATH \
  --config_name tau2_config

