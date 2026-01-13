#!/bin/bash
# 启动User Simulator (GPU 0-1)

CUDA_VISIBLE_DEVICES=0,1 python -m sglang.launch_server \
  --model /workspace/models/Qwen2.5-14B-Instruct \
  --port 8000 \
  --tp 2 \
  --dtype bfloat16 \
  --context-length 32768 \
  --mem-fraction-static 0.8 \
  --trust-remote-code


