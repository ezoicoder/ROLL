# Qwen2.5-0.5B RLVR Megatron Configuration

This directory contains the asynchronous RLVR training configuration for Qwen2.5-0.5B-Instruct model.

## Hardware Requirements

- **GPUs**: 2 x NVIDIA GeForce RTX 3090 (24GB VRAM each)
- **Model Path**: `/workspace/models/Qwen2.5-0.5B-Instruct`

## Configuration Overview

### Asynchronous Training Setup

The configuration uses an **asynchronous generation** approach where:
- **GPU 0**: Actor training + Reference model
- **GPU 1**: Actor inference (generation)

This setup allows for parallel training and generation, improving throughput.

### Key Parameters (Optimized for 0.5B Model on 2 GPUs)

- `rollout_batch_size`: 16
- `prompt_length`: 1024
- `response_length`: 2048
- `num_return_sequences_in_group`: 2
- `async_generation_ratio`: 1 (full async mode)
- `is_num_return_sequences_expand`: true

### Memory Optimization

For the 0.5B model with 2 x RTX 3090:
- No tensor parallelism needed (`tensor_model_parallel_size: 1`)
- Sequence parallel disabled
- Distributed optimizer disabled
- `per_device_train_batch_size`: 1
- `gradient_accumulation_steps`: 16

### Device Mapping

```yaml
actor_train:
  device_mapping: "list(range(0,1))"      # Training on GPU 0
  
actor_infer:
  device_mapping: "list(range(1,2))"      # Inference on GPU 1
  
reference:
  device_mapping: "list(range(0,1))"      # Reference model shares GPU 0
  
rewards:
  world_size: 2                            # Reward model uses both GPUs
```

## Usage

### Start Training

```bash
cd /workspace/ROLL
bash examples/qwen2.5-0.5B-rlvr_megatron/run_rlvr_pipeline.sh
```

### Monitor Training

Check logs in `./output/logs/`

### Checkpoints

Models are saved to `/workspace/output/rl_models/qwen2.5-0.5B-async-rlvr-config/`

## Configuration Files

- `rlvr_config_async.yaml`: Main asynchronous RLVR configuration
- `run_rlvr_pipeline.sh`: Training launch script

## Notes

1. **Data**: Make sure `data/math_deepmath_deal.jsonl` exists in the ROLL root directory
2. **Memory**: With 0.5B model, memory usage should be very comfortable on 2x24GB GPUs
3. **Scaling**: You can increase batch sizes and sequence lengths if needed
4. **sglang**: The actor inference uses sglang for efficient generation with `mem_fraction_static: 0.85`

## Comparison Table

| Parameter | 7B (16 GPUs) | 1.5B (2 GPUs) | 0.5B (2 GPUs) |
|-----------|--------------|---------------|---------------|
| rollout_batch_size | 64 | 16 | 16 |
| prompt_length | 2048 | 1024 | 1024 |
| response_length | 8192 | 2048 | 2048 |
| num_return_sequences | 8 | 2 | 2 |
| tensor_parallel | 2 | 1 | 1 |
| sequence_parallel | true | false | false |
| gradient_accumulation | 64 | 16 | 16 |
| per_device_batch_size | 1 | 1 | 1 |
| actor_train devices | 0-15 | 0 | 0 |
| actor_infer devices | 16-23 | 1 | 1 |

## Advantages of 0.5B Model

1. **Lower Memory**: Much smaller model footprint (~1GB vs ~3GB for 1.5B)
2. **Faster Training**: Quicker forward/backward passes
3. **More Experiments**: Can run more experiments in same time
4. **Better for Testing**: Ideal for pipeline testing and debugging

## Troubleshooting

If you encounter OOM (Out of Memory) errors (unlikely with 0.5B):
1. Reduce `rollout_batch_size` (e.g., 8)
2. Reduce `response_length` (e.g., 1024)
3. Reduce `num_return_sequences_in_group` to 1

## Performance Tips

Since 0.5B has plenty of memory headroom, you can:
1. **Increase batch size**: Try `rollout_batch_size: 32` or even `64`
2. **Increase sequence length**: Try `response_length: 4096`
3. **More sequences**: Try `num_return_sequences_in_group: 4`



