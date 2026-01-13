# DeepSeek-R1-Distill-Qwen-1.5B GSM8K GRPO Training

This directory contains the configuration for training DeepSeek-R1-Distill-Qwen-1.5B on the GSM8K dataset using GRPO (Group Relative Policy Optimization) with asynchronous generation.

## Overview

This experiment migrates the AReaL GSM8K GRPO training configuration to ROLL, adapted for a 2-GPU setup with asynchronous training.

### Key Features

- **Model**: DeepSeek-R1-Distill-Qwen-1.5B (reasoning-optimized distilled model)
- **Dataset**: GSM8K (Grade School Math 8K problems)
- **Algorithm**: GRPO (Group Relative Policy Optimization)
- **Training Mode**: Asynchronous generation (actor training + inference in parallel)
- **Hardware**: 2 x NVIDIA GPUs

## Hardware Requirements

- **GPUs**: 2 x NVIDIA GPUs (tested on RTX 3090 24GB)
- **Model Path**: `/workspace/models/DeepSeek-R1-Distill-Qwen-1.5B`
- **Data Path**: `/workspace/ROLL/data/gsm8k_train.jsonl`

## Configuration Overview

### Asynchronous Training Setup

The configuration uses **asynchronous generation** for maximum efficiency:

- **GPU 0**: Actor training + Reference model
- **GPU 1**: Actor inference (generation via SGLang)

This setup allows training and generation to run in parallel, significantly improving throughput.

### Key Parameters

#### Model & Training
- `pretrain`: `/workspace/models/DeepSeek-R1-Distill-Qwen-1.5B`
- `learning_rate`: 1.7e-5 (matches AReaL config)
- `weight_decay`: 0.017
- `num_train_epochs`: 10
- `max_steps`: 200
- `save_steps`: 50

#### Batch & Sequence
- `rollout_batch_size`: 16
- `prompt_length`: 1024
- `response_length`: 1024
- `num_return_sequences_in_group`: 4 (GRPO samples multiple completions per prompt)
- `per_device_train_batch_size`: 1
- `gradient_accumulation_steps`: 16

#### GRPO Settings
- `adv_estimator`: "grpo" (Group Relative Policy Optimization)
- `norm_mean_type`: group (group-level mean normalization)
- `norm_std_type`: group (group-level std normalization)
- `whiten_advantages`: true
- `eps_clip`: 0.4 (implicit in GRPO)
- `temperature`: 1.0

#### Clipping
- `value_clip`: 0.5
- `reward_clip`: 10.0
- `advantage_clip`: 2.0
- `dual_clip_loss`: true

### Device Mapping

```yaml
actor_train:
  device_mapping: "list(range(0,1))"      # Training on GPU 0
  strategy_name: megatron_train
  
actor_infer:
  device_mapping: "list(range(1,2))"      # Inference on GPU 1
  strategy_name: sglang
  
reference:
  device_mapping: "list(range(0,1))"      # Reference model shares GPU 0
  strategy_name: megatron_infer
  
rewards:
  world_size: 2                            # Reward computation uses both GPUs
```

## Data Preparation

### Option 1: Download GSM8K Dataset

If you don't have the GSM8K dataset, download it first:

```bash
cd /workspace/models
python download_gsm8k.py --source modelscope --cache-dir gsm8k
```

This will create:
- `/workspace/models/gsm8k/train.json` (7,473 samples)
- `/workspace/models/gsm8k/test.json` (1,319 samples)

### Option 2: Convert to ROLL Format

Convert the GSM8K JSON to ROLL's JSONL format:

```bash
cd /workspace/ROLL
python -c "
import json

# Read GSM8K train data
with open('/workspace/models/gsm8k/train.json', 'r') as f:
    gsm8k_data = json.load(f)

# Convert to ROLL format
roll_data = []
for item in gsm8k_data:
    roll_data.append({
        'messages': [
            {'role': 'user', 'content': item['question']}
        ],
        'answer': item['answer'],
        'tag': 'gsm8k'
    })

# Save as JSONL
with open('data/gsm8k_train.jsonl', 'w') as f:
    for item in roll_data:
        f.write(json.dumps(item, ensure_ascii=False) + '\n')

print(f'✅ Converted {len(roll_data)} samples to data/gsm8k_train.jsonl')
"
```

### Option 3: Use Existing Math Data

If you already have `data/math_deepmath_deal.jsonl`, you can use it by modifying the config:

```yaml
data_args:
  file_name:
    - data/math_deepmath_deal.jsonl  # Use existing math data
```

## Usage

### Start Training

```bash
cd /workspace/ROLL
bash examples/deepseek-r1-distill-1.5B-gsm8k-grpo/run_gsm8k_grpo.sh
```

### Monitor Training

Check logs in real-time:

```bash
tail -f output/logs/deepseek-r1-distill-1.5B-gsm8k-grpo/log_rank_*.log
```

### Checkpoints

Models are saved to:
```
/workspace/output/rl_models/deepseek-r1-distill-1.5B-gsm8k-grpo/
```

Checkpoints are saved every 50 steps (`save_steps: 50`).

## Algorithm: GRPO (Group Relative Policy Optimization)

GRPO is a variant of PPO that:

1. **Samples multiple completions per prompt** (`num_return_sequences_in_group: 4`)
2. **Computes advantages relative to the group** (group-level normalization)
3. **Reduces variance** by comparing within-group performance
4. **More stable than vanilla REINFORCE** for math reasoning tasks

### Key Differences from PPO

| Feature | PPO | GRPO |
|---------|-----|------|
| Samples per prompt | 1 | Multiple (4 in this config) |
| Advantage computation | Batch-level | Group-level |
| Normalization | Batch mean/std | Group mean/std |
| Variance | Higher | Lower |
| Math reasoning | Good | Better |

## Comparison with AReaL Config

This ROLL config is adapted from the AReaL GSM8K GRPO config with the following changes:

| Parameter | AReaL (8 GPUs) | ROLL (2 GPUs) |
|-----------|----------------|---------------|
| Model | Qwen2.5-1.5B-Instruct | DeepSeek-R1-Distill-Qwen-1.5B |
| n_gpus_per_node | 8 | 2 |
| allocation_mode | sglang:d4p1t1+d4p1t1 | Async (GPU 0: train, GPU 1: infer) |
| batch_size | 256 | 16 |
| max_tokens_per_mb | 10240 | Adaptive |
| n_samples | 4 | 4 |
| Training framework | FSDP2 | Megatron |
| Inference framework | SGLang | SGLang |

## Memory Optimization

For the 1.5B model on 2 x 24GB GPUs:

- **No tensor parallelism** (`tensor_model_parallel_size: 1`)
- **No sequence parallelism** (`sequence_parallel: false`)
- **No distributed optimizer** (`use_distributed_optimizer: false`)
- **Gradient accumulation**: 16 steps
- **SGLang mem_fraction_static**: 0.85 (efficient memory usage)

### Expected Memory Usage

- **GPU 0** (Training + Reference): ~18-20 GB
- **GPU 1** (Inference): ~15-17 GB

## Troubleshooting

### Out of Memory (OOM)

If you encounter OOM errors:

1. **Reduce batch size**:
   ```yaml
   rollout_batch_size: 8  # Reduce from 16
   ```

2. **Reduce sequence length**:
   ```yaml
   response_length: 512  # Reduce from 1024
   ```

3. **Reduce samples per prompt**:
   ```yaml
   num_return_sequences_in_group: 2  # Reduce from 4
   ```

4. **Adjust SGLang memory**:
   ```yaml
   strategy_config:
     mem_fraction_static: 0.75  # Reduce from 0.85
   ```

### Model Not Found

Ensure the model exists:

```bash
ls -lh /workspace/models/DeepSeek-R1-Distill-Qwen-1.5B
```

If not, download it:

```bash
cd /workspace/models
python download_modelscope.py --model deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B
```

### Data Not Found

Ensure the data file exists:

```bash
ls -lh /workspace/ROLL/data/gsm8k_train.jsonl
```

Or use the existing math data:

```bash
ls -lh /workspace/ROLL/data/math_deepmath_deal.jsonl
```

## Performance Tips

Since the 1.5B model has reasonable memory requirements, you can:

1. **Increase batch size** (if memory allows):
   ```yaml
   rollout_batch_size: 32  # Try doubling
   ```

2. **Increase sequence length** (for longer reasoning):
   ```yaml
   response_length: 2048  # Allow longer chains of thought
   ```

3. **More samples per prompt** (better GRPO performance):
   ```yaml
   num_return_sequences_in_group: 8  # More diverse samples
   ```

## Expected Results

With this configuration, you should see:

- **Training speed**: ~5-10 steps/minute (depending on GPU)
- **Memory usage**: Comfortable on 2x24GB GPUs
- **Convergence**: Reward should increase over 200 steps
- **Math accuracy**: Should improve on GSM8K test set

## Files

- `gsm8k_grpo_async.yaml`: Main training configuration
- `run_gsm8k_grpo.sh`: Launch script
- `README.md`: This documentation

## References

- **AReaL**: https://github.com/InclusionAI/AReaL
- **ROLL**: https://github.com/yourusername/ROLL
- **GSM8K Dataset**: https://huggingface.co/datasets/gsm8k
- **DeepSeek-R1**: https://github.com/deepseek-ai/DeepSeek-R1

## Notes

1. **Template**: DeepSeek-R1-Distill uses Qwen2.5 chat template (`template: qwen2_5`)
2. **Reward function**: Uses `MathRuleRewardWorker` for math correctness checking
3. **Async mode**: `async_generation_ratio: 1` enables full async generation
4. **GRPO**: Group-level normalization is key for stable math reasoning training
5. **Checkpointing**: Models saved every 50 steps to `/workspace/output/rl_models/`

## Next Steps

After training completes:

1. **Evaluate on test set**:
   ```bash
   # TODO: Add evaluation script
   ```

2. **Compare with baseline**:
   - Test the base model on GSM8K
   - Test the RL-trained model on GSM8K
   - Compare accuracy improvements

3. **Tune hyperparameters**:
   - Adjust learning rate
   - Try different group sizes
   - Experiment with temperature

4. **Scale up** (if you get more GPUs):
   - Increase batch size
   - Add tensor parallelism
   - Train for more epochs

