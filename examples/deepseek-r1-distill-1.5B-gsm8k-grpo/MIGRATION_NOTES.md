# Migration Notes: AReaL → ROLL

This document explains how the AReaL GSM8K GRPO configuration was adapted for ROLL.

## Configuration Mapping

### Basic Settings

| AReaL | ROLL | Notes |
|-------|------|-------|
| `experiment_name` | `exp_name` | Renamed |
| `trial_name` | N/A | Not used in ROLL |
| `seed` | `seed` | Same |
| `total_train_epochs` | `num_train_epochs` | Moved to `training_args` |
| `tokenizer_path` | N/A | Inferred from model path |

### Cluster Configuration

| AReaL | ROLL | Notes |
|-------|------|-------|
| `cluster.n_nodes` | N/A | ROLL handles this automatically |
| `cluster.n_gpus_per_node` | `num_gpus_per_node` | Same concept |
| `cluster.fileroot` | `output_dir` | Different path structure |
| `cluster.name_resolve` | N/A | ROLL uses different mechanism |

### Allocation Mode

**AReaL**:
```yaml
allocation_mode: sglang:d4p1t1+d4p1t1
```
- Declarative allocation string
- `d4p1t1` = 4 data parallel, 1 pipeline parallel, 1 tensor parallel
- Automatically distributes across 8 GPUs

**ROLL**:
```yaml
actor_train:
  device_mapping: "list(range(0,1))"  # GPU 0
actor_infer:
  device_mapping: "list(range(1,2))"  # GPU 1
reference:
  device_mapping: "list(range(0,1))"  # GPU 0
```
- Explicit device mapping
- Manual GPU assignment
- More flexible but requires manual configuration

### Model Configuration

#### Actor (Training)

**AReaL**:
```yaml
actor:
  path: Qwen/Qwen2.5-1.5B-Instruct
  dtype: bfloat16
  gradient_checkpointing: false
  optimizer:
    type: adam
    lr: 1.70e-5
    weight_decay: 0.017
  group_size: 4
  eps_clip: 0.4
  temperature: 1.0
  reward_scaling: 10.0
  reward_bias: -0.5
  kl_ctl: 0.0
  ppo_n_minibatches: 1
  recompute_logprob: true
  use_decoupled_loss: true
  behav_imp_weight_cap: 5.0
  reward_norm:
    mean_level: group
    std_level: group
  adv_norm:
    mean_level: batch
    std_level: batch
```

**ROLL**:
```yaml
actor_train:
  model_args:
    dtype: bf16
  training_args:
    learning_rate: 1.7e-5
    weight_decay: 0.017
    per_device_train_batch_size: 1
    gradient_accumulation_steps: 16
  strategy_args:
    strategy_name: megatron_train
    strategy_config:
      tensor_model_parallel_size: 1
      pipeline_model_parallel_size: 1
      bf16: true

# Algorithm settings at top level
adv_estimator: "grpo"
norm_mean_type: group
norm_std_type: group
whiten_advantages: true
reward_clip: 10.0
advantage_clip: 2.0
```

**Key Differences**:
- ROLL separates model args, training args, and strategy args
- Algorithm settings (GRPO, normalization) are at config root
- ROLL uses Megatron strategy explicitly

#### Actor (Inference)

**AReaL**:
```yaml
# Inference handled by SGLang allocation
sglang:
  model_path: ${actor.path}
  dtype: ${actor.dtype}
  max_running_requests: null
  context_length: 32768
  mem_fraction_static: 0.8
```

**ROLL**:
```yaml
actor_infer:
  model_args:
    dtype: fp16
  generating_args:
    max_new_tokens: 1024
    top_p: 0.99
    top_k: 100
    temperature: 1.0
    num_return_sequences: 4
  strategy_args:
    strategy_name: sglang
    strategy_config:
      mem_fraction_static: 0.85
      load_format: dummy
  device_mapping: "list(range(1,2))"
```

**Key Differences**:
- ROLL has explicit `actor_infer` section
- Generation parameters specified directly
- Device mapping explicit

#### Reference Model

**AReaL**:
```yaml
ref:
  path: ${actor.path}
  dtype: ${actor.dtype}
  optimizer: null
```

**ROLL**:
```yaml
reference:
  model_args:
    dtype: bf16
  strategy_args:
    strategy_name: megatron_infer
    strategy_config:
      tensor_model_parallel_size: 1
      bf16: true
  device_mapping: "list(range(0,1))"
```

**Key Differences**:
- ROLL uses `megatron_infer` strategy for reference
- Explicit device mapping
- More detailed strategy config

### Dataset Configuration

**AReaL**:
```yaml
train_dataset:
  batch_size: 256
  shuffle: true
  pin_memory: true
  num_workers: 4
  path: openai/gsm8k
  type: rl
  max_length: 1024
```

**ROLL**:
```yaml
rollout_batch_size: 16  # Top level

actor_train:
  data_args:
    template: qwen2_5
    file_name:
      - data/gsm8k_train.jsonl
    domain_interleave_probs:
      math_rule: 1.0
    dataset_dir: data
    messages: messages
    preprocessing_num_workers: 8
```

**Key Differences**:
- ROLL uses JSONL files instead of HuggingFace datasets
- Template system for chat formatting
- Batch size at top level vs dataset config
- Domain interleaving support

### Rollout Configuration

**AReaL**:
```yaml
rollout:
  max_concurrent_rollouts: 256
  queue_size: null
  consumer_batch_size: ${train_dataset.batch_size}
  max_head_offpolicyness: 2
  enable_rollout_tracing: false

gconfig:
  n_samples: 4
  min_new_tokens: 0
  max_new_tokens: 1024
  greedy: false
  temperature: 1.0
```

**ROLL**:
```yaml
rollout_batch_size: 16
prompt_length: 1024
response_length: 1024
async_generation_ratio: 1
is_num_return_sequences_expand: true
num_return_sequences_in_group: 4

actor_infer:
  generating_args:
    max_new_tokens: ${response_length}
    temperature: 1.0
    num_return_sequences: ${num_return_sequences_in_group}
```

**Key Differences**:
- ROLL has simpler rollout config
- Async ratio controls async generation
- Generation args in actor_infer section

### Reward Configuration

**AReaL**:
```yaml
# Reward function implicit in workflow
# Math reward checking built into workflow
```

**ROLL**:
```yaml
rewards:
  math_rule:
    worker_cls: roll.pipeline.rlvr.rewards.math_rule_reward_worker.MathRuleRewardWorker
    model_args:
      model_name_or_path: ${reward_pretrain}
    data_args:
      template: qwen2_5
    tag_included: [gsm8k]
    world_size: 2
```

**Key Differences**:
- ROLL has explicit reward worker configuration
- Tag-based reward routing
- Distributed reward computation

### Utilities

**AReaL**:
```yaml
saver:
  freq_epochs: 1
  freq_steps: null

recover:
  mode: disabled
  freq_epochs: 1

evaluator:
  freq_epochs: 1

stats_logger:
  wandb:
    mode: disabled

perf_tracer:
  enabled: true
```

**ROLL**:
```yaml
checkpoint_config:
  type: file_system
  output_dir: /workspace/output/rl_models/${exp_name}

max_steps: 200
save_steps: 50
logging_steps: 1
resume_from_checkpoint: false
```

**Key Differences**:
- ROLL uses simpler checkpoint config
- Step-based instead of epoch-based
- No built-in W&B integration in config

## Algorithm Differences

### GRPO Implementation

**AReaL**:
- Implicit GRPO through normalization settings
- `reward_norm.mean_level: group`
- `reward_norm.std_level: group`
- `adv_norm.mean_level: batch`
- `adv_norm.std_level: batch`

**ROLL**:
- Explicit GRPO algorithm selection
- `adv_estimator: "grpo"`
- `norm_mean_type: group`
- `norm_std_type: group`
- `whiten_advantages: true`

### PPO vs GRPO

| Feature | AReaL | ROLL |
|---------|-------|------|
| Algorithm selection | Via normalization config | Via `adv_estimator` |
| Group size | `actor.group_size` | `num_return_sequences_in_group` |
| Advantage normalization | `adv_norm` section | `norm_mean_type`, `norm_std_type` |
| Reward normalization | `reward_norm` section | Implicit in GRPO |

## Hardware Scaling

### AReaL (8 GPUs)

```yaml
cluster:
  n_gpus_per_node: 8

allocation_mode: sglang:d4p1t1+d4p1t1
# 4 GPUs for training, 4 GPUs for inference

train_dataset:
  batch_size: 256
```

### ROLL (2 GPUs)

```yaml
num_gpus_per_node: 2

actor_train:
  device_mapping: "list(range(0,1))"  # 1 GPU
actor_infer:
  device_mapping: "list(range(1,2))"  # 1 GPU

rollout_batch_size: 16  # Reduced from 256
```

**Scaling Strategy**:
- Batch size reduced proportionally (256 → 16)
- 1:1 train/infer GPU ratio maintained
- Gradient accumulation compensates for smaller batch

## Training Framework

### AReaL

- Uses FSDP2 (Fully Sharded Data Parallel v2)
- PyTorch native distributed training
- Automatic sharding and communication

### ROLL

- Uses Megatron-LM
- Tensor/pipeline parallelism support
- More explicit parallelism configuration

```yaml
strategy_args:
  strategy_name: megatron_train
  strategy_config:
    tensor_model_parallel_size: 1
    pipeline_model_parallel_size: 1
    sequence_parallel: false
```

## Inference Framework

### Both use SGLang

**AReaL**:
```yaml
sglang:
  mem_fraction_static: 0.8
  context_length: 32768
```

**ROLL**:
```yaml
actor_infer:
  strategy_args:
    strategy_name: sglang
    strategy_config:
      mem_fraction_static: 0.85
      load_format: dummy
```

Similar configuration, minor differences in memory fraction.

## Data Format

### AReaL

Uses HuggingFace datasets directly:
```yaml
train_dataset:
  path: openai/gsm8k
  type: rl
```

Automatic conversion to chat format.

### ROLL

Uses JSONL files:
```jsonl
{"messages": [{"role": "user", "content": "Question..."}], "answer": "Answer...", "tag": "gsm8k"}
```

Requires preprocessing:
```bash
python prepare_gsm8k_data.py
```

## Migration Checklist

- [x] Convert cluster config to ROLL format
- [x] Map allocation mode to device mappings
- [x] Adapt model configurations
- [x] Convert dataset to JSONL format
- [x] Update reward configuration
- [x] Adjust batch sizes for 2 GPUs
- [x] Configure Megatron strategy
- [x] Set up checkpoint paths
- [x] Update generation parameters
- [x] Configure GRPO algorithm

## Key Takeaways

1. **ROLL is more explicit**: Requires manual device mapping and strategy configuration
2. **AReaL is more declarative**: Allocation mode automatically distributes work
3. **Data format differs**: ROLL uses JSONL, AReaL uses HuggingFace datasets
4. **Training frameworks differ**: ROLL uses Megatron, AReaL uses FSDP2
5. **Scaling requires adjustment**: Batch sizes must be manually adjusted for different GPU counts

## Recommendations

1. **Start with reference config**: Use successful ROLL configs as templates
2. **Scale batch sizes proportionally**: Adjust for available GPUs
3. **Test with small steps first**: Use `max_steps: 10` for initial testing
4. **Monitor memory usage**: Adjust batch/sequence sizes based on OOM errors
5. **Keep async ratio at 1**: Full async mode works best for 2 GPUs

## Future Improvements

1. **Automatic scaling**: Calculate batch sizes based on GPU count
2. **Dataset adapters**: Direct HuggingFace dataset support
3. **Unified config format**: Closer alignment between AReaL and ROLL
4. **Allocation mode**: Add declarative allocation to ROLL

