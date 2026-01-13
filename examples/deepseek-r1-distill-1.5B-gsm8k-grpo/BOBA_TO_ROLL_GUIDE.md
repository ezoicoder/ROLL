# AReaL-boba 数据集转换到 ROLL 训练指南

## 📋 目标

将 AReaL-boba 数据集转换为 ROLL 格式，并保持与 AReaL 相同的 reward 计算方式（±5 奖励）。

## 🔄 数据格式对比

### AReaL-boba 原始格式

```json
{
  "prompt": "<｜User｜>Given a regular 2017-sided polygon...",
  "answer": "<think>详细推理...</think>\n\n\\boxed{\\dfrac{1}{3}}",
  "id": "5b0daf28-168c-4180-bfdd-0ecd6109db0d"
}
```

### ROLL 目标格式

```json
{
  "id": "5b0daf28-168c-4180-bfdd-0ecd6109db0d",
  "source": "areal-boba",
  "difficulty": "",
  "prompt": "Given a regular 2017-sided polygon...",
  "messages": [
    {"role": "user", "content": "Given a regular 2017-sided polygon..."}
  ],
  "ground_truth": "\\dfrac{1}{3}",
  "case_type": "",
  "test_case_function": "",
  "test_cases": "",
  "tag": "boba"
}
```

### 关键差异

| 字段 | AReaL-boba | ROLL | 说明 |
|------|------------|------|------|
| **prompt** | 包含标记 `<｜User｜>` | 纯文本 | 需要清理标记 |
| **answer** | 完整答案（含推理） | 不需要 | ROLL 不保存完整答案 |
| **ground_truth** | 无 | 提取的最终答案 | 从 `\boxed{}` 提取 |
| **messages** | 无 | 必需 | ROLL 使用 messages 格式 |
| **tag** | 无 | 必需 | 用于 reward worker 过滤 |

## 🛠️ 转换步骤

### 1. 运行转换脚本

```bash
cd /workspace/ROLL/examples/deepseek-r1-distill-1.5B-gsm8k-grpo

# 转换 SFT-200（测试用）
python prepare_boba_for_roll.py

# 转换完整 106k 数据集
python prepare_boba_for_roll.py \
    --input /workspace/datasets/AReaL-boba-Data/AReaL-boba-106k.jsonl \
    --output /workspace/ROLL/data/boba_106k_roll.jsonl \
    --tag boba
```

**输出示例**：
```
============================================================
AReaL-boba to ROLL Format Converter
============================================================
📥 Input:  /workspace/datasets/AReaL-boba-Data/AReaL-boba-SFT-200.jsonl
📤 Output: /workspace/ROLL/data/boba_sft_200_roll.jsonl
🏷️  Tag:    boba
============================================================

🔄 Reading AReaL-boba data...
✅ Loaded 200 samples from JSONL

🔄 Converting to ROLL format...

💾 Saving to /workspace/ROLL/data/boba_sft_200_roll.jsonl...

============================================================
✅ Conversion complete!
============================================================
📊 Statistics:
   - Total samples: 200
   - Output file: /workspace/ROLL/data/boba_sft_200_roll.jsonl
   - File size: 3.45 MB
```

### 2. 验证转换结果

```bash
# 查看前3条数据
head -n 3 /workspace/ROLL/data/boba_sft_200_roll.jsonl | python -m json.tool
```

## ⚙️ ROLL 配置文件

创建 `boba_grpo_8gpu.yaml`：

```yaml
hydra:
  run:
    dir: .
  output_subdir: null

exp_name: "deepseek-r1-distill-1.5B-boba-grpo-8gpu"
seed: 1
logging_dir: ./output/logs
output_dir: ./output

checkpoint_config:
  type: file_system
  output_dir: /workspace/output/rl_models/${exp_name}

num_gpus_per_node: 8

max_steps: 500  # Boba 数据集更大，增加训练步数
save_steps: 100
logging_steps: 1
eval_steps: 100

# Batch settings
rollout_batch_size: 72
prompt_length: 1024
response_length: 16000  # Boba 需要更长的响应（详细推理）

# Async generation settings
async_generation_ratio: 1
is_num_return_sequences_expand: true
num_return_sequences_in_group: 4  # GRPO: 4 samples per prompt
ppo_epochs: 1
adv_estimator: "grpo"

# Clipping parameters
value_clip: 0.5
reward_clip: 10.0  # 允许 ±10 范围（支持 ±5 奖励）
advantage_clip: 2.0
dual_clip_loss: true

# Normalization - GRPO style (匹配 AReaL)
norm_mean_type: group  # Group-level mean normalization
norm_std_type: group   # Group-level std normalization

# Data masking
max_len_mask: true
difficulty_mask: false
error_max_len_clip: false

# Reward settings
add_token_level_kl: false  # 禁用 KL（匹配 AReaL）

# Advantage settings
whiten_advantages: true

# Model paths
pretrain: /workspace/models/DeepSeek-R1-Distill-Qwen-1.5B
reward_pretrain: /workspace/models/DeepSeek-R1-Distill-Qwen-1.5B

# Actor training configuration
actor_train:
  model_args:
    dtype: bf16
    model_type: ~
  training_args:
    learning_rate: 1.0e-5  # 匹配 AReaL 的 1e-5
    weight_decay: 0.01     # 匹配 AReaL
    per_device_train_batch_size: 1
    gradient_accumulation_steps: 48
    warmup_steps: 1
    num_train_epochs: 10
  data_args:
    template: qwen2_5
    file_name:
      - data/boba_sft_200_roll.jsonl  # 或 boba_106k_roll.jsonl
    messages: messages  # 使用 messages 字段
    dataset_dir: .
    preprocessing_num_workers: 8
  strategy_args:
    strategy_name: megatron_train
    strategy_config:
      tensor_model_parallel_size: 1
      pipeline_model_parallel_size: 1
      sequence_parallel: false
      use_distributed_optimizer: true
      apply_rope_fusion: true
      overlap_grad_reduce: true
      bias_activation_fusion: true
      bf16: true
  device_mapping: "list(range(0,6))"
  infer_batch_size: 2

# Actor inference configuration
actor_infer:
  model_args:
    dtype: fp16
  generating_args:
    max_new_tokens: ${response_length}
    top_p: 0.99
    top_k: 100
    num_beams: 1
    temperature: 1.0  # 匹配 AReaL
    num_return_sequences: ${num_return_sequences_in_group}
  data_args:
    template: qwen2_5
  strategy_args:
    strategy_name: sglang
    strategy_config:
      mem_fraction_static: 0.80
      load_format: dummy
  device_mapping: "list(range(6,8))"
  infer_batch_size: 2

# Reference model configuration
reference:
  model_args:
    dtype: bf16
    model_type: ~
  data_args:
    template: qwen2_5
  strategy_args:
    strategy_name: megatron_infer
    strategy_config:
      tensor_model_parallel_size: 1
      pipeline_model_parallel_size: 1
      bf16: true
  device_mapping: "list(range(0,6))"
  infer_batch_size: 2

# Reward function configuration
rewards:
  math_rule:
    worker_cls: roll.pipeline.rlvr.rewards.math_rule_reward_worker.MathRuleRewardWorker
    model_args:
      model_name_or_path: ${reward_pretrain}
    data_args:
      template: qwen2_5
    tag_included: [boba]  # 匹配转换时的 tag
    world_size: 8
    infer_batch_size: 2
```

## 🎯 Reward 计算对比

### AReaL 的 Reward 机制

```python
# AReaL: areal/engine/ppo/actor.py
reward_score = data["rewards"]  # 0 或 1
reward_score = (reward_score + reward_bias) * reward_scaling
# reward_bias = -0.5, reward_scaling = 10.0

# 结果：
# 正确: (1 - 0.5) × 10 = +5
# 错误: (0 - 0.5) × 10 = -5
```

### ROLL 的 Reward 机制

```python
# ROLL: roll/pipeline/rlvr/rewards/math_rule_reward_worker.py
def compute_rewards(self, data: DataProto):
    for response, answer in zip(response_text_list, ground_truth_list):
        correct, _, _ = hf_verify_math_sample(response, f"${answer}$")
        
        if correct:
            verify_answer.append(1)  # 正确 = 1
        else:
            verify_answer.append(0)  # 错误 = 0
    
    response_level_rewards = torch.tensor(verify_answer, dtype=torch.float16)
    return response_level_rewards  # 返回 0 或 1
```

### ⚠️ 关键差异

**ROLL 默认返回 0/1，而不是 ±5！**

要实现 AReaL 的 ±5 奖励，有两种方案：

## 🔧 方案 1：修改 Reward Worker（推荐）

修改 `roll/pipeline/rlvr/rewards/math_rule_reward_worker.py`：

```python
def compute_rewards(self, data: DataProto):
    verify_answer = []
    
    for response, answer in zip(response_text_list, ground_truth_list):
        correct, _, _ = hf_verify_math_sample(response, f"${answer}$")
        
        if correct:
            verify_answer.append(5)   # 改为 +5
        else:
            verify_answer.append(-5)  # 改为 -5
    
    response_level_rewards = torch.tensor(verify_answer, dtype=torch.float16)
    return response_level_rewards
```

**优点**：
- 直接匹配 AReaL 的奖励值
- 不需要额外的缩放配置
- 简单直接

**缺点**：
- 需要修改 ROLL 源码

## 🔧 方案 2：使用 Reward Scaling（需要 ROLL 支持）

如果 ROLL 支持 reward scaling（类似 AReaL），可以在配置中添加：

```yaml
# 这需要 ROLL 支持这些参数（当前可能不支持）
actor_train:
  reward_config:
    reward_bias: -0.5
    reward_scaling: 10.0
```

**优点**：
- 不修改源码
- 配置灵活

**缺点**：
- ROLL 当前可能不支持这些参数
- 需要检查 ROLL 代码确认

## 🔍 验证 Reward 计算

### 1. 检查 ROLL 的 Reward Worker

```bash
# 查看 MathRuleRewardWorker 的实现
cat /workspace/ROLL/roll/pipeline/rlvr/rewards/math_rule_reward_worker.py | grep -A 20 "def compute_rewards"
```

### 2. 测试转换后的数据

```python
import json

# 读取转换后的数据
with open('/workspace/ROLL/data/boba_sft_200_roll.jsonl', 'r') as f:
    sample = json.loads(f.readline())
    
print("Sample data:")
print(f"ID: {sample['id']}")
print(f"Prompt: {sample['prompt'][:100]}...")
print(f"Ground Truth: {sample['ground_truth']}")
print(f"Tag: {sample['tag']}")
print(f"Messages: {sample['messages']}")
```

### 3. 验证答案提取

```python
from math_verify import parse, verify

# 测试答案提取和验证
response = "\\boxed{\\dfrac{1}{3}}"
ground_truth = "\\dfrac{1}{3}"

parsed_response = parse(response, fallback_mode="no_fallback")
parsed_ground_truth = parse(f"${ground_truth}$")

if parsed_response and parsed_ground_truth:
    result = verify(parsed_ground_truth[0], parsed_response[0])
    print(f"Verification result: {result}")  # Should be True
```

## 🚀 训练命令

```bash
cd /workspace/ROLL

# 使用转换后的 boba 数据训练
python -m roll.cli.train \
    --config examples/deepseek-r1-distill-1.5B-gsm8k-grpo/boba_grpo_8gpu.yaml
```

## 📊 关键配置对比

| 参数 | AReaL | ROLL | 说明 |
|------|-------|------|------|
| **数据字段** | `prompt`, `answer` | `messages`, `ground_truth` | ROLL 使用标准化格式 |
| **Reward 值** | ±5 | 0/1 (默认) | 需要修改或缩放 |
| **KL 惩罚** | `kl_ctl: 0.0` | `add_token_level_kl: false` | 都禁用 KL |
| **Normalization** | `mean_level: group` | `norm_mean_type: group` | 相同逻辑 |
| **Group size** | `group_size: 4` | `num_return_sequences_in_group: 4` | 相同 |
| **Temperature** | `temperature: 1.0` | `temperature: 1.0` | 相同 |
| **Learning rate** | `1e-5` | `1.0e-5` | 相同 |

## ⚠️ 注意事项

### 1. Response Length

Boba 数据集包含长推理链，需要更大的 `response_length`：

```yaml
response_length: 16000  # Boba 需要 16K tokens
```

而 GSM8K 只需要：

```yaml
response_length: 1024  # GSM8K 只需要 1K tokens
```

### 2. Memory 要求

长推理链会增加内存需求：

- **训练**: 需要更多 GPU 内存
- **推理**: SGLang 需要更大的 `mem_fraction_static`

建议：
- 减小 `rollout_batch_size`（如 48 或 36）
- 增加 `gradient_accumulation_steps`
- 使用更多 GPU

### 3. Tag 过滤

确保 reward worker 的 `tag_included` 匹配数据的 `tag`：

```yaml
rewards:
  math_rule:
    tag_included: [boba]  # 必须匹配数据中的 tag
```

### 4. 验证方法

ROLL 和 AReaL 都使用 `math_verify` 库：

- 支持 LaTeX 格式
- 支持符号数学等价
- 支持数值近似匹配

因此答案验证逻辑是**完全相同**的。

## 📝 完整工作流程

### Step 1: 转换数据

```bash
python prepare_boba_for_roll.py \
    --input /workspace/datasets/AReaL-boba-Data/AReaL-boba-SFT-200.jsonl \
    --output /workspace/ROLL/data/boba_sft_200_roll.jsonl \
    --tag boba
```

### Step 2: 修改 Reward Worker（可选）

如果要实现 ±5 奖励，修改：
`/workspace/ROLL/roll/pipeline/rlvr/rewards/math_rule_reward_worker.py`

```python
# Line 246-249
if correct:
    verify_answer.append(5)   # 改为 5
else:
    verify_answer.append(-5)  # 改为 -5
```

### Step 3: 创建配置文件

复制并修改 `gsm8k_grpo_async_8gpu.yaml` → `boba_grpo_8gpu.yaml`

关键修改：
- `file_name`: 改为 boba 数据路径
- `response_length`: 改为 16000
- `tag_included`: 改为 `[boba]`

### Step 4: 训练

```bash
python -m roll.cli.train \
    --config examples/deepseek-r1-distill-1.5B-gsm8k-grpo/boba_grpo_8gpu.yaml
```

### Step 5: 监控

```bash
# 查看日志
tail -f output/logs/deepseek-r1-distill-1.5B-boba-grpo-8gpu/log_rank_DRIVER_0_1.log

# 查看 reward 分布
grep "scores" output/logs/deepseek-r1-distill-1.5B-boba-grpo-8gpu/*.log
```

## 🎓 总结

### 数据格式转换 ✅

- ✅ 从 AReaL-boba 格式转换到 ROLL 格式
- ✅ 提取 `\boxed{}` 中的答案作为 `ground_truth`
- ✅ 使用 `messages` 字段（ROLL 标准）
- ✅ 添加 `tag` 用于过滤

### Reward 计算 ⚠️

- ✅ 使用相同的验证库（`math_verify`）
- ✅ 相同的答案提取逻辑
- ⚠️ **需要修改**: ROLL 默认返回 0/1，需要改为 ±5

### 训练配置 ✅

- ✅ 相同的 normalization 策略（group-level）
- ✅ 禁用 KL 惩罚
- ✅ 相同的 GRPO 参数（group_size=4）
- ✅ 相同的学习率和优化器设置

### 主要差异

| 项目 | 解决方案 |
|------|----------|
| Reward 值 (0/1 vs ±5) | 修改 `math_rule_reward_worker.py` |
| Response length | 配置 `response_length: 16000` |
| 数据格式 | 使用转换脚本 |

按照本指南操作，即可在 ROLL 中使用 AReaL-boba 数据集，并保持与 AReaL 相同的 reward 计算方式！





