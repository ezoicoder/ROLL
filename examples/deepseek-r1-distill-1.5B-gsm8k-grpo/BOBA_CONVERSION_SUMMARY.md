# Boba 数据集转换到 ROLL - 快速总结

## ✅ 已完成的工作

### 1. 数据转换脚本 ✅
- **文件**: `prepare_boba_for_roll.py`
- **功能**: 将 AReaL-boba 格式转换为 ROLL 格式
- **测试**: ✅ 已测试，成功转换 200 条数据

### 2. Reward Worker ✅
- **文件**: `roll/pipeline/rlvr/rewards/boba_math_reward_worker.py`
- **功能**: 返回 ±5 奖励（匹配 AReaL）
- **状态**: ✅ 已创建，直接返回 +5/-5

### 3. 训练配置 ✅
- **文件**: `boba_grpo_8gpu.yaml`
- **功能**: ROLL 训练配置（匹配 AReaL 参数）
- **状态**: ✅ 已创建

### 4. 文档 ✅
- **BOBA_TO_ROLL_GUIDE.md**: 完整转换指南
- **BOBA_REWARD_EXPLANATION.md**: AReaL reward 机制详解
- **BOBA_CONVERSION_SUMMARY.md**: 本文档

## 🎯 核心差异与解决方案

| 差异点 | AReaL | ROLL | 解决方案 |
|--------|-------|------|----------|
| **数据格式** | `prompt`, `answer` | `messages`, `ground_truth` | ✅ 转换脚本 |
| **Reward 值** | ±5 (通过 scaling) | 0/1 (默认) | ✅ BobaMathRewardWorker |
| **KL 惩罚** | `kl_ctl: 0.0` | `add_token_level_kl: false` | ✅ 配置文件 |
| **Normalization** | `mean_level: group` | `norm_mean_type: group` | ✅ 配置文件 |
| **Response 长度** | 16000 tokens | 1024 tokens (GSM8K) | ✅ 配置文件 |

## 📝 使用步骤

### Step 1: 转换数据

```bash
cd /workspace/ROLL/examples/deepseek-r1-distill-1.5B-gsm8k-grpo

# 转换 SFT-200（测试）
python prepare_boba_for_roll.py

# 转换完整 106k 数据集
python prepare_boba_for_roll.py \
    --input /workspace/datasets/AReaL-boba-Data/AReaL-boba-106k.jsonl \
    --output /workspace/ROLL/data/boba_106k_roll.jsonl
```

**输出**: `/workspace/ROLL/data/boba_sft_200_roll.jsonl`

### Step 2: 验证数据

```bash
# 查看第一条数据
head -n 1 /workspace/ROLL/data/boba_sft_200_roll.jsonl | python -m json.tool

# 统计数据量
wc -l /workspace/ROLL/data/boba_sft_200_roll.jsonl
```

### Step 3: 训练

```bash
cd /workspace/ROLL

# 使用 boba 数据训练
python -m roll.cli.train \
    --config examples/deepseek-r1-distill-1.5B-gsm8k-grpo/boba_grpo_8gpu.yaml
```

## 🔍 数据格式对比

### AReaL-boba 原始格式
```json
{
  "prompt": "<｜User｜>Given a regular 2017-sided polygon...",
  "answer": "<think>推理过程...</think>\n\n\\boxed{\\dfrac{1}{3}}",
  "id": "5b0daf28-..."
}
```

### ROLL 转换后格式
```json
{
  "id": "5b0daf28-...",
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

## 🎯 Reward 计算对比

### AReaL 方式
```python
# areal/engine/ppo/actor.py
reward_score = data["rewards"]  # 0 或 1
reward_score = (reward_score + reward_bias) * reward_scaling
# reward_bias = -0.5, reward_scaling = 10.0

# 结果:
# 正确: (1 - 0.5) × 10 = +5
# 错误: (0 - 0.5) × 10 = -5
```

### ROLL 方式（使用 BobaMathRewardWorker）
```python
# roll/pipeline/rlvr/rewards/boba_math_reward_worker.py
if correct:
    verify_answer.append(5)   # 直接返回 +5
else:
    verify_answer.append(-5)  # 直接返回 -5

# 结果: 与 AReaL 完全相同
```

## ⚙️ 关键配置参数

### 数据加载
```yaml
actor_train:
  data_args:
    file_name:
      - data/boba_sft_200_roll.jsonl
    messages: messages  # 使用 messages 字段
    template: qwen2_5
```

### Reward Worker
```yaml
rewards:
  math_rule:
    worker_cls: roll.pipeline.rlvr.rewards.boba_math_reward_worker.BobaMathRewardWorker
    tag_included: [boba]  # 匹配数据的 tag
```

### 序列长度
```yaml
prompt_length: 1024
response_length: 16000  # Boba 需要长推理链
```

### Normalization（匹配 AReaL）
```yaml
norm_mean_type: group  # Group-level
norm_std_type: group   # Group-level
```

### KL 惩罚（禁用，匹配 AReaL）
```yaml
add_token_level_kl: false  # 对应 AReaL 的 kl_ctl: 0.0
```

## 📊 验证方法

### 1. 数据格式验证
```bash
# 检查必需字段
python3 << 'EOF'
import json
with open('/workspace/ROLL/data/boba_sft_200_roll.jsonl', 'r') as f:
    sample = json.loads(f.readline())
    required_fields = ['id', 'source', 'prompt', 'messages', 'ground_truth', 'tag']
    for field in required_fields:
        assert field in sample, f"Missing field: {field}"
    print("✅ All required fields present")
    print(f"Sample ID: {sample['id']}")
    print(f"Ground truth: {sample['ground_truth']}")
    print(f"Tag: {sample['tag']}")
EOF
```

### 2. Reward 计算验证
```bash
# 查看 reward worker 日志
tail -f output/logs/deepseek-r1-distill-1.5B-boba-grpo-8gpu/*.log | grep "reward"
```

### 3. 答案提取验证
```python
from math_verify import parse, verify

# 测试答案验证
response = "\\boxed{\\dfrac{1}{3}}"
ground_truth = "\\dfrac{1}{3}"

parsed_response = parse(response, fallback_mode="no_fallback")
parsed_ground_truth = parse(f"${ground_truth}$")

if parsed_response and parsed_ground_truth:
    result = verify(parsed_ground_truth[0], parsed_response[0])
    print(f"Verification: {result}")  # Should be True
```

## ⚠️ 注意事项

### 1. Memory 要求
Boba 的长推理链（16K tokens）需要更多内存：

**建议配置**：
- `rollout_batch_size: 48` (从 72 减少)
- `infer_batch_size: 1` (从 2 减少)
- `mem_fraction_static: 0.75` (从 0.80 减少)

### 2. Tag 过滤
确保 reward worker 的 `tag_included` 匹配数据的 `tag`：
```yaml
rewards:
  math_rule:
    tag_included: [boba]  # 必须匹配
```

### 3. 训练时间
由于 response 更长，训练会更慢：
- GSM8K: ~1024 tokens/sample
- Boba: ~16000 tokens/sample (15倍)

建议增加 `max_steps` 和 `save_steps`。

### 4. 验证库
ROLL 和 AReaL 都使用 `math_verify` 库：
- ✅ 相同的答案提取逻辑
- ✅ 相同的符号数学验证
- ✅ 相同的数值近似匹配

因此答案验证是**完全一致**的。

## 🎓 总结

### ✅ 已实现
1. ✅ 数据格式转换（AReaL-boba → ROLL）
2. ✅ Reward 计算（±5，匹配 AReaL）
3. ✅ 训练配置（GRPO，匹配 AReaL）
4. ✅ 答案验证（math_verify，与 AReaL 相同）

### 📁 创建的文件
```
ROLL/
├── data/
│   └── boba_sft_200_roll.jsonl          # 转换后的数据
├── roll/pipeline/rlvr/rewards/
│   └── boba_math_reward_worker.py       # ±5 reward worker
└── examples/deepseek-r1-distill-1.5B-gsm8k-grpo/
    ├── prepare_boba_for_roll.py         # 转换脚本
    ├── boba_grpo_8gpu.yaml              # 训练配置
    ├── BOBA_TO_ROLL_GUIDE.md            # 完整指南
    ├── BOBA_REWARD_EXPLANATION.md       # Reward 机制详解
    └── BOBA_CONVERSION_SUMMARY.md       # 本文档
```

### 🚀 下一步
1. 运行转换脚本（已完成 ✅）
2. 验证数据格式（已完成 ✅）
3. 开始训练：
   ```bash
   python -m roll.cli.train \
       --config examples/deepseek-r1-distill-1.5B-gsm8k-grpo/boba_grpo_8gpu.yaml
   ```

### 💡 关键要点
- **数据格式**: 使用 `messages` 字段（ROLL 标准）
- **Reward 值**: 使用 `BobaMathRewardWorker` 返回 ±5
- **验证方法**: 使用 `math_verify` 库（与 AReaL 相同）
- **配置参数**: 匹配 AReaL（group normalization, KL=0, etc.）

按照以上步骤，即可在 ROLL 中使用 AReaL-boba 数据集，并保持与 AReaL 完全相同的 reward 计算方式！ 🎉





