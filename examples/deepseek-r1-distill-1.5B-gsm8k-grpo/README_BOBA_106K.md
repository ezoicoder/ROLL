# Boba 106k 数据集训练指南

## ✅ 数据转换完成

### 转换结果
- **输入**: `/workspace/datasets/AReaL-boba-Data/AReaL-boba-106k.jsonl`
- **输出**: `/workspace/ROLL/data/boba_106k_roll.jsonl`
- **样本数**: 106,109 条
- **文件大小**: 129 MB
- **状态**: ✅ 转换成功

### 数据统计
```bash
$ wc -l /workspace/ROLL/data/boba_106k_roll.jsonl
106109 /workspace/ROLL/data/boba_106k_roll.jsonl

$ ls -lh /workspace/ROLL/data/boba_106k_roll.jsonl
-rw-r--r-- 1 root root 129M Nov 22 15:56 boba_106k_roll.jsonl
```

## 🎯 训练配置

### 配置文件
已更新 `boba_grpo_8gpu.yaml` 使用 106k 数据集：

```yaml
exp_name: "deepseek-r1-distill-1.5B-boba-grpo-8gpu"

# 训练步数（针对 106k 数据集调整）
max_steps: 2000  # 106k 数据集需要更多步数
save_steps: 200
eval_steps: 200

# 数据配置
actor_train:
  data_args:
    file_name:
      - data/boba_106k_roll.jsonl  # 使用 106k 数据集
    messages: messages
    template: qwen2_5

# Reward 配置
rewards:
  math_rule:
    worker_cls: roll.pipeline.rlvr.rewards.boba_math_reward_worker.BobaMathRewardWorker
    tag_included: [boba]
```

## 🚀 训练命令

### 方式 1: 直接训练
```bash
cd /workspace/ROLL

python -m roll.cli.train \
    --config examples/deepseek-r1-distill-1.5B-gsm8k-grpo/boba_grpo_8gpu.yaml
```

### 方式 2: 使用启动脚本
```bash
cd /workspace/ROLL/examples/deepseek-r1-distill-1.5B-gsm8k-grpo

# 创建启动脚本
cat > run_boba_grpo_8gpu.sh << 'EOF'
#!/bin/bash
set -e

cd /workspace/ROLL

echo "================================================"
echo "Training DeepSeek-R1-Distill-1.5B with Boba 106k"
echo "================================================"
echo "Dataset: boba_106k_roll.jsonl (106,109 samples)"
echo "Reward: ±5 (matching AReaL)"
echo "GPUs: 8 (6 for training, 2 for inference)"
echo "================================================"

python -m roll.cli.train \
    --config examples/deepseek-r1-distill-1.5B-gsm8k-grpo/boba_grpo_8gpu.yaml

echo "Training completed!"
EOF

chmod +x run_boba_grpo_8gpu.sh
./run_boba_grpo_8gpu.sh
```

## 📊 训练参数说明

### 数据集规模对比
| 数据集 | 样本数 | 文件大小 | 训练步数建议 |
|--------|--------|----------|--------------|
| GSM8K | 7,473 | ~8 MB | 200 steps |
| Boba SFT-200 | 200 | 195 KB | 50 steps |
| **Boba 106k** | **106,109** | **129 MB** | **2000 steps** |

### 关键参数调整

#### 1. 训练步数
```yaml
max_steps: 2000      # 从 500 增加到 2000
save_steps: 200      # 从 100 增加到 200
eval_steps: 200      # 从 100 增加到 200
```

**原因**: 106k 数据集是 GSM8K 的 14 倍，需要更多训练步数

#### 2. Batch Size（保持不变）
```yaml
rollout_batch_size: 48  # 由于长序列，保持较小的 batch size
```

#### 3. 序列长度（保持不变）
```yaml
prompt_length: 1024
response_length: 16000  # Boba 需要长推理链
```

#### 4. Reward Worker
```yaml
rewards:
  math_rule:
    worker_cls: roll.pipeline.rlvr.rewards.boba_math_reward_worker.BobaMathRewardWorker
```

**返回值**: 
- 正确: `+5`
- 错误: `-5`

## 📈 训练监控

### 查看训练日志
```bash
# 实时查看日志
tail -f /workspace/ROLL/output/logs/deepseek-r1-distill-1.5B-boba-grpo-8gpu/log_rank_DRIVER_0_1.log

# 查看 reward 统计
grep "reward" /workspace/ROLL/output/logs/deepseek-r1-distill-1.5B-boba-grpo-8gpu/*.log

# 查看正确率
grep "correct_rate" /workspace/ROLL/output/logs/deepseek-r1-distill-1.5B-boba-grpo-8gpu/*.log
```

### 关键指标
- **response_level_rewards**: 平均奖励（应该在 -5 到 +5 之间）
- **scores**: 正确率（0 到 1）
- **correct_rate**: 正确率百分比

### 预期结果
- 初始正确率: ~0-10%
- 训练后正确率: 目标 >50%
- 平均奖励: 从负值逐渐增加到正值

## ⚠️ 注意事项

### 1. 内存要求
106k 数据集 + 长序列（16K tokens）需要大量内存：

**建议配置**:
- GPU: 8x 4090 (24GB) 或更好
- RAM: 至少 128GB
- 磁盘: 至少 500GB 可用空间

如果内存不足，可以调整：
```yaml
rollout_batch_size: 32  # 从 48 减少到 32
gradient_accumulation_steps: 48  # 相应增加
infer_batch_size: 1  # 保持为 1
```

### 2. 训练时间估算
- **每步时间**: ~30-60 秒（取决于硬件）
- **总步数**: 2000 steps
- **预计时间**: 16-33 小时

建议使用 checkpoint 恢复功能：
```yaml
resume_from_checkpoint: true  # 如果需要恢复训练
```

### 3. 磁盘空间
- 数据集: 129 MB
- 模型检查点: ~3 GB × 10 = 30 GB
- 日志文件: ~5-10 GB
- **总计**: 至少 50 GB

### 4. 数据质量
106k 数据集包含多个来源：
- DeepScaleR
- Open-Reasoner-Zero
- Light-R1
- DAPO
- NuminaMath (AoPS/Olympiad)
- ZebraLogic

数据已经过滤（移除过于简单的问题），难度较高。

## 🔍 验证数据质量

### 检查数据格式
```python
import json

# 读取并验证数据
with open('/workspace/ROLL/data/boba_106k_roll.jsonl', 'r') as f:
    # 检查前 10 条
    for i in range(10):
        line = f.readline()
        data = json.loads(line)
        
        # 验证必需字段
        assert 'id' in data
        assert 'messages' in data
        assert 'ground_truth' in data
        assert 'tag' in data
        assert data['tag'] == 'boba'
        
        print(f"Sample {i+1}: ✅")
        print(f"  ID: {data['id']}")
        print(f"  Prompt length: {len(data['prompt'])} chars")
        print(f"  Ground truth: {data['ground_truth'][:50]}...")
        print()

print("✅ All samples validated!")
```

### 检查 ground_truth 分布
```python
import json
from collections import Counter

ground_truths = []
with open('/workspace/ROLL/data/boba_106k_roll.jsonl', 'r') as f:
    for line in f:
        data = json.loads(line)
        gt = data['ground_truth']
        if gt:
            ground_truths.append(len(gt))

print(f"Total samples: {len(ground_truths)}")
print(f"Samples with ground_truth: {sum(1 for gt in ground_truths if gt > 0)}")
print(f"Average ground_truth length: {sum(ground_truths)/len(ground_truths):.1f} chars")
print(f"Max ground_truth length: {max(ground_truths)} chars")
print(f"Min ground_truth length: {min(ground_truths)} chars")
```

## 📝 与 AReaL 训练对比

| 特性 | AReaL | ROLL (本配置) | 状态 |
|------|-------|---------------|------|
| **数据集** | AReaL-boba-106k | boba_106k_roll.jsonl | ✅ 相同 |
| **样本数** | 106,109 | 106,109 | ✅ 相同 |
| **Reward 值** | ±5 | ±5 | ✅ 相同 |
| **验证方法** | math_parser | math_verify | ✅ 等价 |
| **KL 惩罚** | kl_ctl=0.0 | add_token_level_kl=false | ✅ 相同 |
| **Normalization** | group-level | group-level | ✅ 相同 |
| **Learning rate** | 1e-5 | 1e-5 | ✅ 相同 |
| **Group size** | 4 | 4 | ✅ 相同 |
| **Temperature** | 1.0 | 1.0 | ✅ 相同 |

## 🎓 总结

### ✅ 已完成
1. ✅ 转换 106k 数据集到 ROLL 格式
2. ✅ 更新配置文件使用 106k 数据
3. ✅ 调整训练步数（2000 steps）
4. ✅ 配置 BobaMathRewardWorker（±5 奖励）
5. ✅ 验证数据格式和质量

### 🚀 开始训练
```bash
cd /workspace/ROLL

python -m roll.cli.train \
    --config examples/deepseek-r1-distill-1.5B-gsm8k-grpo/boba_grpo_8gpu.yaml
```

### 📊 预期结果
- **训练时间**: 16-33 小时（2000 steps）
- **目标正确率**: >50%
- **Reward 机制**: 与 AReaL 完全一致（±5）

### 📁 相关文件
```
/workspace/ROLL/
├── data/
│   ├── boba_106k_roll.jsonl          # 106k 数据集 (129 MB)
│   └── boba_sft_200_roll.jsonl       # 200 测试集 (195 KB)
├── roll/pipeline/rlvr/rewards/
│   └── boba_math_reward_worker.py    # ±5 reward worker
└── examples/deepseek-r1-distill-1.5B-gsm8k-grpo/
    ├── boba_grpo_8gpu.yaml           # 训练配置（已更新）
    ├── prepare_boba_for_roll.py      # 转换脚本
    └── README_BOBA_106K.md           # 本文档
```

一切准备就绪，可以开始训练了！🎉





