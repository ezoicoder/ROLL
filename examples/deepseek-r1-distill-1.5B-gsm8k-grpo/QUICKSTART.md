# Quick Start Guide

快速开始指南 - 在 2 GPU 上运行 DeepSeek-R1-Distill-Qwen-1.5B GSM8K GRPO 训练

## 前置条件

- ✅ 2 x NVIDIA GPU (已确认，通过 nvidia-smi)
- ✅ ROLL 代码库已安装
- ⚠️ 需要准备：模型和数据

## 步骤 1: 下载模型

```bash
cd /workspace/models

# 如果还没有 DeepSeek-R1-Distill-Qwen-1.5B 模型
python download_modelscope.py --model deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B

# 验证模型已下载
ls -lh /workspace/models/DeepSeek-R1-Distill-Qwen-1.5B
```

## 步骤 2: 准备数据

### 选项 A: 下载并转换 GSM8K 数据集（推荐）

```bash
# 1. 下载 GSM8K 数据集
cd /workspace/models
python download_gsm8k.py --source modelscope

# 2. 转换为 ROLL 格式
cd /workspace/ROLL
python examples/deepseek-r1-distill-1.5B-gsm8k-grpo/prepare_gsm8k_data.py

# 3. 验证数据已准备好
ls -lh data/gsm8k_train.jsonl
```

### 选项 B: 使用现有的数学数据（快速测试）

如果你想快速测试，可以使用已有的数学数据：

```bash
# 修改配置文件中的数据路径
# gsm8k_grpo_async.yaml 中：
#   file_name:
#     - data/math_deepmath_deal.jsonl  # 使用现有数据
```

## 步骤 3: 启动训练

```bash
cd /workspace/ROLL

# 启动训练
bash examples/deepseek-r1-distill-1.5B-gsm8k-grpo/run_gsm8k_grpo.sh
```

## 步骤 4: 监控训练

### 查看日志

```bash
# 实时查看训练日志
tail -f output/logs/deepseek-r1-distill-1.5B-gsm8k-grpo/log_rank_*.log
```

### 查看 GPU 使用情况

```bash
# 另开一个终端，监控 GPU
watch -n 1 nvidia-smi
```

### 检查检查点

```bash
# 查看保存的模型检查点
ls -lh /workspace/output/rl_models/deepseek-r1-distill-1.5B-gsm8k-grpo/
```

## 预期输出

### 训练开始时

```
[INFO] Starting RLVR pipeline...
[INFO] Loading model: /workspace/models/DeepSeek-R1-Distill-Qwen-1.5B
[INFO] Device mapping: GPU 0 (train), GPU 1 (infer)
[INFO] Rollout batch size: 16
[INFO] Async generation ratio: 1.0
```

### 训练过程中

```
Step 1/200 | Loss: 2.345 | Reward: 0.123 | Time: 12.3s
Step 2/200 | Loss: 2.234 | Reward: 0.156 | Time: 11.8s
...
Step 50/200 | Loss: 1.876 | Reward: 0.423 | Time: 10.5s
[INFO] Checkpoint saved to /workspace/output/rl_models/.../step_50
```

### GPU 内存使用

```
GPU 0: ~18-20 GB / 24 GB (Training + Reference)
GPU 1: ~15-17 GB / 24 GB (Inference)
```

## 常见问题

### Q1: OOM (内存不足)

**症状**: `CUDA out of memory` 错误

**解决方案**:
```yaml
# 在 gsm8k_grpo_async.yaml 中调整：
rollout_batch_size: 8  # 从 16 减少到 8
response_length: 512   # 从 1024 减少到 512
```

### Q2: 模型未找到

**症状**: `Model not found: /workspace/models/DeepSeek-R1-Distill-Qwen-1.5B`

**解决方案**:
```bash
cd /workspace/models
python download_modelscope.py --model deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B
```

### Q3: 数据未找到

**症状**: `FileNotFoundError: data/gsm8k_train.jsonl`

**解决方案**:
```bash
# 选项 1: 准备 GSM8K 数据
cd /workspace/ROLL
python examples/deepseek-r1-distill-1.5B-gsm8k-grpo/prepare_gsm8k_data.py

# 选项 2: 使用现有数据
# 修改配置文件使用 data/math_deepmath_deal.jsonl
```

### Q4: 训练很慢

**可能原因**:
1. 批次大小太小 → 增加 `rollout_batch_size`
2. 序列太长 → 检查实际生成长度
3. GPU 利用率低 → 检查 `nvidia-smi` 确认 GPU 使用率

**优化建议**:
```yaml
# 如果内存充足，可以增加批次大小
rollout_batch_size: 32  # 从 16 增加到 32
```

## 训练参数调优

### 如果内存充足（< 20GB 使用）

```yaml
# 增加批次大小以提高吞吐量
rollout_batch_size: 32

# 增加采样数量以改善 GRPO 效果
num_return_sequences_in_group: 8

# 允许更长的推理链
response_length: 2048
```

### 如果内存紧张（> 22GB 使用）

```yaml
# 减少批次大小
rollout_batch_size: 8

# 减少采样数量
num_return_sequences_in_group: 2

# 减少序列长度
response_length: 512
```

## 训练完成后

### 评估模型

```bash
# TODO: 添加评估脚本
# 在 GSM8K 测试集上评估模型性能
```

### 使用训练好的模型

```bash
# 检查点位置
ls /workspace/output/rl_models/deepseek-r1-distill-1.5B-gsm8k-grpo/

# 加载最佳检查点进行推理
# TODO: 添加推理脚本
```

## 配置文件说明

### 关键配置项

| 配置项 | 值 | 说明 |
|--------|-----|------|
| `num_gpus_per_node` | 2 | 使用 2 个 GPU |
| `rollout_batch_size` | 16 | 每次推理的 prompt 数量 |
| `num_return_sequences_in_group` | 4 | GRPO 每个 prompt 生成 4 个回答 |
| `adv_estimator` | "grpo" | 使用 GRPO 算法 |
| `learning_rate` | 1.7e-5 | 学习率（匹配 AReaL 配置） |
| `max_steps` | 200 | 训练 200 步 |
| `save_steps` | 50 | 每 50 步保存检查点 |

### 设备分配

```yaml
GPU 0:
  - Actor Training (Megatron)
  - Reference Model (Megatron)
  
GPU 1:
  - Actor Inference (SGLang)
```

## 性能预期

- **训练速度**: 约 5-10 步/分钟
- **内存使用**: GPU 0 约 18-20GB, GPU 1 约 15-17GB
- **收敛**: 奖励应该在 200 步内逐渐增加
- **准确率**: GSM8K 测试集准确率应该有提升

## 下一步

1. ✅ 完成数据准备
2. ✅ 启动训练
3. ⏳ 监控训练进度
4. ⏳ 评估模型性能
5. ⏳ 调优超参数

## 获取帮助

- 查看完整文档: `README.md`
- 检查配置文件: `gsm8k_grpo_async.yaml`
- 参考成功案例: `/workspace/ROLL/examples/qwen2.5-0.5B-rlvr_megatron/`

## 一键启动脚本

如果你想一次性完成所有准备工作：

```bash
#!/bin/bash
# 一键启动脚本

set -e

echo "🚀 Starting GSM8K GRPO Training Setup..."

# 1. 检查模型
if [ ! -d "/workspace/models/DeepSeek-R1-Distill-Qwen-1.5B" ]; then
    echo "📥 Downloading model..."
    cd /workspace/models
    python download_modelscope.py --model deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B
fi

# 2. 准备数据（如果需要）
if [ ! -f "/workspace/ROLL/data/gsm8k_train.jsonl" ]; then
    echo "📊 Preparing GSM8K data..."
    
    # 下载 GSM8K
    if [ ! -f "/workspace/models/gsm8k/train.json" ]; then
        cd /workspace/models
        python download_gsm8k.py --source modelscope
    fi
    
    # 转换格式
    cd /workspace/ROLL
    python examples/deepseek-r1-distill-1.5B-gsm8k-grpo/prepare_gsm8k_data.py
fi

# 3. 启动训练
echo "🎯 Starting training..."
cd /workspace/ROLL
bash examples/deepseek-r1-distill-1.5B-gsm8k-grpo/run_gsm8k_grpo.sh
```

保存为 `start_training.sh` 并运行：

```bash
chmod +x start_training.sh
./start_training.sh
```

