# DeepSeek-R1-Distill-Qwen-1.5B GSM8K GRPO 训练配置

## 📖 概述

这是一个完整的 GSM8K 数学推理任务的 GRPO 训练配置，专门为你的 2 GPU 环境优化。

### 核心信息

- **模型**: DeepSeek-R1-Distill-Qwen-1.5B (推理优化的蒸馏模型)
- **数据集**: GSM8K (8000+ 小学数学应用题)
- **算法**: GRPO (Group Relative Policy Optimization)
- **训练模式**: 异步生成 (训练和推理并行)
- **硬件**: 2 x NVIDIA GPU

## 🎯 关键配置

### 已按你的要求修改

1. ✅ **模型路径**: `/workspace/models/DeepSeek-R1-Distill-Qwen-1.5B`
2. ✅ **GPU 配置**: `n_nodes=1`, `n_gpus_per_node=2`
3. ✅ **参考配置**: 基于 `qwen2.5-0.5B-rlvr_megatron` 成功案例
4. ✅ **异步训练**: GPU 0 训练，GPU 1 推理

### 配置对比

| 项目 | AReaL (原始) | ROLL (本配置) |
|------|-------------|--------------|
| 模型 | Qwen2.5-1.5B | DeepSeek-R1-Distill-1.5B |
| GPU | 8 | 2 |
| 批次大小 | 256 | 16 |
| 框架 | FSDP2 | Megatron |

## 🚀 快速开始

### 三步启动

```bash
# 1. 准备数据（二选一）
# 选项 A: 使用现有数学数据（最快）
ls /workspace/ROLL/data/math_deepmath_deal.jsonl

# 选项 B: 准备 GSM8K 数据（推荐）
cd /workspace/ROLL
python examples/deepseek-r1-distill-1.5B-gsm8k-grpo/prepare_gsm8k_data.py

# 2. 启动训练
cd /workspace/ROLL
bash examples/deepseek-r1-distill-1.5B-gsm8k-grpo/run_gsm8k_grpo.sh

# 3. 监控训练
tail -f output/logs/deepseek-r1-distill-1.5B-gsm8k-grpo/log_rank_*.log
```

### 如果使用现有数据

只需修改配置文件 `gsm8k_grpo_async.yaml` 第 84 行:

```yaml
data_args:
  file_name:
    - data/math_deepmath_deal.jsonl  # 改为现有数据
```

## 📁 文件说明

```
deepseek-r1-distill-1.5B-gsm8k-grpo/
├── gsm8k_grpo_async.yaml      # 主配置文件
├── run_gsm8k_grpo.sh          # 启动脚本
├── prepare_gsm8k_data.py      # 数据准备工具
├── README.md                   # 英文完整文档
├── README_CN.md               # 中文说明（本文件）
├── QUICKSTART.md              # 快速开始指南
├── SUMMARY.md                 # 配置总结
├── MIGRATION_NOTES.md         # AReaL 迁移说明
└── CHECKLIST.md               # 启动前检查清单
```

### 文档导航

| 文档 | 用途 | 推荐阅读 |
|------|------|---------|
| **README_CN.md** | 中文快速上手 | ⭐⭐⭐ 必读 |
| **QUICKSTART.md** | 详细启动步骤 | ⭐⭐⭐ 必读 |
| **CHECKLIST.md** | 启动前检查 | ⭐⭐ 推荐 |
| **SUMMARY.md** | 配置总结 | ⭐⭐ 推荐 |
| **README.md** | 完整英文文档 | ⭐ 参考 |
| **MIGRATION_NOTES.md** | 迁移技术细节 | ⭐ 参考 |

## ⚙️ 核心参数

### 训练参数
- **学习率**: 1.7e-5 (与 AReaL 一致)
- **训练步数**: 200 步
- **保存间隔**: 每 50 步
- **批次大小**: 16 (适配 2 GPU)

### GRPO 参数
- **算法**: GRPO (组相对策略优化)
- **每组采样数**: 4 个回答
- **归一化**: 组级别均值和标准差
- **优势白化**: 启用

### 序列长度
- **提示长度**: 1024 tokens
- **回答长度**: 1024 tokens
- **总长度**: 最多 2048 tokens

## 💾 存储路径

- **日志**: `./output/logs/deepseek-r1-distill-1.5B-gsm8k-grpo/`
- **检查点**: `/workspace/output/rl_models/deepseek-r1-distill-1.5B-gsm8k-grpo/`
- **数据**: `/workspace/ROLL/data/gsm8k_train.jsonl`

## 📊 预期性能

### 内存使用
- **GPU 0**: 约 18-20 GB (训练 + 参考模型)
- **GPU 1**: 约 15-17 GB (推理)
- **总计**: 约 35 GB / 48 GB (如果是 2x24GB GPU)

### 训练速度
- **每步耗时**: 约 6-12 秒
- **每分钟**: 约 5-10 步
- **总耗时**: 约 20-40 分钟 (200 步)

### 收敛性
- **奖励**: 应该逐步增加
- **损失**: 应该逐步下降
- **准确率**: GSM8K 测试集应该提升

## 🔧 设备分配

```
GPU 0:
  ├── Actor Training (Megatron)
  └── Reference Model (Megatron)

GPU 1:
  └── Actor Inference (SGLang)

Both GPUs:
  └── Reward Computation
```

## 📝 配置文件核心内容

```yaml
# 实验名称
exp_name: "deepseek-r1-distill-1.5B-gsm8k-grpo"

# GPU 配置
num_gpus_per_node: 2

# 模型路径
pretrain: /workspace/models/DeepSeek-R1-Distill-Qwen-1.5B

# 批次和序列
rollout_batch_size: 16
prompt_length: 1024
response_length: 1024

# GRPO 算法
adv_estimator: "grpo"
num_return_sequences_in_group: 4
norm_mean_type: group
norm_std_type: group

# 训练参数
learning_rate: 1.7e-5
max_steps: 200
save_steps: 50
```

## 🎓 GRPO 算法说明

GRPO (Group Relative Policy Optimization) 是 PPO 的改进版本:

### 核心思想
1. **多样本采样**: 每个问题生成 4 个回答
2. **组内比较**: 在同一组内比较回答质量
3. **相对优势**: 计算相对于组平均的优势
4. **降低方差**: 比 REINFORCE 更稳定

### 为什么用 GRPO？
- ✅ 更适合数学推理任务
- ✅ 训练更稳定
- ✅ 收敛更快
- ✅ 性能更好

## 🔍 监控命令

### 实时查看日志
```bash
tail -f output/logs/deepseek-r1-distill-1.5B-gsm8k-grpo/log_rank_*.log
```

### 监控 GPU 使用
```bash
watch -n 1 nvidia-smi
```

### 检查检查点
```bash
ls -lh /workspace/output/rl_models/deepseek-r1-distill-1.5B-gsm8k-grpo/
```

### 查看训练进度
```bash
# 统计已完成的步数
grep "Step" output/logs/deepseek-r1-distill-1.5B-gsm8k-grpo/log_rank_*.log | tail -10
```

## ⚠️ 常见问题

### 1. 内存不足 (OOM)

**症状**: `CUDA out of memory`

**解决方案**:
```yaml
# 修改 gsm8k_grpo_async.yaml
rollout_batch_size: 8      # 从 16 减到 8
response_length: 512       # 从 1024 减到 512
num_return_sequences_in_group: 2  # 从 4 减到 2
```

### 2. 模型未找到

**症状**: `Model not found`

**解决方案**:
```bash
cd /workspace/models
python download_modelscope.py --model deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B

# 验证
ls -lh /workspace/models/DeepSeek-R1-Distill-Qwen-1.5B
```

### 3. 数据未找到

**症状**: `FileNotFoundError: data/gsm8k_train.jsonl`

**解决方案 A**: 准备 GSM8K 数据
```bash
cd /workspace/ROLL
python examples/deepseek-r1-distill-1.5B-gsm8k-grpo/prepare_gsm8k_data.py
```

**解决方案 B**: 使用现有数据
```bash
# 修改配置文件，使用 data/math_deepmath_deal.jsonl
```

### 4. 训练太慢

**可能原因**:
- 批次太小
- GPU 利用率低
- 序列太长

**优化方案**:
```yaml
# 如果内存充足，增加批次
rollout_batch_size: 32  # 从 16 增加

# 或增加采样数
num_return_sequences_in_group: 8  # 从 4 增加
```

### 5. 训练不收敛

**可能原因**:
- 学习率不合适
- 数据质量问题
- 奖励函数问题

**调试方案**:
```bash
# 1. 检查奖励是否正常
grep "reward" output/logs/*/log_rank_*.log

# 2. 检查损失是否下降
grep "loss" output/logs/*/log_rank_*.log

# 3. 尝试调整学习率
# 在配置文件中修改 learning_rate
```

## 🎯 性能优化建议

### 如果内存充足 (< 20GB 使用)

```yaml
# 增加吞吐量
rollout_batch_size: 32
num_return_sequences_in_group: 8
response_length: 2048
```

### 如果内存紧张 (> 22GB 使用)

```yaml
# 减少内存使用
rollout_batch_size: 8
num_return_sequences_in_group: 2
response_length: 512
```

### 如果训练太慢

```yaml
# 优化速度
gradient_accumulation_steps: 8  # 从 16 减少
rollout_batch_size: 32          # 增加实际批次
```

## 📈 训练后评估

### 1. 在测试集上评估

```bash
# TODO: 添加评估脚本
# 评估 GSM8K 测试集准确率
```

### 2. 对比基线模型

```bash
# 基线: DeepSeek-R1-Distill-Qwen-1.5B 原始模型
# 训练后: 你的 RL 训练模型
# 对比指标: GSM8K 准确率
```

### 3. 分析改进

- 查看哪些类型的问题改进最大
- 分析失败案例
- 调整超参数再次训练

## 🔄 迭代优化

### 第一轮训练
1. 使用默认配置
2. 训练 200 步
3. 评估性能

### 第二轮训练
1. 根据结果调整学习率
2. 尝试不同的采样数
3. 调整温度参数

### 第三轮训练
1. 增加训练步数
2. 使用更大的批次
3. 微调奖励函数

## 📚 参考资源

- **GRPO 论文**: Group Relative Policy Optimization
- **GSM8K 数据集**: https://huggingface.co/datasets/gsm8k
- **DeepSeek-R1**: https://github.com/deepseek-ai/DeepSeek-R1
- **ROLL 文档**: https://github.com/yourusername/ROLL

## 💡 提示和技巧

### 1. 数据准备
- 优先使用 GSM8K 数据（更标准）
- 也可以用现有数学数据快速测试
- 确保数据格式正确（JSONL）

### 2. 训练监控
- 实时查看日志了解训练状态
- 监控 GPU 使用率
- 定期检查检查点

### 3. 超参数调优
- 从默认配置开始
- 一次只改一个参数
- 记录每次实验的结果

### 4. 问题排查
- 先查看日志文件
- 检查 GPU 内存使用
- 参考 CHECKLIST.md

## 🎉 总结

这个配置已经完全适配你的环境:

- ✅ 模型: DeepSeek-R1-Distill-Qwen-1.5B
- ✅ GPU: 2 个 (n_nodes=1, n_gpus_per_node=2)
- ✅ 算法: GRPO (异步训练)
- ✅ 数据: GSM8K 或现有数学数据
- ✅ 文档: 完整的中英文文档

**现在就可以开始训练了！** 🚀

## 📞 获取帮助

遇到问题时的查找顺序:

1. **QUICKSTART.md** - 快速开始和常见问题
2. **CHECKLIST.md** - 检查配置是否正确
3. **README.md** - 完整的技术文档
4. **MIGRATION_NOTES.md** - 配置细节和对比
5. **日志文件** - 查看具体错误信息

## 🚦 下一步

1. ✅ 阅读本文档
2. ⏳ 运行 CHECKLIST.md 中的检查脚本
3. ⏳ 准备数据
4. ⏳ 启动训练
5. ⏳ 监控和优化

**祝训练顺利！** 🎊

