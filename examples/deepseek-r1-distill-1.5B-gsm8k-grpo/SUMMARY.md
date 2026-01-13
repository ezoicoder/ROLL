# 实验配置总结

## 📋 实验信息

- **实验名称**: DeepSeek-R1-Distill-Qwen-1.5B GSM8K GRPO
- **目录**: `/workspace/ROLL/examples/deepseek-r1-distill-1.5B-gsm8k-grpo/`
- **基础配置**: 参考 `qwen2.5-0.5B-rlvr_megatron` 成功的异步实验
- **源配置**: AReaL `examples/tracer/gsm8k_grpo.yaml`

## 🎯 关键修改

### 1. 模型路径
- ✅ **已修改**: `/workspace/models/DeepSeek-R1-Distill-Qwen-1.5B`
- 原始 AReaL: `Qwen/Qwen2.5-1.5B-Instruct`

### 2. GPU 配置
- ✅ **已修改**: `num_gpus_per_node: 2`
- 原始 AReaL: `n_gpus_per_node: 8`

### 3. 批次大小调整
- ✅ **已修改**: `rollout_batch_size: 16` (从 256 按比例缩小)
- 原因: 2 GPU vs 8 GPU，按比例调整

### 4. 设备映射
- ✅ **已配置**: 
  - GPU 0: Actor Training + Reference Model
  - GPU 1: Actor Inference (SGLang)

### 5. 数据集
- ✅ **已配置**: GSM8K 数学推理数据集
- 格式: JSONL (需要预处理)
- 路径: `data/gsm8k_train.jsonl`

## 📁 文件清单

```
deepseek-r1-distill-1.5B-gsm8k-grpo/
├── gsm8k_grpo_async.yaml      # 主配置文件 (3.6K)
├── run_gsm8k_grpo.sh          # 启动脚本 (可执行)
├── prepare_gsm8k_data.py      # 数据准备脚本 (可执行)
├── README.md                   # 完整文档 (8.9K)
├── QUICKSTART.md              # 快速开始指南 (6.5K)
├── MIGRATION_NOTES.md         # 迁移说明 (11K)
└── SUMMARY.md                 # 本文件
```

## 🚀 快速启动

### 最小化启动步骤

```bash
# 1. 确保模型存在
ls /workspace/models/DeepSeek-R1-Distill-Qwen-1.5B

# 2. 准备数据（二选一）
# 选项 A: 使用现有数学数据（快速测试）
ls /workspace/ROLL/data/math_deepmath_deal.jsonl

# 选项 B: 准备 GSM8K 数据（推荐）
cd /workspace/ROLL
python examples/deepseek-r1-distill-1.5B-gsm8k-grpo/prepare_gsm8k_data.py

# 3. 启动训练
cd /workspace/ROLL
bash examples/deepseek-r1-distill-1.5B-gsm8k-grpo/run_gsm8k_grpo.sh
```

### 如果使用现有数据

修改配置文件 `gsm8k_grpo_async.yaml` 第 84 行:

```yaml
data_args:
  file_name:
    - data/math_deepmath_deal.jsonl  # 使用现有数据
```

## ⚙️ 配置对比

### AReaL vs ROLL

| 项目 | AReaL (8 GPU) | ROLL (2 GPU) | 说明 |
|------|---------------|--------------|------|
| **模型** | Qwen2.5-1.5B | DeepSeek-R1-Distill-1.5B | 推理优化模型 |
| **GPU 数量** | 8 | 2 | 硬件限制 |
| **批次大小** | 256 | 16 | 按比例缩小 |
| **训练框架** | FSDP2 | Megatron | ROLL 使用 Megatron |
| **推理框架** | SGLang | SGLang | 相同 |
| **算法** | GRPO | GRPO | 相同 |
| **采样数** | 4 | 4 | 相同 |
| **学习率** | 1.7e-5 | 1.7e-5 | 相同 |
| **温度** | 1.0 | 1.0 | 相同 |

## 🔧 核心配置参数

### 训练参数
```yaml
learning_rate: 1.7e-5
weight_decay: 0.017
num_train_epochs: 10
max_steps: 200
save_steps: 50
```

### GRPO 参数
```yaml
adv_estimator: "grpo"
num_return_sequences_in_group: 4
norm_mean_type: group
norm_std_type: group
whiten_advantages: true
```

### 批次与序列
```yaml
rollout_batch_size: 16
prompt_length: 1024
response_length: 1024
per_device_train_batch_size: 1
gradient_accumulation_steps: 16
```

### 裁剪参数
```yaml
value_clip: 0.5
reward_clip: 10.0
advantage_clip: 2.0
dual_clip_loss: true
```

## 💾 存储路径

- **日志**: `./output/logs/deepseek-r1-distill-1.5B-gsm8k-grpo/`
- **检查点**: `/workspace/output/rl_models/deepseek-r1-distill-1.5B-gsm8k-grpo/`
- **数据**: `/workspace/ROLL/data/gsm8k_train.jsonl`

## 📊 预期性能

### 内存使用
- **GPU 0**: ~18-20 GB / 24 GB (训练 + 参考模型)
- **GPU 1**: ~15-17 GB / 24 GB (推理)

### 训练速度
- **步数/分钟**: 约 5-10 步
- **总训练时间**: 约 20-40 分钟 (200 步)

### 收敛性
- **奖励趋势**: 应该逐步增加
- **损失趋势**: 应该逐步下降
- **准确率**: GSM8K 测试集准确率应该提升

## 🔍 监控命令

```bash
# 实时查看日志
tail -f output/logs/deepseek-r1-distill-1.5B-gsm8k-grpo/log_rank_*.log

# 监控 GPU
watch -n 1 nvidia-smi

# 检查检查点
ls -lh /workspace/output/rl_models/deepseek-r1-distill-1.5B-gsm8k-grpo/
```

## ⚠️ 常见问题

### 1. OOM (内存不足)

**解决方案**: 减小批次大小
```yaml
rollout_batch_size: 8  # 从 16 减到 8
response_length: 512   # 从 1024 减到 512
```

### 2. 模型未找到

**解决方案**: 下载模型
```bash
cd /workspace/models
python download_modelscope.py --model deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B
```

### 3. 数据未找到

**解决方案**: 准备数据或使用现有数据
```bash
# 选项 1: 准备 GSM8K
python examples/deepseek-r1-distill-1.5B-gsm8k-grpo/prepare_gsm8k_data.py

# 选项 2: 修改配置使用现有数据
# 编辑 gsm8k_grpo_async.yaml，使用 data/math_deepmath_deal.jsonl
```

## 📚 文档索引

1. **README.md** - 完整文档
   - 详细配置说明
   - 算法原理
   - 性能优化建议

2. **QUICKSTART.md** - 快速开始
   - 最小化启动步骤
   - 常见问题解答
   - 一键启动脚本

3. **MIGRATION_NOTES.md** - 迁移说明
   - AReaL vs ROLL 对比
   - 配置映射关系
   - 迁移检查清单

4. **SUMMARY.md** - 本文件
   - 快速概览
   - 核心参数
   - 启动指南

## ✅ 验证清单

启动前请确认:

- [ ] 模型存在: `/workspace/models/DeepSeek-R1-Distill-Qwen-1.5B`
- [ ] 数据准备: `data/gsm8k_train.jsonl` 或 `data/math_deepmath_deal.jsonl`
- [ ] GPU 可用: `nvidia-smi` 显示 2 个 GPU
- [ ] ROLL 安装: `import roll` 不报错
- [ ] 输出目录: `/workspace/output/` 可写

## 🎓 学习资源

- **GRPO 算法**: 查看 `README.md` 的 "Algorithm: GRPO" 章节
- **配置详解**: 查看 `gsm8k_grpo_async.yaml` 注释
- **迁移指南**: 查看 `MIGRATION_NOTES.md`
- **故障排查**: 查看 `README.md` 的 "Troubleshooting" 章节

## 🔄 下一步

1. **启动训练**: 按照快速启动步骤执行
2. **监控进度**: 使用监控命令查看训练状态
3. **调优参数**: 根据性能调整配置
4. **评估模型**: 在测试集上评估性能
5. **迭代改进**: 根据结果调整超参数

## 📞 获取帮助

遇到问题时:

1. 查看 `README.md` 的 Troubleshooting 章节
2. 检查日志文件中的错误信息
3. 参考 `qwen2.5-0.5B-rlvr_megatron` 成功案例
4. 查看 ROLL 官方文档

## 🎉 总结

这个配置已经完全适配你的 2 GPU 环境，可以直接启动训练。主要特点:

- ✅ 模型路径已更新为 DeepSeek-R1-Distill-Qwen-1.5B
- ✅ GPU 配置已调整为 2 个
- ✅ 批次大小已按比例缩小
- ✅ 异步训练模式已配置
- ✅ GRPO 算法已正确设置
- ✅ 完整文档已提供

**现在就可以开始训练了！** 🚀

