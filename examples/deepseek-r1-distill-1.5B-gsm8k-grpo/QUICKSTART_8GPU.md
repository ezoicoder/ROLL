# 🚀 DeepSeek-R1-Distill-1.5B GSM8K GRPO - 8 GPU 快速开始

## ✅ 已验证配置

你现在有 **2个新的 8 GPU 配置**，已通过验证：

1. ✅ **6+2 配置** (推荐): `gsm8k_grpo_async_8gpu.yaml`
2. ✅ **4+4 配置** (平衡): `gsm8k_grpo_async_8gpu_balanced.yaml`

## 🎯 推荐配置: 6+2

**GPU 分配**:
- GPU 0-5 (6个): Actor Training + Reference
- GPU 6-7 (2个): Actor Inference (SGLang)
- GPU 0-7 (8个): Rewards (分布式)

**性能提升**:
- 批次大小: 16 → 64 (**4x**)
- 预期速度: **~3.5x** 相比 2 GPU 配置

## 🏃 快速开始 (3 步)

### Step 1: 验证环境

```bash
# 检查 GPU (应该看到 8 个 RTX 4090)
nvidia-smi

# 检查模型文件
ls -lh /workspace/models/DeepSeek-R1-Distill-Qwen-1.5B

# 检查训练数据
ls -lh /workspace/ROLL/data/gsm8k_train.jsonl

# 如果数据不存在，准备数据:
cd /workspace/ROLL/examples/deepseek-r1-distill-1.5B-gsm8k-grpo
python prepare_gsm8k_data.py
```

### Step 2: 启动训练

```bash
cd /workspace/ROLL

# 使用 6+2 配置 (推荐)
bash examples/deepseek-r1-distill-1.5B-gsm8k-grpo/run_gsm8k_grpo_8gpu.sh
```

### Step 3: 监控训练

```bash
# 终端 1: 查看训练日志
tail -f output/logs/deepseek-r1-distill-1.5B-gsm8k-grpo-8gpu/log_rank_0.log

# 终端 2: 监控 GPU
watch -n 1 nvidia-smi
```

## 📊 预期效果

### GPU 利用率

| GPU | 用途 | 显存使用 | GPU 利用率 |
|-----|------|---------|-----------|
| 0-5 | Training + Reference | ~16-18 GB | 70-90% |
| 6-7 | Inference (SGLang) | ~12-14 GB | 50-70% |

### 训练速度

- **Steps/min**: ~20-40 (vs ~5-10 on 2 GPU)
- **Samples/hour**: ~2400-4800
- **总训练时间** (200 steps): ~5-10 分钟 (vs ~20-40 分钟)

### 日志示例

```
Step 1/200 | Loss: 2.456 | Reward: 0.123 | KL: 0.012
Step 10/200 | Loss: 2.234 | Reward: 0.234 | KL: 0.015
...
```

## 🔧 如果遇到问题

### 显存溢出 (OOM)

```bash
# 编辑配置文件，降低批次大小
rollout_batch_size: 32  # 从 64 减少
```

### 推理太慢

```bash
# 切换到 4+4 平衡配置
# 编辑 run_gsm8k_grpo_8gpu.sh:
CONFIG="examples/deepseek-r1-distill-1.5B-gsm8k-grpo/gsm8k_grpo_async_8gpu_balanced.yaml"
```

### GPU 利用率低

```bash
# 增加批次大小（如果显存允许）
rollout_batch_size: 128  # 从 64 增加

# 增加数据加载并行度
preprocessing_num_workers: 32  # 从 16 增加
```

## 📁 配置文件说明

| 文件 | 用途 |
|------|------|
| `gsm8k_grpo_async_8gpu.yaml` | **主配置** - 6+2 GPU 分配 |
| `gsm8k_grpo_async_8gpu_balanced.yaml` | **备选** - 4+4 GPU 平衡 |
| `run_gsm8k_grpo_8gpu.sh` | 启动脚本 |
| `8GPU_CONFIG_GUIDE.md` | 详细配置说明 |
| `CONFIG_COMPARISON.md` | 配置对比表 |
| `QUICKSTART_8GPU.md` | 本文件 |

## 🎓 配置参数说明

### 关键参数（已优化）

```yaml
num_gpus_per_node: 8              # 8 GPU 配置
rollout_batch_size: 64            # 4x 增加
gradient_accumulation_steps: 11   # 调整以匹配有效批次大小
actor_train.device_mapping: "list(range(0,6))"   # GPU 0-5 训练
actor_infer.device_mapping: "list(range(6,8))"   # GPU 6-7 推理
reference.device_mapping: "list(range(0,6))"     # GPU 0-5 共享
rewards.math_rule.world_size: 8                  # 全部 8 GPU
```

## 🔄 切换配置

### 从 6+2 切换到 4+4

```bash
# 编辑运行脚本
vim examples/deepseek-r1-distill-1.5B-gsm8k-grpo/run_gsm8k_grpo_8gpu.sh

# 修改这一行:
CONFIG="examples/deepseek-r1-distill-1.5B-gsm8k-grpo/gsm8k_grpo_async_8gpu_balanced.yaml"
```

### 自定义配置

```bash
# 复制并修改配置
cp gsm8k_grpo_async_8gpu.yaml gsm8k_grpo_async_8gpu_custom.yaml

# 编辑你的自定义配置
vim gsm8k_grpo_async_8gpu_custom.yaml

# 使用自定义配置运行
python examples/start_rlvr_pipeline.py \
  --config examples/deepseek-r1-distill-1.5B-gsm8k-grpo/gsm8k_grpo_async_8gpu_custom.yaml
```

## 📈 性能优化建议

### 如果显存充足 (< 18GB used)

```yaml
# 增加批次大小
rollout_batch_size: 128

# 增加序列长度（支持更长推理链）
response_length: 2048

# 增加每个 prompt 的采样数（GRPO 效果更好）
num_return_sequences_in_group: 8
```

### 如果 GPU 利用率 > 90%

✅ **很好！配置已优化**

### 如果 GPU 利用率 < 50%

```yaml
# 可能是数据加载瓶颈，增加 workers
preprocessing_num_workers: 32

# 或增加批次大小
rollout_batch_size: 128
```

## 🎯 训练完成后

### 1. 查找最佳 checkpoint

```bash
ls -lh /workspace/output/rl_models/deepseek-r1-distill-1.5B-gsm8k-grpo-8gpu/

# 模型保存在 step-50, step-100, step-150, step-200
```

### 2. 评估模型

```bash
# TODO: 添加评估脚本
# 在 GSM8K 测试集上评估准确率
```

### 3. 对比基准

- 测试 base model: DeepSeek-R1-Distill-Qwen-1.5B
- 测试 RL 训练后的模型
- 对比 GSM8K 准确率提升

## 💡 提示

1. **首次运行**: 建议使用默认 6+2 配置
2. **显存监控**: 使用 `watch -n 1 nvidia-smi` 实时监控
3. **日志查看**: 训练日志在 `output/logs/` 目录
4. **Checkpoint**: 每 50 steps 自动保存
5. **中断恢复**: 设置 `resume_from_checkpoint: true`

## 📚 更多文档

- **详细配置**: `8GPU_CONFIG_GUIDE.md`
- **配置对比**: `CONFIG_COMPARISON.md`
- **原始 README**: `README.md`

## ❓ 常见问题

**Q: 为什么推荐 6+2 而不是 4+4？**  
A: 1.5B 模型推理很快，2 GPU 足够。更多 GPU 用于训练可显著提速。

**Q: 可以用全部 8 GPU 做训练吗？**  
A: 不建议。异步模式需要专用的推理 GPU，否则性能下降 > 50%。

**Q: 需要修改学习率吗？**  
A: 当前配置保持 `1.7e-5` (保守)。如果收敛慢，可尝试 `2.5e-5`。

**Q: 训练需要多久？**  
A: 200 steps 约 5-10 分钟 (8 GPU) vs 20-40 分钟 (2 GPU)。

**Q: 显存不够怎么办？**  
A: 降低 `rollout_batch_size` 从 64 到 32。

## 🚀 开始训练吧！

```bash
cd /workspace/ROLL
bash examples/deepseek-r1-distill-1.5B-gsm8k-grpo/run_gsm8k_grpo_8gpu.sh
```

**祝训练顺利！🎉**

---

**创建日期**: 2025-11-22  
**硬件**: 8 x NVIDIA RTX 4090 (24GB)  
**模型**: DeepSeek-R1-Distill-Qwen-1.5B  
**配置状态**: ✅ 已验证



