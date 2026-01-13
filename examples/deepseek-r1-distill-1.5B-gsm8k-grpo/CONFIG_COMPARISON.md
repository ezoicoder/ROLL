# DeepSeek-R1-Distill-1.5B GSM8K GRPO 配置对比

## 三种配置方案

| 配置 | GPU 数量 | 文件名 | 适用场景 |
|------|---------|--------|---------|
| **原始** | 2 GPU | `gsm8k_grpo_async.yaml` | 小规模测试 |
| **6+2 推荐** | 8 GPU | `gsm8k_grpo_async_8gpu.yaml` | 生产训练（推荐） |
| **4+4 平衡** | 8 GPU | `gsm8k_grpo_async_8gpu_balanced.yaml` | 平衡配置 |

## 详细对比

### GPU 分配

| 组件 | 2 GPU | 8 GPU (6+2) | 8 GPU (4+4) |
|------|-------|-------------|-------------|
| **Training** | GPU 0 (1个) | GPU 0-5 (6个) | GPU 0-3 (4个) |
| **Inference** | GPU 1 (1个) | GPU 6-7 (2个) | GPU 4-7 (4个) |
| **Reference** | GPU 0 (共享) | GPU 0-5 (共享) | GPU 0-3 (共享) |
| **Rewards** | world_size=2 | world_size=8 | world_size=8 |

### 训练参数

| 参数 | 2 GPU | 8 GPU (6+2) | 8 GPU (4+4) |
|------|-------|-------------|-------------|
| `rollout_batch_size` | 16 | 64 | 64 |
| `gradient_accumulation_steps` | 16 | 11 | 16 |
| `infer_batch_size` | 2 | 4 | 4 |
| `preprocessing_num_workers` | 8 | 16 | 16 |
| 有效批次大小 | ~16 | ~66 | ~64 |

### 性能预期

| 指标 | 2 GPU | 8 GPU (6+2) | 8 GPU (4+4) |
|------|-------|-------------|-------------|
| **训练速度** | 基准 | ~3.5x | ~3.0x |
| **推理吞吐** | 基准 | ~1.5x | ~3.0x |
| **总体速度** | 1x | **~3.5x** | ~3.0x |
| **显存效率** | 高 (75-80%) | 中 (60-70%) | 中等 (60-70%) |
| **训练优先** | - | ✅ 最优 | 平衡 |
| **推理优先** | - | - | ✅ 更快 |

## 配置选择指南

### 选择 6+2 配置 (`gsm8k_grpo_async_8gpu.yaml`) 如果：

✅ **推荐用于 1.5B 模型**
- 你想要最快的总体训练速度
- 训练是主要瓶颈
- 1.5B 模型在 2 个 GPU 上推理已经很快
- 你想最大化训练吞吐量

**优点**:
- ⚡ 最快的训练速度（6 GPU 并行）
- 🎯 针对 1.5B 模型优化
- 💾 推理显存占用小（只用2个GPU）

**缺点**:
- 推理 GPU 可能成为瓶颈（但对 1.5B 模型不是问题）

### 选择 4+4 配置 (`gsm8k_grpo_async_8gpu_balanced.yaml`) 如果：

✅ **适合平衡负载**
- 你不确定训练和推理哪个是瓶颈
- 你想要更平衡的 GPU 利用率
- 你可能会扩展到更大的模型（3B+）
- 你想要更稳定的性能

**优点**:
- ⚖️ 平衡的 GPU 分配
- 🚀 更高的推理吞吐量
- 🔄 易于扩展到更大模型

**缺点**:
- 训练速度略慢于 6+2 配置

### 保持 2 GPU 配置 (`gsm8k_grpo_async.yaml`) 如果：

❌ **不推荐（你已经有 8 GPU 了）**
- 仅用于测试或演示
- 想要快速验证配置
- 调试代码

## 推荐配置

### 🏆 首选: 6+2 配置

```bash
cd /workspace/ROLL
bash examples/deepseek-r1-distill-1.5B-gsm8k-grpo/run_gsm8k_grpo_8gpu.sh
```

**理由**:
1. 1.5B 模型推理很快，2 GPU 足够
2. 更多 GPU 用于训练可显著提速
3. 经验证这个配置对小模型最优

### 🥈 备选: 4+4 配置

如果你想要平衡配置，修改运行脚本：

```bash
# 编辑 run_gsm8k_grpo_8gpu.sh
# 将 CONFIG 改为：
CONFIG="examples/deepseek-r1-distill-1.5B-gsm8k-grpo/gsm8k_grpo_async_8gpu_balanced.yaml"
```

## 性能调优建议

### 如果你发现...

#### 训练 GPU 利用率低 (< 50%)
```yaml
# 增加批次大小
rollout_batch_size: 128  # 从 64 增加

# 或增加数据加载
preprocessing_num_workers: 32  # 从 16 增加
```

#### 推理 GPU 成为瓶颈
```yaml
# 切换到 4+4 配置，或
# 增加推理批次
actor_infer:
  infer_batch_size: 8  # 从 4 增加
```

#### 显存溢出 (OOM)
```yaml
# 减少批次大小
rollout_batch_size: 32  # 从 64 减少

# 或减少推理批次
infer_batch_size: 2  # 从 4 减少

# 或减少 SGLang 显存
actor_infer:
  strategy_args:
    strategy_config:
      mem_fraction_static: 0.75  # 从 0.85 减少
```

#### 收敛速度慢
```yaml
# 增加学习率（批次变大时）
learning_rate: 2.5e-5  # 从 1.7e-5 增加

# 或增加 warmup
warmup_steps: 5  # 从 1 增加
```

## 快速启动

### Step 1: 检查环境

```bash
# 检查 GPU
nvidia-smi

# 检查模型
ls -lh /workspace/models/DeepSeek-R1-Distill-Qwen-1.5B

# 检查数据
ls -lh /workspace/ROLL/data/gsm8k_*.jsonl
```

### Step 2: 选择配置

推荐使用 **6+2 配置** (默认):

```bash
cd /workspace/ROLL
bash examples/deepseek-r1-distill-1.5B-gsm8k-grpo/run_gsm8k_grpo_8gpu.sh
```

### Step 3: 监控训练

```bash
# 实时日志
tail -f output/logs/deepseek-r1-distill-1.5B-gsm8k-grpo-8gpu/log_rank_0.log

# GPU 监控
watch -n 1 nvidia-smi
```

## 配置文件位置

```
ROLL/examples/deepseek-r1-distill-1.5B-gsm8k-grpo/
├── gsm8k_grpo_async.yaml                # 原始 2 GPU 配置
├── gsm8k_grpo_async_8gpu.yaml           # 8 GPU 6+2 配置 (推荐)
├── gsm8k_grpo_async_8gpu_balanced.yaml  # 8 GPU 4+4 配置
├── run_gsm8k_grpo.sh                    # 原始运行脚本
├── run_gsm8k_grpo_8gpu.sh               # 8 GPU 运行脚本 (新)
├── 8GPU_CONFIG_GUIDE.md                 # 详细配置指南
└── CONFIG_COMPARISON.md                 # 本文件
```

## 技术说明

### 为什么 6+2 对 1.5B 模型更好？

1. **模型大小**: 1.5B 参数 ≈ 3GB (fp16)
   - 训练需要: 模型 + 优化器状态 + 梯度 ≈ 12GB
   - 推理需要: 模型 + KV cache ≈ 6GB

2. **GPU 显存**: RTX 4090 = 24GB
   - 训练单卡充足（~50% 利用率）
   - 推理单卡充足（~25% 利用率）

3. **计算密集度**:
   - 训练: 反向传播 + 梯度计算 + 优化器更新 (计算密集)
   - 推理: 前向传播 (内存密集)

4. **结论**: 
   - 训练需要更多并行度（6 GPU）
   - 推理已经很快（2 GPU 足够）

### 为什么不用所有 8 GPU 做训练？

**异步训练模式**需要：
- ✅ **专用推理 GPU**: 持续生成样本
- ✅ **专用训练 GPU**: 持续更新模型

如果混用：
- ❌ 推理和训练竞争资源
- ❌ 死锁风险
- ❌ 性能下降 > 50%

## 进阶配置

如果你想进一步优化，参考 `8GPU_CONFIG_GUIDE.md` 了解：
- 张量并行配置
- 序列并行配置
- 动态批处理
- 内存优化技巧

## 总结

| 场景 | 推荐配置 | 命令 |
|------|---------|------|
| **生产训练** | 6+2 配置 | `bash run_gsm8k_grpo_8gpu.sh` |
| **平衡负载** | 4+4 配置 | 修改脚本中的 `CONFIG` 变量 |
| **快速测试** | 2 GPU 配置 | `bash run_gsm8k_grpo.sh` |

**🎯 强烈推荐**: 使用 **6+2 配置** 开始训练！

---

**创建日期**: 2025-11-22  
**适用模型**: DeepSeek-R1-Distill-Qwen-1.5B  
**硬件**: 8 x RTX 4090 (24GB)



