# DeepSeek-R1-Distill-1.5B GSM8K GRPO - 8 GPU 配置指南

## 硬件配置

您的系统配置：
- **8 x NVIDIA GeForce RTX 4090** (每个 24GB 显存)
- **单节点 8 GPU 配置**

## GPU 分配策略

### 配置文件: `gsm8k_grpo_async_8gpu.yaml`

```yaml
num_gpus_per_node: 8

# GPU 分配：
# - GPU 0-5 (6个GPU): Actor Training + Reference Model
# - GPU 6-7 (2个GPU): Actor Inference (SGLang)
# - GPU 0-7 (8个GPU): Rewards (分布式计算)
```

### 详细 GPU 映射

| 组件 | GPU 设备 | 说明 |
|------|---------|------|
| **actor_train** | GPU 0-5 (6个) | 策略网络训练，使用 Megatron |
| **actor_infer** | GPU 6-7 (2个) | 异步推理生成，使用 SGLang |
| **reference** | GPU 0-5 (6个) | 参考模型，与训练共享 GPU |
| **rewards** | GPU 0-7 (8个) | 奖励计算，world_size=8 |

### 为什么这样分配？

1. **Training (6 GPUs)**: 1.5B 模型不大，6个GPU可以获得更好的训练吞吐量
2. **Inference (2 GPUs)**: SGLang 推理引擎在 2 个 GPU 上对 1.5B 模型足够高效
3. **Reference (共享)**: 参考模型只做前向传播，可以与训练共享 GPU
4. **Rewards (8 GPUs)**: 数学奖励计算可以利用所有 GPU 并行

## 关键参数调整 (相比 2 GPU 配置)

### 1. 批次大小

```yaml
# 2 GPU 配置
rollout_batch_size: 16

# 8 GPU 配置  
rollout_batch_size: 64  # 4倍增加
```

**原因**: 更多 GPU 可以处理更大的批次，提高训练效率。

### 2. 梯度累积步数

```yaml
# 2 GPU 配置
gradient_accumulation_steps: 16

# 8 GPU 配置
gradient_accumulation_steps: 11  # 减少，因为有更多GPU
```

**计算**: `effective_batch_size = per_device_batch_size × num_gpus × grad_accum_steps`
- 2 GPU: `1 × 1 × 16 = 16` (原始配置实际只用1个GPU训练)
- 8 GPU: `1 × 6 × 11 ≈ 66` (类似的有效批次大小)

### 3. 数据处理

```yaml
# 2 GPU 配置
preprocessing_num_workers: 8

# 8 GPU 配置
preprocessing_num_workers: 16  # 更多并行数据加载
```

### 4. 推理批次大小

```yaml
# 2 GPU 配置
infer_batch_size: 2

# 8 GPU 配置
infer_batch_size: 4  # 所有组件都增加
```

**原因**: RTX 4090 有 24GB 显存，可以处理更大的批次。

### 5. Reward World Size

```yaml
# 2 GPU 配置
rewards:
  math_rule:
    world_size: 2

# 8 GPU 配置
rewards:
  math_rule:
    world_size: 8  # 使用全部8个GPU
```

## 性能预期

### 训练速度

| 配置 | 预期速度 | 说明 |
|------|---------|------|
| 2 GPU | ~5-10 steps/min | 基准 |
| 8 GPU | ~20-40 steps/min | **4x 更快** (理论上) |

实际速度取决于：
- 数据加载速度
- 奖励计算复杂度
- 通信开销

### 显存使用估计

| GPU | 预期显存使用 | 说明 |
|-----|-------------|------|
| GPU 0-5 | ~16-18 GB | 训练 + 参考模型 |
| GPU 6-7 | ~12-14 GB | SGLang 推理 |

**安全边界**: 所有 GPU 都在 24GB 显存的 75% 以内。

### 吞吐量提升

- **Batch size**: 16 → 64 (**4x**)
- **Training GPUs**: 1 → 6 (**6x** 并行度)
- **总体提升**: 预计 **3-4x** 实际加速

## 配置验证

### 1. 检查 GPU 可用性

```bash
nvidia-smi
```

确保所有 8 个 GPU 都是空闲状态。

### 2. 检查模型路径

```bash
ls -lh /workspace/models/DeepSeek-R1-Distill-Qwen-1.5B
```

### 3. 检查数据文件

```bash
ls -lh /workspace/ROLL/data/gsm8k_train.jsonl
ls -lh /workspace/ROLL/data/gsm8k_test.jsonl
```

## 启动训练

### 使用新配置

```bash
cd /workspace/ROLL

# 方法 1: 直接运行
python examples/start_rlvr_pipeline.py \
  --config examples/deepseek-r1-distill-1.5B-gsm8k-grpo/gsm8k_grpo_async_8gpu.yaml

# 方法 2: 修改运行脚本
# 编辑 run_gsm8k_grpo.sh，将配置文件改为 gsm8k_grpo_async_8gpu.yaml
bash examples/deepseek-r1-distill-1.5B-gsm8k-grpo/run_gsm8k_grpo.sh
```

## 监控

### 实时日志

```bash
# 主日志
tail -f output/logs/deepseek-r1-distill-1.5B-gsm8k-grpo-8gpu/log_rank_0.log

# 所有进程
watch -n 1 "nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv"
```

### TensorBoard (可选)

```bash
tensorboard --logdir=output/logs
```

## 进阶调优

如果显存充足，可以进一步优化：

### 选项 1: 增加批次大小

```yaml
rollout_batch_size: 128  # 从 64 增加
```

### 选项 2: 增加序列长度

```yaml
response_length: 2048  # 从 1024 增加，支持更长推理链
```

### 选项 3: 更多采样

```yaml
num_return_sequences_in_group: 8  # 从 4 增加，GRPO 效果更好
```

### 选项 4: 启用张量并行 (大模型)

```yaml
actor_train:
  strategy_args:
    strategy_config:
      tensor_model_parallel_size: 2  # 每2个GPU并行一个模型副本
```

**注意**: 1.5B 模型不需要张量并行，这个选项适用于 7B+ 模型。

## 故障排除

### OOM (显存不足)

如果遇到 OOM：

1. **降低批次大小**
   ```yaml
   rollout_batch_size: 32  # 从 64 减少
   ```

2. **降低推理批次**
   ```yaml
   infer_batch_size: 2  # 从 4 减少
   ```

3. **降低 SGLang 显存占用**
   ```yaml
   actor_infer:
     strategy_args:
       strategy_config:
         mem_fraction_static: 0.75  # 从 0.85 减少
   ```

### GPU 利用率低

如果 GPU 利用率 < 50%：

1. **增加批次大小** (如果显存允许)
2. **检查数据加载**: 增加 `preprocessing_num_workers`
3. **检查 I/O 瓶颈**: 使用 SSD 存储数据

### 训练速度慢

1. **检查网络通信**: 确保使用 NVLink/PCIe 高速互联
2. **优化奖励计算**: Math reward 是瓶颈，可以考虑缓存结果
3. **减少日志**: `logging_steps: 10` (从 1 增加)

## 配置对比总结

| 参数 | 2 GPU | 8 GPU | 变化 |
|------|-------|-------|------|
| `num_gpus_per_node` | 2 | 8 | 4x |
| `rollout_batch_size` | 16 | 64 | 4x |
| `gradient_accumulation_steps` | 16 | 11 | 调整 |
| `actor_train.device_mapping` | GPU 0 | GPU 0-5 | 6x |
| `actor_infer.device_mapping` | GPU 1 | GPU 6-7 | 2x |
| `reference.device_mapping` | GPU 0 | GPU 0-5 | 共享 |
| `rewards.world_size` | 2 | 8 | 4x |
| `infer_batch_size` | 2 | 4 | 2x |
| `preprocessing_num_workers` | 8 | 16 | 2x |

## 预期结果

使用 8 GPU 配置，你应该能够：

1. **训练速度**: 达到原来 2 GPU 配置的 **3-4x**
2. **吞吐量**: 每分钟处理更多样本
3. **收敛**: 相同或更好的收敛速度
4. **显存**: 舒适运行，利用率 60-70%

## 下一步

训练完成后：

1. **评估模型**: 在 GSM8K 测试集上评估
2. **对比基准**: 与 base model 对比准确率提升
3. **扩展训练**: 如果效果好，可以训练更多 steps
4. **调整超参**: 基于结果微调学习率、batch size 等

## 技术细节

### device_mapping 语法

```python
# device_mapping 是一个字符串，会被 eval() 执行
"list(range(0,6))"  # 生成 [0, 1, 2, 3, 4, 5]
"list(range(6,8))"  # 生成 [6, 7]
```

### world_size 计算

```python
world_size = len(device_mapping) // num_gpus_per_worker
```

对于 reward worker:
- `device_mapping` 不显式指定时，使用 Ray 自动分配
- `world_size: 8` 表示创建 8 个 reward worker 实例
- 每个 worker 可能使用部分或全部 GPU（取决于实现）

### Megatron 并行策略

```yaml
tensor_model_parallel_size: 1    # 模型张量并行度（不分割）
pipeline_model_parallel_size: 1   # 流水线并行度（不分割）
sequence_parallel: false          # 序列并行（不启用）
use_distributed_optimizer: false  # 分布式优化器（不启用）
```

对于 1.5B 模型，不需要模型并行，使用数据并行即可。

### SGLang 配置

```yaml
strategy_name: sglang
strategy_config:
  mem_fraction_static: 0.85  # 使用 85% GPU 显存
  load_format: dummy         # 快速加载（用于调试/测试）
```

SGLang 是高性能推理引擎，支持：
- 高效 KV cache 管理
- 动态批处理
- 连续批处理 (continuous batching)

## 参考资料

- [ROLL 文档](https://github.com/yourusername/ROLL)
- [Megatron-LM](https://github.com/NVIDIA/Megatron-LM)
- [SGLang](https://github.com/sgl-project/sglang)
- [GRPO 论文](https://arxiv.org/abs/2402.03300)
- [GSM8K Dataset](https://huggingface.co/datasets/gsm8k)

## 常见问题 (FAQ)

### Q: 为什么不是 GPU 0-3 训练，GPU 4-7 推理？

A: 可以！你可以这样修改：

```yaml
actor_train:
  device_mapping: "list(range(0,4))"  # GPU 0-3

actor_infer:
  device_mapping: "list(range(4,8))"  # GPU 4-7

reference:
  device_mapping: "list(range(0,4))"  # GPU 0-3
```

这是一个 4+4 的平衡配置。我推荐 6+2 是因为：
- 训练比推理更计算密集
- SGLang 推理引擎在 2 GPU 上对 1.5B 模型已经很快
- 更多 GPU 用于训练可以提高整体吞吐量

### Q: reward world_size 一定要是 8 吗？

A: 不一定。你可以设置为 2、4、8 等。更大的 world_size 意味着：
- 更多并行 reward 计算
- 可能更快（如果 reward 是瓶颈）
- 更多显存占用

对于简单的 math reward，world_size=4 或 8 都可以。

### Q: 可以用全部 8 个 GPU 做训练吗？

A: 不建议。异步训练模式需要：
- 专用的推理 GPU (actor_infer)
- 专用的训练 GPU (actor_train)

如果共享 GPU，会导致：
- 推理和训练竞争资源
- 性能显著下降
- 可能出现死锁

### Q: 需要修改学习率吗？

A: 批次大小变化时，通常需要调整学习率：

```yaml
# 线性缩放规则
learning_rate_2gpu = 1.7e-5
learning_rate_8gpu = 1.7e-5 * sqrt(64/16) = 3.4e-5  # 如果使用 sqrt 缩放

# 或保持不变
learning_rate_8gpu = 1.7e-5  # 保守方案
```

我的配置保持 `1.7e-5` 不变（保守方案）。如果收敛慢，可以尝试增加到 `2.5e-5` 或 `3.4e-5`。

---

**最后更新**: 2025-11-22  
**配置版本**: 8 GPU Async GRPO  
**测试状态**: 待验证



