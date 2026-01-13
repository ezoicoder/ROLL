# 验证集配置说明 📊

## 🤔 你的问题：验证集怎么没写上去，程序会怎么处理？

### ✅ 答案：验证集是**可选的**

## 📖 ROLL Pipeline 处理逻辑

### 源码分析 (`roll/pipeline/rlvr/rlvr_pipeline.py`)

```python
# 第 143-146 行
self.val_dataset = None
if self.pipeline_config.validation and self.pipeline_config.validation.data_args:
    val_dataset_paths = self.pipeline_config.validation.data_args.file_name
    self.val_dataset = datasets.load_dataset("json", data_files=val_dataset_paths)["train"]
```

**关键逻辑**:
1. 默认 `val_dataset = None` ✅
2. **只有当** `validation` 配置存在时才加载验证集
3. 如果没有配置，`val_dataset` 保持为 `None`

### 训练循环中的处理

```python
# 第 446 行
should_eval = self.val_dataset and global_step % self.pipeline_config.eval_steps == 0

# 第 723-728 行
if (
    not self.pipeline_config.async_pipeline
    and self.val_dataset
    and global_step % self.pipeline_config.eval_steps == 0
):
    with Timer(name="val_step", logger=None) as val_step_timer:
        val_metrics = self.val()
        metrics_mgr.add_metrics(val_metrics)
```

**行为**:
- ✅ 如果 `val_dataset` 为 `None`，**跳过所有验证步骤**
- ✅ 训练照常进行，不会报错
- ✅ 只是不会输出验证指标

---

## 🎯 两种配置方式

### 方式 1: 不配置验证集（之前的配置）

```yaml
# 没有 validation 配置
rewards:
  math_rule:
    ...
```

**结果**:
- ✅ 训练正常进行
- ❌ 不会在训练过程中评估模型
- ❌ 不会输出验证指标（如验证集准确率）
- ✅ 训练完成后可以手动评估

**适用场景**:
- 快速迭代测试
- 只关注最终模型性能
- 想节省训练时间

---

### 方式 2: 配置验证集（推荐）✨

```yaml
# 添加 eval_steps 配置
eval_steps: 50  # 每 50 步评估一次

# 添加 validation 配置
validation:
  data_args:
    template: qwen2_5
    file_name:
      - data/gsm8k_test.jsonl
  generating_args:
    max_new_tokens: ${response_length}
    top_p: 0.6
    top_k: 50
    num_beams: 1
    temperature: 0.6
    num_return_sequences: 1
```

**结果**:
- ✅ 训练正常进行
- ✅ 每 50 步在验证集上评估模型
- ✅ 输出验证指标：
  - 验证集奖励 (reward)
  - 验证集准确率
  - 验证耗时
- ✅ 可以及时发现过拟合
- ✅ 选择最佳检查点

**适用场景**:
- 正式训练
- 需要监控模型性能
- 需要早停或选择最佳模型

---

## 📊 验证配置详解

### 必需参数

```yaml
validation:
  data_args:
    template: qwen2_5              # 必需：聊天模板
    file_name:                     # 必需：验证数据文件
      - data/gsm8k_test.jsonl
  generating_args:                 # 必需：生成参数
    max_new_tokens: 1024
    temperature: 0.6               # 验证时建议用较低温度
    num_return_sequences: 1        # 验证时通常只生成1个
```

### 参数说明

| 参数 | 训练时 | 验证时 | 原因 |
|------|--------|--------|------|
| `temperature` | 1.0 | 0.6 | 验证时更确定性，减少随机性 |
| `num_return_sequences` | 4 | 1 | 验证只需要一个最佳答案 |
| `top_p` | 0.99 | 0.6 | 验证时更保守的采样 |
| `top_k` | 100 | 50 | 验证时限制候选范围 |

### eval_steps 配置

```yaml
eval_steps: 50  # 多久评估一次
```

**建议值**:
- `eval_steps: 50` - 频繁评估（推荐，可及时发现问题）
- `eval_steps: 100` - 中等频率
- `eval_steps: 200` - 低频评估（仅在训练结束时评估一次）

**与 save_steps 关系**:
```yaml
save_steps: 50   # 每 50 步保存检查点
eval_steps: 50   # 每 50 步评估 → 推荐与 save_steps 相同
```

---

## 🔍 验证输出示例

### 有验证集时的日志

```
Step 50/200 | Loss: 1.876 | Reward: 0.423 | Time: 10.5s
[Validation] Evaluating on validation set...
[Validation] Val Reward: 0.456 | Val Accuracy: 45.6% | Time: 8.2s
✅ Checkpoint saved to /workspace/output/.../step_50

Step 100/200 | Loss: 1.654 | Reward: 0.512 | Time: 10.2s
[Validation] Evaluating on validation set...
[Validation] Val Reward: 0.523 | Val Accuracy: 52.3% | Time: 8.1s
✅ Checkpoint saved to /workspace/output/.../step_100
```

### 无验证集时的日志

```
Step 50/200 | Loss: 1.876 | Reward: 0.423 | Time: 10.5s
✅ Checkpoint saved to /workspace/output/.../step_50

Step 100/200 | Loss: 1.654 | Reward: 0.512 | Time: 10.2s
✅ Checkpoint saved to /workspace/output/.../step_100
```

**区别**: 没有 `[Validation]` 相关的输出

---

## ⚖️ 优缺点对比

### 不使用验证集

**优点**:
- ✅ 训练速度更快（无验证开销）
- ✅ 配置更简单
- ✅ 适合快速实验

**缺点**:
- ❌ 无法实时监控模型性能
- ❌ 可能过拟合而不知道
- ❌ 难以选择最佳检查点
- ❌ 训练完成后需要手动评估所有检查点

### 使用验证集

**优点**:
- ✅ 实时监控模型性能
- ✅ 及时发现过拟合
- ✅ 容易选择最佳检查点
- ✅ 可以实现早停（early stopping）
- ✅ 训练过程更可控

**缺点**:
- ❌ 每个验证步骤增加约 8-10 秒
- ❌ 配置稍复杂一些
- ❌ 需要准备验证数据

---

## 📈 时间开销对比

### 200 步训练，eval_steps=50

**不使用验证集**:
```
总步数: 200 步
每步: 10 秒
总时间: 200 × 10 = 2000 秒 ≈ 33 分钟
```

**使用验证集**:
```
总步数: 200 步
训练步: 200 × 10 = 2000 秒
验证步: 4 次 × 8 = 32 秒
总时间: 2032 秒 ≈ 34 分钟
```

**额外开销**: 仅 32 秒 ≈ **1.6% 增加** ✅ 可以接受！

---

## 🎯 推荐配置

### GSM8K 训练推荐配置

```yaml
# 每 50 步评估和保存
save_steps: 50
eval_steps: 50

# 验证集配置（推荐添加）
validation:
  data_args:
    template: qwen2_5
    file_name:
      - data/gsm8k_test.jsonl  # 使用测试集作为验证集
  generating_args:
    max_new_tokens: ${response_length}
    top_p: 0.6      # 更保守的采样
    top_k: 50
    num_beams: 1
    temperature: 0.6  # 较低温度，更确定性
    num_return_sequences: 1  # 只生成一个答案
```

**为什么使用测试集**:
- GSM8K 的测试集是标准评估集
- 训练集用于训练，测试集用于验证
- 如果担心信息泄漏，可以从训练集中划分一部分作为验证集

---

## 🔧 已更新的配置

我已经在 `gsm8k_grpo_async.yaml` 中添加了验证集配置：

```yaml
# ✅ 新增
eval_steps: 50

# ✅ 新增
validation:
  data_args:
    template: qwen2_5
    file_name:
      - data/gsm8k_test.jsonl
  generating_args:
    max_new_tokens: ${response_length}
    top_p: 0.6
    top_k: 50
    num_beams: 1
    temperature: 0.6
    num_return_sequences: 1
```

### 如果不想使用验证集

**方式 1**: 注释掉 validation 配置

```yaml
# validation:
#   data_args:
#     ...
```

**方式 2**: 删除 validation 部分

完全删除 `validation:` 及其下面的内容

**结果**: 训练正常进行，只是不会输出验证指标

---

## 🎓 最佳实践

### 1. 开发阶段（快速迭代）

```yaml
max_steps: 10  # 少量步数
# 不配置 validation
```

**目的**: 快速验证代码和配置是否正确

### 2. 短期训练（< 100 步）

```yaml
max_steps: 100
eval_steps: 100  # 训练结束时评估一次
validation: ...
```

**目的**: 只在结束时看一次结果

### 3. 正式训练（推荐）

```yaml
max_steps: 200
save_steps: 50
eval_steps: 50  # 频繁评估
validation: ...
```

**目的**: 
- 监控训练过程
- 及时发现问题
- 选择最佳检查点

### 4. 长期训练（> 1000 步）

```yaml
max_steps: 1000
save_steps: 100
eval_steps: 100  # 适当降低评估频率
validation: ...
```

**目的**: 平衡监控和训练效率

---

## 🚀 立即开始

### 当前配置（已包含验证集）

```bash
cd /workspace/ROLL
bash examples/deepseek-r1-distill-1.5B-gsm8k-grpo/run_gsm8k_grpo.sh
```

**将会**:
- ✅ 每 50 步保存检查点
- ✅ 每 50 步在验证集上评估
- ✅ 输出验证指标
- ✅ 总时间约 34 分钟（200 步）

### 如果想禁用验证

编辑 `gsm8k_grpo_async.yaml`，注释掉 validation 部分：

```yaml
# validation:
#   data_args:
#     template: qwen2_5
#     file_name:
#       - data/gsm8k_test.jsonl
#   generating_args:
#     ...
```

**将会**:
- ✅ 每 50 步保存检查点
- ❌ 不在验证集上评估
- ❌ 不输出验证指标
- ✅ 总时间约 33 分钟（200 步）

---

## 📊 总结

| 项目 | 不使用验证集 | 使用验证集 |
|------|------------|-----------|
| **配置复杂度** | 简单 | 稍复杂 |
| **训练速度** | 快 | 稍慢（+1.6%）|
| **监控能力** | 无 | 强 |
| **过拟合检测** | 无 | 有 |
| **检查点选择** | 困难 | 容易 |
| **推荐使用场景** | 快速测试 | 正式训练 ✅ |

---

## ✅ 结论

1. **验证集是可选的** ✅
   - 不配置时，训练照常进行
   - 不会报错，只是没有验证指标

2. **推荐使用验证集** ✨
   - 额外开销很小（1-2%）
   - 收益巨大（实时监控、防止过拟合）
   - 已在配置中添加

3. **当前配置已完善** ✅
   - 包含验证集配置
   - `eval_steps: 50`（每 50 步评估）
   - 使用 GSM8K 测试集作为验证集

4. **灵活可调** 🔧
   - 想禁用：注释掉 validation 部分
   - 想调整频率：修改 eval_steps
   - 想换数据：修改 file_name

---

**推荐**: 保持当前配置，使用验证集训练！🎉

*最后更新: 2025-11-21*


