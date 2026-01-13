# ✅ 数据准备完成！

## 📊 GSM8K 数据集已成功转换

### 数据统计

| 数据集 | 样本数 | 文件大小 | 路径 |
|--------|--------|----------|------|
| **训练集** | 7,473 | 6.90 MB | `/workspace/ROLL/data/gsm8k_train.jsonl` |
| **测试集** | 1,319 | 1.24 MB | `/workspace/ROLL/data/gsm8k_test.jsonl` |
| **总计** | 8,792 | 8.14 MB | - |

### 数据来源

- **原始数据**: `/workspace/datasets/gsm8k/main/` (Parquet 格式)
- **转换工具**: `prepare_gsm8k_data.py` ✅ 已支持 Parquet 格式

### 数据格式示例（完整字段）

```json
{
  "id": 1,
  "source": "gsm8k",
  "difficulty": "",
  "prompt": "Natalia sold clips to 48 of her friends in April...",
  "messages": [
    {
      "role": "user",
      "content": "Natalia sold clips to 48 of her friends in April..."
    }
  ],
  "ground_truth": "Natalia sold 48/2 = <<48/2=24>>24 clips in May...",
  "case_type": "",
  "test_case_function": "",
  "test_cases": "",
  "tag": "gsm8k"
}
```

**字段说明**:
- `id`: 样本编号 (1-7473)
- `source`: 数据来源 (gsm8k)
- `difficulty`: 难度标签 (GSM8K 无难度标签，为空)
- `prompt`: 原始问题文本
- `messages`: 聊天格式的消息列表（用于训练）
- `ground_truth`: 标准答案（用于奖励计算）
- `case_type`, `test_case_function`, `test_cases`: 测试用例相关（GSM8K 不适用，为空）
- `tag`: 数据集标签（用于奖励函数路由）

✅ **完全对齐 ROLL 标准格式！**

## 🚀 现在可以直接启动训练了！

### 方式 1: 一键启动（推荐）

```bash
cd /workspace/ROLL
bash examples/deepseek-r1-distill-1.5B-gsm8k-grpo/run_gsm8k_grpo.sh
```

### 方式 2: 检查后启动

```bash
# 1. 运行启动前检查
cd /workspace/ROLL
python << 'EOF'
import os

print("=" * 60)
print("启动前检查")
print("=" * 60)

checks = [
    ("训练数据", "/workspace/ROLL/data/gsm8k_train.jsonl"),
    ("测试数据", "/workspace/ROLL/data/gsm8k_test.jsonl"),
    ("配置文件", "examples/deepseek-r1-distill-1.5B-gsm8k-grpo/gsm8k_grpo_async.yaml"),
    ("启动脚本", "examples/deepseek-r1-distill-1.5B-gsm8k-grpo/run_gsm8k_grpo.sh"),
]

all_ok = True
for name, path in checks:
    exists = os.path.exists(path)
    icon = "✅" if exists else "❌"
    print(f"{icon} {name:10s} : {path}")
    if not exists:
        all_ok = False

print("=" * 60)
if all_ok:
    print("✅ 所有检查通过！可以启动训练！")
else:
    print("❌ 有文件缺失，请检查")
print("=" * 60)
EOF

# 2. 如果检查通过，启动训练
bash examples/deepseek-r1-distill-1.5B-gsm8k-grpo/run_gsm8k_grpo.sh
```

## 📝 配置说明

配置文件已经正确设置了数据路径：

```yaml
# 在 gsm8k_grpo_async.yaml 中
actor_train:
  data_args:
    file_name:
      - data/gsm8k_train.jsonl  # ✅ 已准备好
    template: qwen2_5
```

## 🔍 监控训练

启动后使用以下命令监控：

```bash
# 查看日志
tail -f output/logs/deepseek-r1-distill-1.5B-gsm8k-grpo/log_rank_*.log

# 监控 GPU
watch -n 1 nvidia-smi

# 检查检查点
ls -lh /workspace/output/rl_models/deepseek-r1-distill-1.5B-gsm8k-grpo/
```

## 📈 预期结果

### 训练进度
- **总步数**: 200 步
- **保存间隔**: 每 50 步
- **预计耗时**: 20-40 分钟

### 预期输出
```
Step 1/200 | Loss: 2.345 | Reward: 0.123 | Time: 12.3s
Step 2/200 | Loss: 2.234 | Reward: 0.156 | Time: 11.8s
...
Step 50/200 | Checkpoint saved ✅
...
Step 200/200 | Training complete! 🎉
```

## 🎯 数据准备命令备忘

如果需要重新准备数据：

```bash
# 训练集
python examples/deepseek-r1-distill-1.5B-gsm8k-grpo/prepare_gsm8k_data.py

# 测试集
python examples/deepseek-r1-distill-1.5B-gsm8k-grpo/prepare_gsm8k_data.py \
    --input /workspace/datasets/gsm8k/main/test-00000-of-00001.parquet \
    --output /workspace/ROLL/data/gsm8k_test.jsonl

# Socratic 版本（如果需要）
python examples/deepseek-r1-distill-1.5B-gsm8k-grpo/prepare_gsm8k_data.py \
    --input /workspace/datasets/gsm8k/socratic/train-00000-of-00001.parquet \
    --output /workspace/ROLL/data/gsm8k_socratic_train.jsonl
```

## ✅ 完成清单

- [x] GSM8K 数据集已下载 (Parquet 格式)
- [x] 训练集已转换 (7,473 样本)
- [x] 测试集已转换 (1,319 样本)
- [x] `prepare_gsm8k_data.py` 已更新支持 Parquet
- [x] 数据格式验证通过
- [x] 配置文件路径正确
- [ ] **下一步**: 启动训练 🚀

## 🎉 准备完成！

所有数据已经准备就绪，现在可以直接启动训练了！

```bash
cd /workspace/ROLL
bash examples/deepseek-r1-distill-1.5B-gsm8k-grpo/run_gsm8k_grpo.sh
```

**祝训练顺利！** 🎊

