# AReaL-boba 数据集转换说明

## 数据集简介

**AReaL-boba** 是一个高质量的数学推理数据集，包含详细的思考过程（Chain-of-Thought）和最终答案。数据集特点：

- 📊 **规模**: 106k+ 训练样本 + 200 SFT样本
- 🧮 **内容**: 几何、代数、概率等高级数学问题
- 🤔 **格式**: 包含 `<think>` 标签的详细推理过程
- 📝 **答案**: 使用 LaTeX 格式，最终答案在 `\boxed{}` 中

## 数据格式

### 原始格式 (AReaL-boba)
```json
{
  "prompt": "<｜User｜>问题描述...",
  "answer": "<think>详细推理过程...</think>最终答案 \\boxed{答案}",
  "id": "唯一标识符"
}
```

### 转换后格式 (ROLL)
```json
{
  "id": "唯一标识符",
  "source": "areal-boba",
  "difficulty": "",
  "prompt": "问题描述",
  "messages": [{"role": "user", "content": "问题描述"}],
  "ground_truth": "提取的最终答案",
  "full_answer": "完整答案（包含思考过程）",
  "case_type": "math_reasoning",
  "test_case_function": "",
  "test_cases": "",
  "tag": "boba"
}
```

## 使用方法

### 1. 转换 SFT-200 数据集（用于测试）

```bash
cd /workspace/ROLL/examples/deepseek-r1-distill-1.5B-gsm8k-grpo

# 使用默认参数
python3 prepare_boba_data.py

# 或指定参数
python3 prepare_boba_data.py \
    --input /workspace/datasets/AReaL-boba-Data/AReaL-boba-SFT-200.jsonl \
    --output /workspace/ROLL/data/boba_sft_200.jsonl \
    --tag boba-sft
```

**输出**: `/workspace/ROLL/data/boba_sft_200.jsonl` (~4 MB, 200 samples)

### 2. 转换完整 106k 数据集

```bash
python3 prepare_boba_data.py \
    --input /workspace/datasets/AReaL-boba-Data/AReaL-boba-106k.jsonl \
    --output /workspace/ROLL/data/boba_106k.jsonl \
    --tag boba
```

**输出**: `/workspace/ROLL/data/boba_106k.jsonl` (~2.1 GB, 106k samples)

### 3. 在配置文件中使用

修改训练配置文件（如 `gsm8k_grpo_async_8gpu.yaml`）：

```yaml
data_args:
  file_name:
    # 使用 SFT-200 数据集
    - /workspace/ROLL/data/boba_sft_200.jsonl
    # 或使用完整 106k 数据集
    # - /workspace/ROLL/data/boba_106k.jsonl
  template: qwen2_5
```

## 命令行参数

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--input` | 输入的 AReaL-boba JSONL 文件路径 | `AReaL-boba-SFT-200.jsonl` |
| `--output` | 输出的 ROLL JSONL 文件路径 | `/workspace/ROLL/data/boba_sft_200.jsonl` |
| `--tag` | 为每个样本添加的标签 | `boba` |

## 数据统计

| 数据集 | 样本数 | 文件大小 | 平均长度 |
|--------|--------|----------|----------|
| AReaL-boba-SFT-200 | 200 | ~4 MB | ~20KB/样本 |
| AReaL-boba-106k | 106,109 | ~2.1 GB | ~20KB/样本 |

## 示例数据

### 输入 (AReaL-boba)
```
问题: Given a regular 2017-sided polygon inscribed in a unit circle, 
      find the probability that dot product > 1/2...

答案: <think>
      详细的推理过程...
      </think>
      
      最终答案: \boxed{\dfrac{1}{3}}
```

### 输出 (ROLL)
```json
{
  "id": "5b0daf28-...",
  "source": "areal-boba",
  "prompt": "Given a regular 2017-sided polygon...",
  "messages": [{"role": "user", "content": "..."}],
  "ground_truth": "\\dfrac{1}{3}",
  "full_answer": "<think>详细推理...</think>最终答案...",
  "case_type": "math_reasoning",
  "tag": "boba"
}
```

## 注意事项

1. **答案提取**: 脚本会自动从 `\boxed{}` 中提取最终答案作为 `ground_truth`
2. **完整答案**: `full_answer` 字段保留了完整的思考过程，可用于训练推理能力
3. **数据清洗**: 脚本会自动移除特殊标记（如 `<｜User｜>`）
4. **内存使用**: 转换 106k 数据集需要约 4-6 GB 内存
5. **处理时间**: 106k 数据集转换约需 1-2 分钟

## 与 GSM8K 的区别

| 特性 | GSM8K | AReaL-boba |
|------|-------|------------|
| 问题类型 | 小学数学应用题 | 高级数学（几何、代数、概率等） |
| 答案格式 | 简单数值 | LaTeX 格式，包含推理过程 |
| 思考过程 | 无 | 详细的 `<think>` 标签 |
| 难度 | 较低 | 较高 |
| 样本数 | ~7.5k (train) | ~106k |

## 训练建议

1. **初始测试**: 先使用 SFT-200 数据集测试流程
2. **完整训练**: 确认无误后使用 106k 数据集
3. **混合训练**: 可以与 GSM8K 混合使用，提升模型的数学推理能力
4. **评估指标**: 使用 `ground_truth` 字段进行答案匹配评估

## 相关文件

- `prepare_boba_data.py` - 数据转换脚本
- `prepare_gsm8k_data.py` - GSM8K 转换脚本（参考）
- `gsm8k_grpo_async_8gpu.yaml` - 训练配置示例

## 问题反馈

如果在转换过程中遇到问题，请检查：
1. 输入文件路径是否正确
2. 是否有足够的磁盘空间（106k 数据集需要 ~2.5 GB）
3. Python 版本是否 >= 3.6
4. JSON 格式是否正确





