# 启动前检查清单 ✅

在启动训练之前，请按照此清单逐项检查。

## 🔧 环境检查

### 1. GPU 检查
```bash
nvidia-smi
```

**预期结果**:
- ✅ 显示 2 个 GPU
- ✅ 每个 GPU 有足够的显存 (建议 ≥ 20GB)
- ✅ GPU 驱动正常

**当前配置**:
```
你已确认: 2 GPU (nvidia-smi)
```

### 2. ROLL 安装检查
```bash
cd /workspace/ROLL
python -c "import roll; print('ROLL version:', roll.__version__)"
```

**预期结果**:
- ✅ 能够成功导入 roll
- ✅ 显示版本号

### 3. Python 环境检查
```bash
python --version
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA:', torch.cuda.is_available())"
```

**预期结果**:
- ✅ Python 3.8+
- ✅ PyTorch 已安装
- ✅ CUDA 可用

## 📦 模型检查

### 4. 模型文件检查
```bash
ls -lh /workspace/models/DeepSeek-R1-Distill-Qwen-1.5B
```

**预期结果**:
- ✅ 目录存在
- ✅ 包含模型文件 (config.json, pytorch_model.bin 等)

**如果不存在**:
```bash
cd /workspace/models
python download_modelscope.py --model deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B
```

### 5. 模型大小检查
```bash
du -sh /workspace/models/DeepSeek-R1-Distill-Qwen-1.5B
```

**预期结果**:
- ✅ 约 3-4 GB (1.5B 模型的正常大小)

## 📊 数据检查

### 6. 数据文件检查 (二选一)

**选项 A: 使用 GSM8K 数据 (推荐)**
```bash
ls -lh /workspace/ROLL/data/gsm8k_train.jsonl
```

如果不存在:
```bash
# 1. 下载 GSM8K
cd /workspace/models
python download_gsm8k.py --source modelscope

# 2. 转换格式
cd /workspace/ROLL
python examples/deepseek-r1-distill-1.5B-gsm8k-grpo/prepare_gsm8k_data.py
```

**选项 B: 使用现有数学数据 (快速测试)**
```bash
ls -lh /workspace/ROLL/data/math_deepmath_deal.jsonl
```

如果使用选项 B，需要修改配置:
```bash
# 编辑 gsm8k_grpo_async.yaml 第 84 行
# 将 data/gsm8k_train.jsonl 改为 data/math_deepmath_deal.jsonl
```

### 7. 数据格式检查
```bash
head -1 /workspace/ROLL/data/gsm8k_train.jsonl | python -m json.tool
```

**预期结果**:
- ✅ 有效的 JSON 格式
- ✅ 包含 "messages" 字段
- ✅ 包含 "answer" 字段
- ✅ 包含 "tag" 字段

## 📁 目录检查

### 8. 输出目录检查
```bash
mkdir -p /workspace/output/rl_models
mkdir -p /workspace/ROLL/output/logs
ls -ld /workspace/output/rl_models
ls -ld /workspace/ROLL/output/logs
```

**预期结果**:
- ✅ 目录存在且可写

### 9. 磁盘空间检查
```bash
df -h /workspace
```

**预期结果**:
- ✅ 至少有 50GB 可用空间 (用于检查点和日志)

## ⚙️ 配置文件检查

### 10. 配置文件存在性检查
```bash
ls -lh /workspace/ROLL/examples/deepseek-r1-distill-1.5B-gsm8k-grpo/gsm8k_grpo_async.yaml
```

**预期结果**:
- ✅ 文件存在
- ✅ 大小约 3-4 KB

### 11. 配置文件语法检查
```bash
cd /workspace/ROLL
python -c "
import yaml
with open('examples/deepseek-r1-distill-1.5B-gsm8k-grpo/gsm8k_grpo_async.yaml') as f:
    config = yaml.safe_load(f)
    print('✅ 配置文件语法正确')
    print(f'实验名称: {config[\"exp_name\"]}')
    print(f'GPU 数量: {config[\"num_gpus_per_node\"]}')
    print(f'批次大小: {config[\"rollout_batch_size\"]}')
    print(f'模型路径: {config[\"pretrain\"]}')
"
```

**预期结果**:
- ✅ 配置文件语法正确
- ✅ 显示关键配置参数

### 12. 启动脚本检查
```bash
ls -lh /workspace/ROLL/examples/deepseek-r1-distill-1.5B-gsm8k-grpo/run_gsm8k_grpo.sh
cat /workspace/ROLL/examples/deepseek-r1-distill-1.5B-gsm8k-grpo/run_gsm8k_grpo.sh
```

**预期结果**:
- ✅ 文件存在且可执行 (rwxr-xr-x)
- ✅ 内容正确

## 🔍 依赖检查

### 13. 关键依赖检查
```bash
python -c "
import sys
packages = [
    'torch',
    'transformers',
    'datasets',
    'yaml',
    'numpy',
    'roll'
]
for pkg in packages:
    try:
        __import__(pkg)
        print(f'✅ {pkg}')
    except ImportError:
        print(f'❌ {pkg} - 未安装')
        sys.exit(1)
print('\n所有依赖已安装')
"
```

**预期结果**:
- ✅ 所有包都已安装

## 🚀 最终检查

### 14. 完整性检查脚本
```bash
cd /workspace/ROLL
python << 'EOF'
import os
import yaml

print("=" * 60)
print("启动前完整性检查")
print("=" * 60)

checks = []

# 1. GPU 检查
import subprocess
try:
    result = subprocess.run(['nvidia-smi', '--list-gpus'], capture_output=True, text=True)
    gpu_count = len(result.stdout.strip().split('\n'))
    checks.append(('GPU 数量', gpu_count == 2, f'{gpu_count} 个 GPU'))
except:
    checks.append(('GPU 检查', False, '无法运行 nvidia-smi'))

# 2. 模型检查
model_path = '/workspace/models/DeepSeek-R1-Distill-Qwen-1.5B'
model_exists = os.path.exists(model_path)
checks.append(('模型文件', model_exists, model_path))

# 3. 数据检查 (任一即可)
data_gsm8k = os.path.exists('/workspace/ROLL/data/gsm8k_train.jsonl')
data_math = os.path.exists('/workspace/ROLL/data/math_deepmath_deal.jsonl')
data_ok = data_gsm8k or data_math
data_info = 'GSM8K' if data_gsm8k else ('Math' if data_math else '未找到')
checks.append(('数据文件', data_ok, data_info))

# 4. 配置文件检查
config_path = 'examples/deepseek-r1-distill-1.5B-gsm8k-grpo/gsm8k_grpo_async.yaml'
config_exists = os.path.exists(config_path)
checks.append(('配置文件', config_exists, config_path))

# 5. 输出目录检查
output_dir = '/workspace/output/rl_models'
output_ok = os.path.exists(output_dir) and os.access(output_dir, os.W_OK)
checks.append(('输出目录', output_ok, output_dir))

# 6. ROLL 导入检查
try:
    import roll
    checks.append(('ROLL 安装', True, 'OK'))
except:
    checks.append(('ROLL 安装', False, '未安装'))

# 打印结果
print("\n检查结果:")
print("-" * 60)
all_ok = True
for name, status, info in checks:
    icon = '✅' if status else '❌'
    print(f"{icon} {name:15s} : {info}")
    if not status:
        all_ok = False

print("-" * 60)
if all_ok:
    print("\n🎉 所有检查通过！可以启动训练了！")
    print("\n启动命令:")
    print("cd /workspace/ROLL")
    print("bash examples/deepseek-r1-distill-1.5B-gsm8k-grpo/run_gsm8k_grpo.sh")
else:
    print("\n⚠️  有检查项未通过，请先解决上述问题")
    
print("=" * 60)
EOF
```

**预期结果**:
- ✅ 所有检查项都通过

## ✅ 检查清单总结

在启动训练前，确保以下所有项目都已完成:

- [ ] GPU 可用 (2 个)
- [ ] ROLL 已安装
- [ ] PyTorch + CUDA 可用
- [ ] 模型已下载 (DeepSeek-R1-Distill-Qwen-1.5B)
- [ ] 数据已准备 (GSM8K 或现有数学数据)
- [ ] 输出目录可写
- [ ] 磁盘空间充足 (≥ 50GB)
- [ ] 配置文件正确
- [ ] 启动脚本可执行
- [ ] 所有依赖已安装

## 🚀 启动命令

如果所有检查都通过:

```bash
cd /workspace/ROLL
bash examples/deepseek-r1-distill-1.5B-gsm8k-grpo/run_gsm8k_grpo.sh
```

## 📊 启动后监控

训练启动后，使用以下命令监控:

```bash
# 终端 1: 查看日志
tail -f output/logs/deepseek-r1-distill-1.5B-gsm8k-grpo/log_rank_*.log

# 终端 2: 监控 GPU
watch -n 1 nvidia-smi

# 终端 3: 检查检查点
watch -n 10 "ls -lh /workspace/output/rl_models/deepseek-r1-distill-1.5B-gsm8k-grpo/"
```

## 🆘 遇到问题？

1. **查看文档**: `README.md`, `QUICKSTART.md`
2. **检查日志**: `output/logs/` 目录
3. **参考成功案例**: `examples/qwen2.5-0.5B-rlvr_megatron/`
4. **调整配置**: 如果 OOM，减小批次大小

## 📝 记录

记录你的检查结果:

```
检查时间: _______________
GPU 型号: _______________
显存大小: _______________
数据选择: [ ] GSM8K  [ ] Math
所有检查: [ ] 通过  [ ] 有问题
启动时间: _______________
```

---

**准备好了吗？开始训练吧！** 🚀

