# Tau2 训练完整指南

## 一、环境准备

### 1.1 硬件要求
- 8x RTX 4090 (24GB显存)
- 网络连接（用于加载模型）

### 1.2 软件依赖
```bash
# ROLL基础环境
cd /workspace/ROLL
pip install -e .

# Tau2额外依赖
pip install openai addict deepdiff docstring_parser loguru
```

### 1.3 模型准备
确认模型路径：
- DeepSeek-R1: `/workspace/models/DeepSeek-R1-Distill-Qwen-1.5B`
- Qwen2.5-14B: `Qwen/Qwen2.5-14B-Instruct` (首次运行会自动下载)

## 二、启动流程

### 2.1 启动User Simulator（Terminal 1）
```bash
cd /workspace/ROLL
bash examples/tau2-agentic/start_user_sim.sh
```

**等待信号：**
- 看到 "Avg prompt throughput" - 表示启动成功
- 约需等待60-90秒

**验证：**
```bash
curl http://localhost:8000/health
```
应返回 `{"status":"ok"}`

### 2.2 启动训练（Terminal 2）
```bash
cd /workspace/ROLL
bash examples/tau2-agentic/run_tau2_train.sh
```

**观察输出：**
- Step 0: 初始化
- Step 1+: 开始训练
- 每10步保存checkpoint

## 三、配置说明

### 3.1 修改GPU分配
编辑 `tau2_config.yaml`:
```yaml
# 训练GPU
device_mapping: "list(range(2,4))"  # 改为其他GPU

# Rollout GPU  
device_mapping: "list(range(4,8))"  # 改为其他GPU
```

### 3.2 修改训练参数
```yaml
# Batch和轨迹
rollout_batch_size: 64    # 减小可降低显存
tau2.n_trajs: 8           # 每task生成轨迹数

# 学习率
learning_rate: 1.0e-5     # 调整学习率

# 温度
temperature: 0.6          # 生成多样性
```

### 3.3 修改奖励类型
```yaml
tau2:
  reward_type: "all"      # all/db/action/nl_assertion
  dynamic_filtering: true  # 是否过滤
```

## 四、监控和调试

### 4.1 查看日志
```bash
# 训练日志
tail -f output/logs/*.log

# Tensorboard（如果启用）
tensorboard --logdir output/logs
```

### 4.2 检查GPU使用
```bash
watch -n 1 nvidia-smi
```

**预期显存：**
- GPU 0-1: ~15GB (User Sim)
- GPU 2-3: ~8GB (训练)
- GPU 4-7: ~4GB (Rollout)

### 4.3 测试单个episode
```bash
python examples/tau2-agentic/test_single_episode.py
```

## 五、常见问题

### Q1: User Sim启动失败
```bash
# 检查端口占用
lsof -i :8000

# 杀死占用进程
kill -9 <PID>

# 重新启动
bash examples/tau2-agentic/start_user_sim.sh
```

### Q2: 训练OOM
修改配置降低显存：
```yaml
rollout_batch_size: 32  # 从64降到32
per_device_train_batch_size: 4  # 从8降到4
```

### Q3: User Sim响应慢
可能原因：
- 14B模型推理慢（正常）
- 可以改用7B量化模型

### Q4: 修改数据集
```yaml
train_dataset:
  path: roll/pipeline/agentic/env/tau2/your_data.jsonl
```
数据格式参考 `airline_repeat.jsonl`

## 六、训练流程图

```
start_user_sim.sh
       ↓
   [GPU 0-1]
   User Sim 启动
       ↓
   等待就绪 (~60s)
       ↓
run_tau2_train.sh
       ↓
   [GPU 2-7]
   加载模型和配置
       ↓
   Rollout循环:
     1. Agent生成 (GPU 4-7)
     2. User Sim响应 (GPU 0-1)
     3. 收集轨迹
     4. 计算奖励
       ↓
   训练更新 (GPU 2-3)
       ↓
   保存checkpoint
```

## 七、输出文件

```
output/
├── logs/                    # 训练日志
├── tau2_models/            # 模型checkpoint
│   └── tau2-deepseek-r1-1.5b/
└── tau2_trajectories/      # 轨迹记录
    └── version_X/
        └── task_xxx.jsonl
```

## 八、下一步

### 训练完成后
1. 评估模型：修改 `eval_steps` 配置
2. 导出模型：checkpoint在 `output/tau2_models/`
3. 分析轨迹：查看 `output/tau2_trajectories/`

### 扩展训练
- 添加其他domain（retail, telecom等）
- 修改 `tau2_config.yaml` 中的 `train_dataset.path`


