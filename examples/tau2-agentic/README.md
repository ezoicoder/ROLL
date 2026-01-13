# Tau2 Agentic Training for ROLL

基于DeepSeek-R1-Distill-Qwen-1.5B的Tau2客服对话训练。

## GPU配置 (8x RTX 4090)

- **GPU 0-1**: User Simulator (Qwen2.5-14B, TP=2)
- **GPU 2-3**: 训练 (DeepSeek-R1-1.5B, TP=2)
- **GPU 4-7**: Rollout (4个独立实例)

## 快速开始

### 1. 启动User Simulator
```bash
bash examples/tau2-agentic/start_user_sim.sh
```
等待约1分钟直到服务就绪。

### 2. 启动训练
```bash
bash examples/tau2-agentic/run_tau2_train.sh
```

### 3. 测试（可选）
```bash
python examples/tau2-agentic/test_single_episode.py
```

## 文件说明

- `start_user_sim.sh` - User Simulator启动脚本
- `run_tau2_train.sh` - 训练启动脚本
- `train_tau2.py` - Python训练入口
- `tau2_config.yaml` - 训练配置
- `test_single_episode.py` - 单episode测试

## 配置要点

- 模型：DeepSeek-R1-Distill-Qwen-1.5B
- 数据：airline场景（`airline_repeat.jsonl`）
- 算法：GRPO
- Batch size：64
- 轨迹数：8条/task

详细指南见 [GUIDE.md](GUIDE.md)


