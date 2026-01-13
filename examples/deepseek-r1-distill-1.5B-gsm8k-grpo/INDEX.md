# 文档索引 📚

欢迎使用 DeepSeek-R1-Distill-Qwen-1.5B GSM8K GRPO 训练配置！

## 🎯 快速导航

### 我想快速开始训练 → 看这里！

1. **README_CN.md** (中文说明) - 5 分钟快速了解
2. **QUICKSTART.md** (快速开始) - 详细启动步骤
3. **CHECKLIST.md** (检查清单) - 启动前必查

### 我想了解配置细节 → 看这里！

1. **SUMMARY.md** (配置总结) - 核心参数一览
2. **README.md** (完整文档) - 详细技术文档
3. **MIGRATION_NOTES.md** (迁移说明) - AReaL vs ROLL 对比

## 📖 文档列表

### 1. README_CN.md ⭐⭐⭐ 必读
**中文快速上手指南**

- 📄 大小: 9.4 KB
- 📝 行数: 419 行
- 🎯 用途: 中文快速了解整个配置
- ⏱️ 阅读时间: 5-10 分钟

**包含内容**:
- 配置概述
- 快速启动 (三步)
- 核心参数说明
- 常见问题解答
- 性能优化建议
- 中文友好

**适合人群**: 所有用户，特别是中文用户

---

### 2. QUICKSTART.md ⭐⭐⭐ 必读
**详细的快速开始指南**

- 📄 大小: 6.5 KB
- 📝 行数: 301 行
- 🎯 用途: 逐步启动训练
- ⏱️ 阅读时间: 10-15 分钟

**包含内容**:
- 前置条件检查
- 模型下载步骤
- 数据准备方法
- 启动命令
- 监控方法
- 常见问题 Q&A
- 一键启动脚本

**适合人群**: 第一次使用的用户

---

### 3. CHECKLIST.md ⭐⭐ 推荐
**启动前完整检查清单**

- 📄 大小: 7.6 KB
- 📝 行数: 340 行
- 🎯 用途: 确保环境配置正确
- ⏱️ 执行时间: 5-10 分钟

**包含内容**:
- 环境检查脚本
- GPU 检查
- 模型检查
- 数据检查
- 依赖检查
- 完整性检查脚本
- 检查清单总结

**适合人群**: 启动前必做检查

---

### 4. SUMMARY.md ⭐⭐ 推荐
**配置总结和快速参考**

- 📄 大小: 6.6 KB
- 📝 行数: 262 行
- 🎯 用途: 快速查看核心配置
- ⏱️ 阅读时间: 3-5 分钟

**包含内容**:
- 实验信息总结
- 关键修改说明
- 配置对比表
- 核心参数列表
- 存储路径
- 预期性能
- 监控命令

**适合人群**: 需要快速查阅配置的用户

---

### 5. README.md ⭐ 参考
**完整的英文技术文档**

- 📄 大小: 8.9 KB
- 📝 行数: 346 行
- 🎯 用途: 详细技术说明
- ⏱️ 阅读时间: 20-30 分钟

**包含内容**:
- 完整配置说明
- GRPO 算法详解
- 设备映射详解
- 内存优化策略
- 性能调优建议
- 故障排查指南
- 与 AReaL 对比

**适合人群**: 需要深入了解技术细节的用户

---

### 6. MIGRATION_NOTES.md ⭐ 参考
**AReaL 到 ROLL 的迁移说明**

- 📄 大小: 11 KB
- 📝 行数: 485 行
- 🎯 用途: 理解配置转换过程
- ⏱️ 阅读时间: 30-40 分钟

**包含内容**:
- 配置映射关系
- AReaL vs ROLL 详细对比
- 算法差异说明
- 硬件扩展策略
- 训练框架对比
- 数据格式转换
- 迁移检查清单

**适合人群**: 熟悉 AReaL 的用户，想了解差异

---

## 🔧 配置文件

### gsm8k_grpo_async.yaml
**主配置文件**

- 📄 大小: 3.6 KB
- 📝 行数: 149 行
- 🎯 用途: 训练配置
- 格式: YAML

**核心配置**:
- 模型路径
- GPU 配置
- 批次大小
- GRPO 参数
- 训练参数
- 设备映射

---

## 🛠️ 工具脚本

### run_gsm8k_grpo.sh
**启动脚本**

- 📄 大小: 251 字节
- 📝 行数: 9 行
- 🎯 用途: 启动训练
- 权限: 可执行 (rwxr-xr-x)

**使用方法**:
```bash
bash examples/deepseek-r1-distill-1.5B-gsm8k-grpo/run_gsm8k_grpo.sh
```

---

### prepare_gsm8k_data.py
**数据准备脚本**

- 📄 大小: 4.1 KB
- 📝 行数: 148 行
- 🎯 用途: 转换 GSM8K 数据格式
- 权限: 可执行 (rwxr-xr-x)

**使用方法**:
```bash
python examples/deepseek-r1-distill-1.5B-gsm8k-grpo/prepare_gsm8k_data.py
```

---

## 📊 统计信息

- **总文件数**: 9 个
- **总行数**: 2,459 行
- **总大小**: 80 KB
- **文档文件**: 6 个
- **配置文件**: 1 个
- **脚本文件**: 2 个

---

## 🎯 使用场景

### 场景 1: 第一次使用
```
1. README_CN.md (了解概况)
2. QUICKSTART.md (详细步骤)
3. CHECKLIST.md (检查环境)
4. 启动训练
```

### 场景 2: 快速启动
```
1. SUMMARY.md (快速回顾)
2. CHECKLIST.md (检查环境)
3. 启动训练
```

### 场景 3: 遇到问题
```
1. QUICKSTART.md (查看常见问题)
2. README.md (查看故障排查)
3. 检查日志
```

### 场景 4: 优化配置
```
1. SUMMARY.md (查看当前配置)
2. README.md (查看优化建议)
3. MIGRATION_NOTES.md (了解配置选项)
4. 修改配置文件
```

---

## 🔍 快速查找

### 我想知道...

| 问题 | 查看文档 | 章节 |
|------|---------|------|
| 如何启动训练？ | QUICKSTART.md | 步骤 3 |
| 如何准备数据？ | QUICKSTART.md | 步骤 2 |
| 配置参数含义？ | SUMMARY.md | 核心配置参数 |
| 内存不足怎么办？ | README_CN.md | 常见问题 #1 |
| 如何监控训练？ | README_CN.md | 监控命令 |
| AReaL 和 ROLL 区别？ | MIGRATION_NOTES.md | 配置映射 |
| GRPO 算法原理？ | README_CN.md | GRPO 算法说明 |
| 性能优化建议？ | README_CN.md | 性能优化建议 |

---

## 📱 快速命令参考

### 启动训练
```bash
cd /workspace/ROLL
bash examples/deepseek-r1-distill-1.5B-gsm8k-grpo/run_gsm8k_grpo.sh
```

### 准备数据
```bash
python examples/deepseek-r1-distill-1.5B-gsm8k-grpo/prepare_gsm8k_data.py
```

### 检查环境
```bash
# 运行 CHECKLIST.md 中的完整性检查脚本
```

### 监控训练
```bash
tail -f output/logs/deepseek-r1-distill-1.5B-gsm8k-grpo/log_rank_*.log
```

### 监控 GPU
```bash
watch -n 1 nvidia-smi
```

---

## 🎓 学习路径

### 初学者路径
```
Day 1: README_CN.md → 了解概况
Day 2: QUICKSTART.md → 准备环境
Day 3: CHECKLIST.md → 检查配置
Day 4: 启动训练 → 监控结果
Day 5: README.md → 深入学习
```

### 进阶路径
```
Week 1: 基础训练 (默认配置)
Week 2: 参数调优 (SUMMARY.md)
Week 3: 深入理解 (README.md)
Week 4: 高级配置 (MIGRATION_NOTES.md)
```

---

## 💡 推荐阅读顺序

### 快速启动 (30 分钟)
1. README_CN.md (5 分钟)
2. QUICKSTART.md (15 分钟)
3. CHECKLIST.md (10 分钟)
4. 启动训练

### 完整学习 (2 小时)
1. README_CN.md (10 分钟)
2. QUICKSTART.md (20 分钟)
3. SUMMARY.md (10 分钟)
4. README.md (40 分钟)
5. MIGRATION_NOTES.md (40 分钟)

### 问题排查 (按需)
1. 查看对应文档的"常见问题"章节
2. 检查日志文件
3. 参考 CHECKLIST.md

---

## 🆘 获取帮助

### 问题排查顺序
1. **README_CN.md** → 常见问题
2. **QUICKSTART.md** → Q&A
3. **CHECKLIST.md** → 环境检查
4. **日志文件** → 错误信息
5. **MIGRATION_NOTES.md** → 配置细节

---

## ✅ 文档完整性

所有文档已创建并验证:

- ✅ README_CN.md (中文说明)
- ✅ QUICKSTART.md (快速开始)
- ✅ CHECKLIST.md (检查清单)
- ✅ SUMMARY.md (配置总结)
- ✅ README.md (完整文档)
- ✅ MIGRATION_NOTES.md (迁移说明)
- ✅ INDEX.md (本文件)
- ✅ gsm8k_grpo_async.yaml (配置文件)
- ✅ run_gsm8k_grpo.sh (启动脚本)
- ✅ prepare_gsm8k_data.py (数据脚本)

---

## 🎉 开始使用

**推荐从这里开始**: 

👉 **README_CN.md** - 5 分钟快速了解

然后:

👉 **QUICKSTART.md** - 详细启动步骤

最后:

👉 **CHECKLIST.md** - 启动前检查

**祝你训练顺利！** 🚀

---

*最后更新: 2025-11-21*
*文档版本: 1.0*

