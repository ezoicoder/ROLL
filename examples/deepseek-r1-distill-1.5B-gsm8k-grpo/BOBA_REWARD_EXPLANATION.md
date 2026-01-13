# AReaL-boba Reward 计算机制详解

## 📋 概述

AReaL-boba 数据集使用**稀疏序列级奖励（Sparse Sequence-level Reward）**机制，通过验证模型输出的 `\boxed{}` 答案来计算奖励。

## 🎯 Reward 计算流程

### 1. 答案提取（Extract Answer）

模型被要求将最终答案放在 `\boxed{}` 中。系统会从模型输出中提取这个答案。

**提取逻辑**（参考 `areal/reward/math_parser.py:extract_answer()`）：

```python
def extract_answer(pred_str, data_name, use_last_number=True):
    # 优先级1: 查找 \boxed{...}
    if "boxed" in pred_str:
        ans = pred_str.split("boxed")[-1]
        if ans[0] == "{":
            # 使用栈匹配括号，提取 {...} 中的内容
            stack = 1
            a = ""
            for c in ans[1:]:
                if c == "{":
                    stack += 1
                    a += c
                elif c == "}":
                    stack -= 1
                    if stack == 0:
                        break
                    a += c
                else:
                    a += c
            pred = a
    
    # 优先级2: 查找 "the answer is" 或 "final answer is"
    elif "he answer is" in pred_str:
        pred = pred_str.split("he answer is")[-1].strip()
    
    # 优先级3: 使用最后一个数字
    else:
        pattern = r"-?\d*\.?\d+"
        pred = re.findall(pattern, pred_str.replace(",", ""))
        if len(pred) >= 1:
            pred = pred[-1]
    
    return pred
```

**示例**：
```
输入: "... Therefore, the answer is \boxed{\dfrac{1}{3}}."
提取: "\dfrac{1}{3}"
```

### 2. 答案验证（Verify Answer）

提取的答案会与 ground truth 进行数学等价性验证。

**验证逻辑**（参考 `areal/reward/math_parser.py:math_equal()`）：

```python
def math_equal(prediction, reference, include_percentage=True, is_close=True):
    """
    数学等价性判断，支持：
    1. 数值相等（numerical equal）
    2. 符号相等（symbolic equal）
    """
    
    # 1. 字符串完全匹配
    if str(prediction.strip().lower()) == str(reference.strip().lower()):
        return True
    
    # 2. 数值相等（支持百分比转换）
    if is_digit(prediction) and is_digit(reference):
        prediction = parse_digits(prediction)
        reference = parse_digits(reference)
        if include_percentage:
            gt_result = [reference / 100, reference, reference * 100]
        else:
            gt_result = [reference]
        for item in gt_result:
            if numeric_equal(prediction, item):  # 使用 isclose，rel_tol=1e-4
                return True
    
    # 3. 符号相等（使用 sympy）
    if symbolic_equal(prediction, reference):
        return True
    
    return False
```

**验证示例**：
```python
# 数值相等
math_equal("1/3", "0.333333")  # True (rel_tol=1e-4)
math_equal("0.5", "1/2")       # True

# 符号相等
math_equal("\\frac{1}{3}", "\\dfrac{1}{3}")  # True
math_equal("2x + 3", "3 + 2x")               # True

# LaTeX 格式
math_equal("\\dfrac{1}{3}", "0.333333")      # True
```

### 3. 奖励分配（Reward Assignment）

**基础奖励**（参考 `examples/math/boba_grpo.py:boba_reward_fn()`）：

```python
def boba_reward_fn(prompts, completions, prompt_ids, completion_ids, solutions, **kwargs):
    from areal.reward.math_parser import process_results
    
    label = 0
    for sol in solutions:  # 可能有多个正确答案
        x = process_results(completions, sol)
        label = label or x[0]  # 只要匹配任一正确答案即可
    return label  # 返回 0 或 1
```

**原始奖励值**：
- ✅ **正确**: `+1`
- ❌ **错误**: `0`

但根据论文描述，实际使用的是：
- ✅ **正确**: `+5`
- ❌ **错误**: `-5`

这个差异通过 **reward_scaling** 和 **reward_bias** 来实现。

### 4. Reward 缩放与偏移（Scaling & Bias）

在配置文件 `boba_grpo.yaml` 中：

```yaml
actor:
  reward_scaling: 10.0    # 缩放因子
  reward_bias: -0.5       # 偏移量
  kl_ctl: 0.0             # KL 惩罚系数（设为0）
```

**实际计算**（参考 `areal/engine/ppo/actor.py:compute_advantages()`）：

```python
# 第111-118行
reward_score = data["rewards"]  # 原始 reward: 0 或 1
reward_score = (reward_score + self.reward_bias) * self.reward_scaling
reward_score = torch.clip(reward_score, max=self.reward_clip, min=-self.reward_clip)
if self.reward_norm:
    reward_score = self.reward_norm(reward_score)
```

**转换过程**：

| 原始 Reward | + bias | × scaling | 最终 Reward |
|-------------|--------|-----------|-------------|
| 1 (正确)    | 1 + (-0.5) = 0.5 | 0.5 × 10 = **+5** | **+5** |
| 0 (错误)    | 0 + (-0.5) = -0.5 | -0.5 × 10 = **-5** | **-5** |

这样就实现了论文中描述的 **+5/-5** 奖励机制！

### 5. KL 惩罚（KL Penalty）

**配置**：
```yaml
actor:
  kl_ctl: 0.0  # KL 系数设为 0
```

**原因**（论文说明）：
> "We observe that the KL reward can impair performance, particularly in long chain-of-thought training, so we set it to zero."

在长推理链（long CoT）训练中，KL 惩罚会损害性能，因此完全禁用。

**代码实现**（`areal/engine/ppo/actor.py:compute_advantages()`）：

```python
# 第135-145行
ref_logp = data.get("ref_logp", torch.zeros_like(old_logp))
ref_logp *= loss_mask
old_logp *= loss_mask

# 计算 KL 奖励
kl_rewards = self.kl_estimator(old_logp, ref_logp)
kl_rewards = kl_rewards * self.kl_ctl  # kl_ctl = 0.0，所以 kl_rewards = 0

# 总奖励 = 任务奖励 + KL 奖励
tot_rewards = torch.zeros_like(reward_score)
tot_rewards[batch_indices, seqlens - 1] = reward_score + kl_rewards
```

由于 `kl_ctl = 0.0`，最终 `tot_rewards` 只包含任务奖励，没有 KL 惩罚。

## 🔍 完整示例

### 输入数据
```json
{
  "prompt": "Given a regular 2017-sided polygon... Find the probability...",
  "answer": "<think>详细推理过程...</think>\n\n\\boxed{\\dfrac{1}{3}}",
  "solutions": ["\\dfrac{1}{3}", "1/3", "0.333333"]
}
```

### 处理流程

1. **模型生成**：
   ```
   <think>
   First, I need to find the angle...
   Therefore, the probability is 1/3.
   </think>
   
   The final answer is \boxed{\dfrac{1}{3}}.
   ```

2. **答案提取**：
   ```python
   extracted = extract_answer(completion, "math")
   # 结果: "\\dfrac{1}{3}"
   ```

3. **答案验证**：
   ```python
   for sol in ["\\dfrac{1}{3}", "1/3", "0.333333"]:
       if math_equal(extracted, sol):
           raw_reward = 1
           break
   # 匹配第一个 solution，raw_reward = 1
   ```

4. **奖励计算**：
   ```python
   final_reward = (raw_reward + reward_bias) * reward_scaling
   final_reward = (1 + (-0.5)) * 10.0
   final_reward = 0.5 * 10.0 = +5
   ```

5. **优势计算**：
   ```python
   # 稀疏奖励：只在序列最后一个 token 给予奖励
   tot_rewards[batch_idx, seq_len - 1] = +5
   
   # 使用 GAE 计算优势
   advantages = compute_gae(tot_rewards, values, discount, gae_lambda)
   ```

## ⚙️ 配置参数总结

### Reward 相关参数

| 参数 | 值 | 说明 |
|------|-----|------|
| `reward_scaling` | 10.0 | 将 [0,1] 缩放到 [-5,+5] |
| `reward_bias` | -0.5 | 将 [0,1] 偏移到 [-0.5,+0.5] |
| `reward_clip` | None | 奖励裁剪（未启用） |
| `kl_ctl` | 0.0 | KL 惩罚系数（禁用） |

### Normalization 参数

```yaml
actor:
  reward_norm:
    mean_level: group    # 在 group 级别归一化均值
    std_level: group     # 在 group 级别归一化标准差
    group_size: 4        # 每组 4 个样本（n_samples）
  
  adv_norm:
    mean_level: batch    # 在 batch 级别归一化均值
    std_level: batch     # 在 batch 级别归一化标准差
```

**Reward Normalization**：
- 在每个 group（4个样本）内进行归一化
- 减少不同问题难度带来的奖励差异

**Advantage Normalization**：
- 在整个 batch 内进行归一化
- 稳定训练过程

### GRPO 特定参数

```yaml
actor:
  group_size: 4              # 每个问题采样 4 个答案
  temperature: 1.0           # 采样温度
  eps_clip: 0.4              # PPO 裁剪参数
  behav_imp_weight_cap: 5.0  # 重要性权重上限
  use_decoupled_loss: true   # 使用解耦损失
  recompute_logprob: true    # 重新计算 log prob
```

## 📊 与 GSM8K 的对比

| 特性 | GSM8K | AReaL-boba |
|------|-------|------------|
| **答案格式** | 数值（如 "42"） | LaTeX 公式（如 "\dfrac{1}{3}"） |
| **验证方式** | 简单数值匹配 | 符号数学等价性 |
| **奖励值** | 通常 ±1 | ±5（通过 scaling） |
| **KL 惩罚** | 通常启用 | 禁用（kl_ctl=0） |
| **难度** | 小学数学 | 竞赛级数学 |
| **推理长度** | 较短 | 很长（需要详细推理） |

## 🎓 关键洞察

1. **稀疏奖励**：只在序列末尾给予奖励，鼓励模型完成完整推理
2. **符号验证**：使用 sympy 进行数学等价性判断，而非简单字符串匹配
3. **禁用 KL**：长推理链训练中，KL 惩罚会阻碍探索，因此设为 0
4. **Group 归一化**：在每组样本内归一化奖励，减少难度偏差
5. **高奖励值**：±5 的奖励值提供更强的学习信号

## 🔧 实现建议

如果要在 ROLL 框架中实现类似的 reward 机制：

1. **复用 math_parser**：直接使用 `areal/reward/math_parser.py` 中的函数
2. **配置 scaling/bias**：确保正确转换奖励值
3. **禁用 KL**：对于长推理任务，设置 `kl_ctl=0.0`
4. **Group normalization**：实现 group-level 的奖励归一化
5. **稀疏奖励**：只在序列末尾分配奖励

## 📚 参考代码位置

- 答案提取：`AReaL/areal/reward/math_parser.py:extract_answer()` (L359-426)
- 数学验证：`AReaL/areal/reward/math_parser.py:math_equal()` (L494-680)
- Reward 函数：`AReaL/examples/math/boba_grpo.py:boba_reward_fn()` (L60-69)
- Reward 缩放：`AReaL/areal/engine/ppo/actor.py:compute_advantages()` (L111-118)
- KL 计算：`AReaL/areal/engine/ppo/actor.py:compute_advantages()` (L135-145)





