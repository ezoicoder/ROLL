#!/usr/bin/env python3
"""
测试单个tau2 episode
用于验证环境、User Simulator、Agent的集成
"""
import sys
import os
import asyncio

# 添加路径（模仿AReaL的方式）
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../'))
TAU2_PARENT = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../roll/pipeline/agentic/env/tau2'))
if TAU2_PARENT not in sys.path:
    sys.path.insert(0, TAU2_PARENT)

from transformers import AutoTokenizer
from dataclasses import dataclass

@dataclass
class GenerationHyperparameters:
    """简化的生成配置"""
    n_samples: int = 1
    max_new_tokens: int = 1024
    temperature: float = 0.6
    top_p: float = 0.95

# tau2_train包导入（这样内部相对导入能工作）
from tau2_train.orchestrator import Orchestrator
from tau2_train.agent import LLMAgent
from tau2_train.user_simulator import UserSimulator
from tau2_train.evaluator.evaluator import evaluate_simulation
from tau2_train.domains.airline.environment import get_environment, get_tasks
from tau2_train.data_model.tasks import Task


class MockEngine:
    """模拟推理引擎用于测试"""
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.version = 0
        
    def get_version(self):
        return self.version
    
    async def agenerate(self, prompts, gconfig):
        """模拟生成"""
        # 简单返回固定文本
        return [
            {
                "text": "I understand. Let me help you book a flight.",
                "logprobs": [0.0] * 10,
                "tokens": list(range(10))
            }
        ] * len(prompts)


async def test_single_episode():
    """测试单个episode"""
    print("=" * 60)
    print("Testing Tau2 Single Episode")
    print("=" * 60)
    
    # 1. 加载tokenizer
    print("\n[1/5] Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        "/workspace/models/DeepSeek-R1-Distill-Qwen-1.5B",
        trust_remote_code=True
    )
    print("✓ Tokenizer loaded")
    
    # 2. 创建gconfig
    print("\n[2/5] Creating generation config...")
    gconfig = GenerationHyperparameters(
        n_samples=1,
        max_new_tokens=1024,
        temperature=0.6,
        top_p=0.95,
    )
    print("✓ Config created")
    
    # 3. 获取测试任务
    print("\n[3/5] Loading test task...")
    tasks = get_tasks()
    task = tasks[0]  # 使用第一个任务
    print(f"✓ Task loaded: {task.id}")
    print(f"  Scenario: {task.user_scenario[:100]}...")
    
    # 4. 创建环境和组件
    print("\n[4/5] Creating environment...")
    environment = get_environment(db_path=None)
    
    # 模拟engine
    mock_engine = MockEngine(tokenizer)
    
    # 创建Agent
    agent = LLMAgent(
        engine=mock_engine,
        tokenizer=tokenizer,
        gconfig=gconfig,
        policy=environment.get_policy(),
        tools=environment.get_tools(),
        max_context_length=32768,
        is_reasoning_model=True,
    )
    
    # 创建User Simulator（需要实际的API）
    user = UserSimulator(
        instructions=task.user_scenario,
        llm="Qwen/Qwen2.5-14B-Instruct",
        api_key="empty",
        base_url="http://localhost:8000/v1",
    )
    
    print("✓ Components created")
    
    # 5. 运行对话
    print("\n[5/5] Running episode...")
    print("-" * 60)
    
    orchestrator = Orchestrator(
        domain="airline",
        agent=agent,
        user=user,
        environment=environment,
        task=task,
        max_steps=10,  # 限制步数用于测试
    )
    
    try:
        simulation = await orchestrator.run()
        print("-" * 60)
        print("✓ Episode completed!")
        print(f"  Steps: {len(simulation.messages)}")
        print(f"  Termination: {simulation.termination_reason}")
        
        # 评估
        print("\nEvaluating...")
        reward_info = await evaluate_simulation(
            task=task,
            simulation=simulation,
            evaluation_type="all",
            llm="Qwen/Qwen2.5-14B-Instruct",
            api_key="empty",
            base_url="http://localhost:8000/v1",
        )
        
        print(f"✓ Reward: {reward_info.reward}")
        
        print("\n" + "=" * 60)
        print("✅ Test PASSED!")
        print("=" * 60)
        
        return True
        
    except Exception as e:
        print("-" * 60)
        print(f"❌ Test FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = asyncio.run(test_single_episode())
    sys.exit(0 if success else 1)

