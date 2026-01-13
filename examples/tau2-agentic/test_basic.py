#!/usr/bin/env python3
"""基本功能测试"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../roll/pipeline/agentic/env'))

print("1. 测试导入...")
try:
    from tau2_train.orchestrator import Orchestrator
    from tau2_train.agent import LLMAgent
    from tau2_train.tau2_agent_adapter import ROLLEngineAdapter
    from tau2_train.domains.airline.environment import get_environment
    print("   ✓ 导入成功")
except Exception as e:
    print(f"   ✗ 导入失败: {e}")
    sys.exit(1)

print("\n2. 测试adapter...")
try:
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained("/workspace/models/DeepSeek-R1-Distill-Qwen-1.5B", trust_remote_code=True)
    
    class MockProxy:
        def generate(self, messages, lm_input, generation_config):
            import torch
            from tensordict import TensorDict
            return type('obj', (), {'batch': TensorDict({'responses': torch.tensor([[1,2,3]])}, batch_size=[1])})()
    
    adapter = ROLLEngineAdapter(MockProxy(), tokenizer)
    print("   ✓ Adapter创建成功")
except Exception as e:
    print(f"   ✗ Adapter失败: {e}")
    sys.exit(1)

print("\n3. 测试环境...")
try:
    env = get_environment(None)
    policy = env.get_policy()
    tools = env.get_tools()
    print(f"   ✓ 环境创建成功 (tools: {len(tools)})")
except Exception as e:
    print(f"   ✗ 环境失败: {e}")
    sys.exit(1)

print("\n✅ 基本测试通过")


