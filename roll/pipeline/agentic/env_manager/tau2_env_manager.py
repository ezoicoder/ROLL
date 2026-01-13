"""
Tau2 Environment Manager for ROLL
适配tau2的Orchestrator到ROLL的EnvManager接口
"""
import sys
import os
import json
import asyncio
from typing import Optional
from threading import Lock

import ray
import torch
import numpy as np
from omegaconf import DictConfig
from transformers import PreTrainedTokenizer

# 添加tau2_train到路径
TAU2_PARENT = os.path.abspath(os.path.join(os.path.dirname(__file__), '../env/tau2'))
if TAU2_PARENT not in sys.path:
    sys.path.insert(0, TAU2_PARENT)

# tau2导入
from tau2_train.orchestrator import Orchestrator
from tau2_train.user_simulator import UserSimulator
from tau2_train.evaluator.evaluator import evaluate_simulation
from tau2_train.domains.airline.environment import get_environment
from tau2_train.data_model.tasks import Task
from tau2_train.agent import LLMAgent
from tau2_train.tau2_agent_adapter import ROLLEngineAdapter

# ROLL导入
from roll.pipeline.agentic.agentic_config import AgenticConfig, EnvManagerConfig
from roll.distributed.scheduler.protocol import DataProto
from roll.distributed.scheduler.rollout_scheduler import GroupQueueManager
from roll.utils.logging import get_logger
from roll.pipeline.agentic.llm_proxy.policy_proxy import PolicyProxy


logger = get_logger()


class Tau2EnvManager:
    """Tau2环境管理器"""
    
    def __init__(
        self,
        worker_config: EnvManagerConfig,
        pipeline_config: AgenticConfig,
        env_config: DictConfig,
        tokenizer: PreTrainedTokenizer,
        processor,  # kept for compatibility with EnvironmentWorker, currently unused
        generate_scheduler,
        output_queue: GroupQueueManager,
        thread_lock: Lock,
        mode='train',
        *args, **kwargs
    ):
        self.logger = get_logger()
        self.worker_config = worker_config
        self.pipeline_config = pipeline_config
        self.env_config = env_config
        # tau2 相关的业务配置都放在 env_config["config"] 里
        # 这里统一抽出来，避免在顶层 env_config 上误取字段
        self.tau2_config = env_config.get("config", env_config)
        self.tokenizer = tokenizer
        self.output_queue = output_queue
        self.mode = mode
        self.generate_scheduler = generate_scheduler
        
        # Tau2特定配置
        self.user_model = env_config.get("user_model", "Qwen/Qwen2.5-14B-Instruct")
        self.user_base_url = env_config.get("user_base_url", "http://localhost:8000/v1")
        self.user_api_key = env_config.get("user_api_key", "empty")
        self.db_path = env_config.get("db_path", None)
        
        # Agent配置：是否使用推理模型（支持<think>标签）
        # 默认False，只有DeepSeek-R1、QwQ等推理模型才需要设为True
        self.is_reasoning_model = env_config.get("is_reasoning_model", False)
        self.n_trajs = env_config.get("n_trajs", 8)
        self.reward_type = env_config.get("reward_type", "all")
        self.max_context_length = env_config.get("max_context_length", 32768)
        
        # 状态
        self.group_seed = None
        self.episode_id = None
        self.running = False
        self.current_step = 0
        
        # 创建llm_proxy
        self.llm_proxy = PolicyProxy(
            generate_scheduler=generate_scheduler,
            llm_proxy_config=worker_config.llm_proxy,
            tokenizer=tokenizer,
            env=None
        )
        
        # 记录 env_id，后续用于构造 trajectory 级别的 src_rank
        self.env_id = int(env_config.get("env_id", 0))
        
        # 生成配置：从 pipeline_config.actor_infer.generating_args 读取，允许通过 yaml 控制
        from dataclasses import dataclass

        @dataclass
        class GConfig:
            n_samples: int = 1
            max_new_tokens: int = 1024
            temperature: float = 0.6
            top_p: float = 0.95
            top_k: int = 100
            repetition_penalty: float = 1.0
            num_return_sequences: int = 1
            stop_strings: list | None = None
            include_stop_str_in_output: bool = True

            def new(self, **kwargs):
                import copy

                cfg = copy.copy(self)
                for k, v in kwargs.items():
                    setattr(cfg, k, v)
                return cfg

        gen_args = pipeline_config.actor_infer.generating_args
        self.gconfig = GConfig(
            n_samples=1,
            max_new_tokens=gen_args.max_new_tokens,
            temperature=gen_args.temperature,
            top_p=gen_args.top_p,
            top_k=gen_args.top_k,
            repetition_penalty=gen_args.repetition_penalty,
            num_return_sequences=gen_args.num_return_sequences,
            stop_strings=gen_args.stop_strings,
            include_stop_str_in_output=gen_args.include_stop_str_in_output
            if gen_args.include_stop_str_in_output is not None
            else True,
        )
        
        # 使用 tau2_config 中的字段（如果没有则回退到 env_config 顶层）
        self.user_model = self.tau2_config.get("user_model", env_config.get("user_model", "Qwen/Qwen2.5-14B-Instruct"))
        self.user_base_url = self.tau2_config.get("user_base_url", env_config.get("user_base_url", "http://localhost:8000/v1"))
        self.user_api_key = self.tau2_config.get("user_api_key", env_config.get("user_api_key", "empty"))
        self.db_path = self.tau2_config.get("db_path", env_config.get("db_path", None))
        self.n_trajs = self.tau2_config.get("n_trajs", env_config.get("n_trajs", 8))
        self.reward_type = self.tau2_config.get("reward_type", env_config.get("reward_type", "all"))
        self.max_context_length = self.tau2_config.get("max_context_length", env_config.get("max_context_length", 32768))
        self.dataset_path = self.tau2_config.get(
            "dataset_path",
            # 作为兜底的默认路径，指向 tau2 airline 的 repeat 数据
            "roll/pipeline/agentic/env/tau2/tau2_train/airline_repeat.jsonl",
        )

        self.logger.info(
            f"Tau2EnvManager initialized with "
            f"user_model={self.user_model}, "
            f"user_base_url={self.user_base_url}, "
            f"dataset_path={self.dataset_path}"
        )
    
    def run_rollout_loop(self, data: DataProto):
        """ROLL的主循环接口"""
        self.running = True
        self.group_seed = data.meta_info.get("seed", 0)
        
        self.logger.info(f"Tau2 rollout loop started, group_seed={self.group_seed}")
        
        # 获取数据集
        dataset = self._load_dataset()
        
        while self.running:
            # 获取episode_id（GroupQueueManager 是 Ray actor，需要通过 remote() 调用）
            self.episode_id = ray.get(
                self.output_queue.get_episode_id.remote(self.env_config["group_id"])
            )
            if self.episode_id is None:
                self.logger.info("Tau2 rollout loop finished (no more episodes)")
                break
            
            # 从数据集获取任务
            task_data = self._get_task_from_dataset(dataset, self.episode_id)
            if task_data is None:
                self.logger.warning(f"No task data for episode {self.episode_id}")
                break
            
            try:
                # 运行tau2 episode
                rollout = asyncio.run(self._run_tau2_episode(task_data))
                
                if rollout is not None:
                    # 提交到queue（同样通过 Ray actor 接口）
                    ray.get(
                        self.output_queue.put.remote(
                            self.env_config['group_id'],
                            self.episode_id,
                            self.current_step,
                            rollout,
                        )
                    )
                    self.logger.info(f"Episode {self.episode_id} completed")
                
            except Exception as e:
                self.logger.error(f"Episode {self.episode_id} failed: {e}", exc_info=True)
                continue
    
    async def _run_tau2_episode(self, task_data):
        """运行单个tau2 episode"""
        # 解析任务
        if isinstance(task_data["evaluation_criteria"], str):
            task_data["evaluation_criteria"] = json.loads(task_data["evaluation_criteria"])
        
        task = Task.model_validate(task_data)
        
        # 并行生成n_trajs条轨迹
        trajs = await asyncio.gather(*[
            self._collect_single_trajectory(task, traj_idx)
            for traj_idx in range(self.n_trajs)
        ])
        
        # 转换为ROLL格式
        results = []
        rewards = []
        traj_indices = []  # 记录每个 record 属于哪条轨迹
        record_step_indices = []  # 记录每个 record 在其轨迹中的 step 索引
        traj_step_scores = {}  # 记录每条轨迹的 step scores: {traj_idx: [step_scores]}
        traj_valid_records = {}  # 记录每条轨迹有多少个有效 record（未被跳过）
        
        for traj_idx, (messages, records, reward) in enumerate(trajs):
            rewards.append(reward)
            traj_step_scores[traj_idx] = []  # 初始化这条轨迹的 step scores 列表
            traj_valid_records[traj_idx] = 0  # 初始化有效 record 计数
            
            for step_idx, record in enumerate(records):
                # 构造训练数据
                seq = record.input_tokens + record.output_tokens
                logprobs = [0.0] * record.input_len + record.output_logprobs
                loss_mask = [0] * record.input_len + [1] * record.output_len
                prompt_mask = [1] * record.input_len + [0] * record.output_len  # prompt_mask is complement of loss_mask
                
                if len(seq) <= self.max_context_length:
                    # 构造 scores（rewards）：只在最后一个 token 位置有值
                    scores_list = [0.0] * len(seq)
                    scores_list[-1] = float(reward)  # 将 reward 放在序列末尾
                    
                    res = dict(
                        input_ids=torch.tensor(seq, dtype=torch.long).unsqueeze(0),
                        loss_mask=torch.tensor(loss_mask, dtype=torch.long).unsqueeze(0),
                        response_mask=torch.tensor(loss_mask, dtype=torch.long).unsqueeze(0),  # response_mask = loss_mask
                        prompt_mask=torch.tensor(prompt_mask, dtype=torch.bool).unsqueeze(0),  # prompt_mask is complement of loss_mask
                        logprobs=torch.tensor(logprobs, dtype=torch.float).unsqueeze(0),
                        attention_mask=torch.ones(len(seq), dtype=torch.bool).unsqueeze(0),
                        rewards=torch.tensor(scores_list, dtype=torch.float).unsqueeze(0),  # [1, seq_len]
                    )
                    results.append(res)
                    traj_indices.append(traj_idx)
                    record_step_indices.append(step_idx)  # 记录这个 record 在轨迹中的步骤索引
                    traj_step_scores[traj_idx].append(0.0)  # 先初始化为 0，后面会被更新为平均值
                    traj_valid_records[traj_idx] += 1
                else:
                    self.logger.warning(
                        f"Sequence too long ({len(seq)} > {self.max_context_length}), skipping"
                    )
        
        # 将每条轨迹的 reward 平均分配到所有 steps
        for traj_idx in traj_step_scores:
            num_steps = len(traj_step_scores[traj_idx])
            if num_steps > 0:
                step_reward = float(rewards[traj_idx]) / num_steps
                traj_step_scores[traj_idx] = [step_reward] * num_steps
        
        if len(results) == 0:
            return None
        
        # 合并结果并转换为 DataProto 格式
        from roll.utils.data import concat_padded_tensors
        from roll.distributed.scheduler.protocol import DataProto
        from roll.utils.functionals import pad_to_length
        from tensordict import TensorDict
        import numpy as np
        
        # 先合并所有 results（这会 padding 到 batch 内的最大长度）
        self.logger.debug(f"[DEBUG] Merging {len(results)} records from {len(trajs)} trajectories")
        merged_dict = concat_padded_tensors(results)
        
        # DEBUG: 打印合并后的形状
        self.logger.debug(f"[DEBUG] After concat_padded_tensors:")
        for key, tensor in merged_dict.items():
            self.logger.debug(f"  {key}: shape={tensor.shape}, dtype={tensor.dtype}")
        
        # 计算原始序列长度（用于统计）
        avg_seq_length = merged_dict['attention_mask'].sum(dim=1).float().mean().item()
        
        # ⚠️ 关键步骤：padding 到固定的 sequence_length，确保不同 episode 长度一致
        # 这样在 RolloutScheduler.get_batch 中调用 DataProto.concat 时才不会出错
        sequence_length = self.pipeline_config.sequence_length
        self.logger.debug(f"[DEBUG] Target sequence_length={sequence_length}, avg_seq_length={avg_seq_length:.1f}")
        
        input_ids = pad_to_length(
            merged_dict["input_ids"], 
            length=sequence_length, 
            pad_value=self.tokenizer.pad_token_id
        )
        attention_mask = pad_to_length(
            merged_dict["attention_mask"], 
            length=sequence_length, 
            pad_value=0
        )
        loss_mask = pad_to_length(
            merged_dict["loss_mask"], 
            length=sequence_length, 
            pad_value=0
        )
        response_mask = pad_to_length(
            merged_dict["response_mask"], 
            length=sequence_length, 
            pad_value=0
        )
        prompt_mask = pad_to_length(
            merged_dict["prompt_mask"], 
            length=sequence_length, 
            pad_value=0
        )
        logprobs = pad_to_length(
            merged_dict["logprobs"], 
            length=sequence_length, 
            pad_value=0.0
        )
        scores = pad_to_length(
            merged_dict["rewards"], 
            length=sequence_length, 
            pad_value=0.0
        )
        
        # 计算 position_ids
        position_ids = torch.clip(torch.cumsum(attention_mask, dim=-1) - 1, min=0, max=None)
        
        # DEBUG: 打印 padding 后的形状
        self.logger.debug(f"[DEBUG] After pad_to_length:")
        self.logger.debug(f"  input_ids: {input_ids.shape}")
        self.logger.debug(f"  attention_mask: {attention_mask.shape}")
        self.logger.debug(f"  loss_mask: {loss_mask.shape}")
        self.logger.debug(f"  response_mask: {response_mask.shape}")
        self.logger.debug(f"  prompt_mask: {prompt_mask.shape}")
        self.logger.debug(f"  logprobs: {logprobs.shape}")
        self.logger.debug(f"  scores: {scores.shape}")
        self.logger.debug(f"  position_ids: {position_ids.shape}")
        
        # 计算统计指标
        mean_reward = sum(rewards) / len(rewards) if rewards else 0.0
        max_reward = max(rewards) if rewards else 0.0
        min_reward = min(rewards) if rewards else 0.0
        
        self.logger.debug(f"[DEBUG] Rewards: mean={mean_reward:.4f}, max={max_reward:.4f}, min={min_reward:.4f}")
        
        # 构造 DataProto 对象
        batch = DataProto(
            batch=TensorDict(
                {
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                    "position_ids": position_ids,
                    "loss_mask": loss_mask,
                    "response_mask": response_mask,
                    "prompt_mask": prompt_mask,
                    "logprobs": logprobs,
                    "scores": scores,
                },
                batch_size=input_ids.shape[0]
            ),
            non_tensor_batch={
                "episode_scores": np.array([mean_reward] * len(results), dtype=object),
                "step_scores": np.array([traj_step_scores[traj_idx][step_idx] for traj_idx, step_idx in zip(traj_indices, record_step_indices)], dtype=object),  # 每个 record 对应其那一步的 score
                "tags": np.array(["tau2"] * len(results), dtype=object),
                "env_ids": np.array([self.env_id] * len(results), dtype=object),
                "group_ids": np.array([self.env_config['group_id']] * len(results), dtype=object),
                "step": np.array(record_step_indices, dtype=object),  # 每个 record 在其轨迹中的步骤索引
                "traj_group_id": np.array([f"tau2_{self.env_config['group_id']}_{self.episode_id}_{self.group_seed}"] * len(results), dtype=object),
                "traj_id": np.array([f"tau2_{self.env_config['group_id']}_{self.episode_id}_{self.group_seed}_{self.env_id}_{traj_idx}" for traj_idx in traj_indices], dtype=object),
            },
            meta_info={
                "metrics": {
                    "env/tau2/mean_reward": mean_reward,
                    "env/tau2/max_reward": max_reward,
                    "env/tau2/min_reward": min_reward,
                    "env/tau2/num_trajectories": len(trajs),
                    "env/tau2/num_records": len(results),
                    "env/tau2/avg_sequence_length": avg_seq_length,
                }
            }
        )
        
        self.logger.info(
            f"Episode {self.episode_id}: {len(results)} records, "
            f"{len(trajs)} trajs, mean_reward={mean_reward:.4f}, "
            f"batch_size={batch.batch.batch_size}"
        )
        
        return batch
    
    def _build_engine_adapter(self, traj_idx: int) -> ROLLEngineAdapter:
        """为每条trajectory构造专属的engine adapter，确保请求在GPU上独立路由。"""
        base = self.env_id * max(self.n_trajs, 1)
        src_rank = base + traj_idx
        return ROLLEngineAdapter(
            llm_proxy=self.llm_proxy,
            tokenizer=self.tokenizer,
            src_rank=src_rank,
        )
    
    async def _collect_single_trajectory(self, task, traj_idx: int):
        """收集单条轨迹"""
        # 创建环境
        environment = get_environment(self.db_path)
        engine_adapter = self._build_engine_adapter(traj_idx)
        
        # ✓ 创建Agent，使用真实的engine_adapter
        # 对应 tau2_train.agent.LLMAgent.__init__ 的签名：
        # (llm_engine, tokenizer, gconfig, domain_policy, tools, max_context_length=..., is_reasoning_model=...)
        agent = LLMAgent(
            llm_engine=engine_adapter,                # ← trajectory绑定独立adapter
            tokenizer=self.tokenizer,
            gconfig=self.gconfig,
            domain_policy=environment.get_policy(),
            tools=environment.get_tools(),
            max_context_length=self.max_context_length - 100,
            is_reasoning_model=self.is_reasoning_model,  # 从配置文件读取
        )
        
        # 创建User Simulator
        user = UserSimulator(
            instructions=task.user_scenario,
            llm=self.user_model,
            api_key=self.user_api_key,
            base_url=self.user_base_url,
        )
        
        # 创建Orchestrator
        orchestrator = Orchestrator(
            domain="airline",
            agent=agent,
            user=user,
            environment=environment,
            task=task,
        )
        
        # 运行对话
        simulation = await orchestrator.run()
        
        # 计算奖励
        reward_info = await evaluate_simulation(
            task=task,
            simulation=simulation,
            evaluation_type=self.reward_type,
            llm=self.user_model,
            api_key=self.user_api_key,
            base_url=self.user_base_url,
            db_path=self.db_path,
        )
        
        # 提取数据
        messages = orchestrator.get_trajectory()
        records = agent.records if hasattr(agent, 'records') else []
        
        # 计算reward
        if self.reward_type == "db":
            reward = reward_info.db_check.db_reward if reward_info and reward_info.db_check else 0
        else:
            reward = reward_info.reward if reward_info else 0
        
        return messages, records, reward
    
    def _load_dataset(self):
        """加载数据集"""
        # 优先使用 tau2_config / 初始化阶段解析出来的路径
        dataset_path = self.dataset_path
        
        with open(dataset_path, 'r') as f:
            lines = f.readlines()
        
        dataset = [json.loads(line) for line in lines]
        self.logger.info(f"Loaded {len(dataset)} tasks from {dataset_path}")
        return dataset
    
    def _get_task_from_dataset(self, dataset, episode_id):
        """从数据集获取任务"""
        if episode_id >= len(dataset):
            return None
        return dataset[episode_id]
    
    def update_step(self, global_step):
        """更新全局步数"""
        self.current_step = global_step
    
    def stop(self):
        """停止rollout"""
        self.running = False
        self.logger.info("Tau2 rollout stopped")

