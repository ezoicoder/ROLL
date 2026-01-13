"""
Tau2 Agent Adapter - 让tau2_train的LLMAgent能用ROLL的llm_proxy
"""
from dataclasses import dataclass


@dataclass
class ROLLEngineAdapter:
    """
    适配器：让AReaL的LLMAgent能用ROLL的llm_proxy
    
    AReaL接口：
        req = ModelRequest(rid, input_ids, gconfig)
        resp = await engine.agenerate(req)
        resp.output_tokens, resp.output_logprobs, resp.output_versions
    
    ROLL接口：
        lm_output = llm_proxy.generate(messages, lm_input, generation_config)
        lm_output.batch['responses']
    """
    
    def __init__(self, llm_proxy, tokenizer, src_rank: int | None = None):
        self.llm_proxy = llm_proxy
        self.tokenizer = tokenizer
        self.version = 0
        # src_rank 对应 ROLL 中的 env_id，用于在 generate_scheduler 中路由请求
        # 如果外部没有显式传入，则默认使用 0
        self.src_rank = 0 if src_rank is None else int(src_rank)
    
    def get_version(self):
        return self.version
    
    def set_version(self, version):
        self.version = version
    
    async def agenerate(self, req):
        """
        适配AReaL的agenerate调用到ROLL的llm_proxy.generate
        
        Args:
            req: ModelRequest(rid, input_ids, gconfig)
        
        Returns:
            Response对象，包含：
            - output_tokens
            - output_logprobs
            - output_versions
            - text
        """
        from roll.distributed.scheduler.protocol import DataProto
        from tensordict import TensorDict
        import torch
        
        # 构造ROLL的lm_input
        input_ids = req.input_ids
        if not isinstance(input_ids, torch.Tensor):
            input_ids = torch.tensor(input_ids)

        # 构造DataProto
        if input_ids.dim() == 1:
            input_ids = input_ids.unsqueeze(0)
        attention_mask = torch.ones_like(input_ids)
        # 与 RLVR 其他路径保持一致，用 attention_mask 的累加和作为 position_ids
        position_ids = attention_mask.cumsum(dim=-1)

        lm_input = DataProto(
            batch=TensorDict(
                {
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                    "position_ids": position_ids,
                },
                batch_size=[1],
            ),
            meta_info={},
        )
        # ROLL 的 RequestScheduler 需要从 meta_info["src_rank"] 中知道请求源 env 的 rank
        lm_input.meta_info["src_rank"] = self.src_rank
        
        # 生成配置：从 req.gconfig 读取采样参数，缺失时使用合理默认值
        generation_config = {
            "max_new_tokens": req.gconfig.max_new_tokens,
            "temperature": getattr(req.gconfig, "temperature", 0.6),
            "top_p": getattr(req.gconfig, "top_p", 0.95),
            "top_k": getattr(req.gconfig, "top_k", 100),  # 默认 top_k=100
            # 补充其他常用采样字段，避免后续再报 KeyError
            "repetition_penalty": getattr(req.gconfig, "repetition_penalty", 1.0),
            "num_return_sequences": getattr(req.gconfig, "num_return_sequences", 1),
            "stop_strings": getattr(req.gconfig, "stop_strings", []),
            "include_stop_str_in_output": getattr(
                req.gconfig, "include_stop_str_in_output", True
            ),
        }
        
        # 调用ROLL的llm_proxy
        # 注意：llm_proxy.generate是同步的，不是async
        lm_output = self.llm_proxy.generate(
            messages=[],  # tau2不用messages格式
            lm_input=lm_input,
            generation_config=generation_config,
        )

        # 检查 lm_output 是否为 None (请求可能被 abort 或失败)
        if lm_output is None:
            raise RuntimeError(
                f"llm_proxy.generate returned None. Request may have been aborted or failed. "
                f"Request config: max_new_tokens={generation_config['max_new_tokens']}, "
                f"temperature={generation_config['temperature']}"
            )

        # 提取response（仅模型新生成的部分）
        responses = lm_output.batch["responses"][0]  # [seq_len]

        # 提取输入tokens，供Tau2的 Record 统计使用
        prompt_tokens = req.input_ids
        if hasattr(prompt_tokens, "tolist"):
            prompt_tokens = prompt_tokens.tolist()

        # 构造返回对象，使其接口尽量对齐 AReaL 的 ModelResponse
        class Response:
            def __init__(self, tokens, input_tokens, tokenizer, version):
                # 输入部分
                self.input_tokens = input_tokens
                self.input_len = len(self.input_tokens)

                # 输出部分
                self.output_tokens = tokens.tolist() if hasattr(tokens, "tolist") else tokens
                self.output_len = len(self.output_tokens)
                self.text = tokenizer.decode(self.output_tokens, skip_special_tokens=False)

                # logprobs: ROLL 目前不直接提供，用 0 填充
                self.output_logprobs = lm_output.batch.get(
                    "output_logprobs", [0.0] * len(self.output_tokens)
                )
                if isinstance(self.output_logprobs, torch.Tensor):
                    self.output_logprobs = self.output_logprobs.tolist()

                # versions: 填充当前 version
                self.output_versions = [version] * len(self.output_tokens)

        return Response(responses, prompt_tokens, self.tokenizer, self.version)

