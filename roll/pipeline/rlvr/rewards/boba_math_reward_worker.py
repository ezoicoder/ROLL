"""
Boba Math Reward Worker - Compatible with AReaL's ±5 reward mechanism.

This is a modified version of MathRuleRewardWorker that returns ±5 rewards
instead of 0/1, matching AReaL's reward calculation:
- Correct answer: +5
- Incorrect answer: -5

This eliminates the need for reward_bias and reward_scaling configuration.
"""

import logging
logging.getLogger('latex2sympy2_extended.math_normalization').setLevel(logging.ERROR)

from functools import partial
from typing import Optional, Union
import json
import re
import signal
import multiprocessing

import torch
from math_verify import parse, verify

from roll.configs.worker_config import WorkerConfig
from roll.distributed.executor.worker import Worker
from roll.distributed.scheduler.decorator import Dispatch, register
from roll.distributed.scheduler.protocol import DataProto
from roll.models.model_providers import default_tokenizer_provider


class timeout:
    def __init__(self, seconds=1, error_message="Timeout"):
        self.seconds = seconds
        self.error_message = error_message

    def handle_timeout(self, signum, frame):
        raise TimeoutError(self.error_message)

    def __enter__(self):
        signal.signal(signal.SIGALRM, self.handle_timeout)
        signal.alarm(self.seconds)

    def __exit__(self, type, value, traceback):
        signal.alarm(0)


def _extract_after_last_end_think(response: str) -> str:
    """
    Extract text after the last </think> tag.
    
    Validation logic:
    - If contains <think> tag, return empty string
    - If contains more than one </think> tag, return empty string
    
    Extraction priority:
    1. Split by last '</think>'
    2. If not found, split by last '\n\n'
    3. If not found, return empty string
    """
    # Return empty if contains <think> or multiple </think>
    if "<think>" in response or response.count('</think>') > 1:
        return ""
    
    # Try to split by '</think>'
    _before_think, sep_think, after_think = response.rpartition('</think>')
    
    if sep_think:
        return after_think.strip()
    else:
        # Try to split by '\n\n'
        _before_newline, sep_newline, after_newline = response.rpartition('\n\n')
        if sep_newline:
            return after_newline.strip()
        else:
            return ""


def _hf_verify_math_sample(response, answer, result):
    try:
        # Clean response before parsing
        cleaned_response = _extract_after_last_end_think(response)
        
        # Parse response (no fallback to avoid garbage output)
        parsed_answers = parse(cleaned_response, fallback_mode="no_fallback")
        
        if not parsed_answers:
            exect_answer = None
        else:
            exect_answer = parsed_answers[0]

        gold_answer = parse(answer)

        if gold_answer is None or exect_answer is None:
            result.append((False, "", ""))
        else:
            ans = verify(gold_answer[0], exect_answer)
            result.append((ans, str(gold_answer[0]), str(exect_answer)))
            
    except Exception as e:
        result.append((False, "", ""))


def hf_verify_math_sample(answer_a, answer_b, timeout_sec=5.0):
    with multiprocessing.Manager() as manager:
        result = manager.list()
        
        p = multiprocessing.Process(
            target=_hf_verify_math_sample,
            args=(answer_a, answer_b, result)
        )
        
        p.start()
        try:
            max_timeout = min(timeout_sec + 1, 10)
            p.join(timeout=max_timeout)
        except Exception as e:
            pass
        finally:
            if p.is_alive():
                p.terminate()
                p.join(timeout=2)
                if p.is_alive():
                    p.kill()
            p.join(timeout=2)
        
        if not result:
            return False, "", ""
        return result[0]


class BobaMathRewardWorker(Worker):
    """
    Boba Math Reward Worker with ±5 rewards (matching AReaL).
    
    This worker returns:
    - +5 for correct answers
    - -5 for incorrect answers
    
    This matches AReaL's reward mechanism:
    AReaL: (1 + (-0.5)) × 10 = +5 (correct)
    AReaL: (0 + (-0.5)) × 10 = -5 (incorrect)
    """

    def __init__(self, worker_config: WorkerConfig):
        super().__init__(worker_config=worker_config)
        self.rank_info.dp_rank = self.rank_info.rank
        self.rank_info.dp_size = self.rank_info.world_size
        self.tokenizer = default_tokenizer_provider(model_args=self.worker_config.model_args)
        
        # Reward values (matching AReaL)
        self.correct_reward = 5.0
        self.incorrect_reward = -5.0
        
        self.logger.info(f"BobaMathRewardWorker initialized with rewards: "
                        f"correct={self.correct_reward}, incorrect={self.incorrect_reward}")

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def initialize(self, pipeline_config):
        pass

    @register(dispatch_mode=Dispatch.DP_MP_COMPUTE, clear_cache=False)
    def compute_rewards(self, data: DataProto):
        verify_answer = []
        
        response_text_list = self.tokenizer.batch_decode(
            data.batch["responses"], 
            skip_special_tokens=False
        )
        
        for response, answer in zip(response_text_list, data.non_tensor_batch["ground_truth"]):
            response = response.replace("<|endoftext|>", "").replace("<pad>", "")
            
            try:
                with timeout(5):
                    correct, extracted_ground_truth, extracted_response = hf_verify_math_sample(
                        response, f"${answer}$"
                    )
            
                log_data = {
                    "response": response[:200],  # Truncate for logging
                    "extracted_response": extracted_response,
                    "answer": answer,
                    "extracted_ground_truth": extracted_ground_truth,
                    "correct": correct,
                    "reward": self.correct_reward if correct else self.incorrect_reward
                }
                self.logger.debug(json.dumps(log_data, ensure_ascii=False))

            except Exception as e:
                self.logger.error(
                    f"Timeout or error during hf_verify_math_sample. "
                    f"answer: {answer}, response: {response[:100]}..."
                )
                correct = False
            
            # Return ±5 rewards (matching AReaL)
            if correct:
                verify_answer.append(self.correct_reward)
            else:
                verify_answer.append(self.incorrect_reward)
        
        # Convert to tensors
        token_level_rewards = torch.zeros_like(data.batch["responses"], dtype=torch.float16)
        scores = torch.tensor(
            [1 if r == self.correct_reward else 0 for r in verify_answer], 
            dtype=torch.float16
        )
        response_level_rewards = torch.tensor(verify_answer, dtype=torch.float16)

        output = DataProto.from_dict(
            tensors={
                "token_level_rewards": token_level_rewards,
                "response_level_rewards": response_level_rewards,
                "scores": scores,
            }
        )

        self.logger.debug(
            f"Reward output: response_level_rewards mean={response_level_rewards.mean():.2f}, "
            f"correct_rate={scores.mean():.2%}"
        )
        return output





