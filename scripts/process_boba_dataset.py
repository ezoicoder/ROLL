import json
from collections import Counter
from pathlib import Path
from transformers import AutoTokenizer # 导入 AutoTokenizer


def _analyze_lengths(name: str, lengths: list[int]) -> None:
    print(f"\n==== {name} prompt token 长度统计 ====") # 更新打印信息
    total = len(lengths)
    print(f"总样本数: {total}")
    if not lengths:
        print("没有统计到任何 prompt。")
        return

    lengths.sort()
    min_len = lengths[0]
    max_len = lengths[-1]
    avg_len = sum(lengths) / len(lengths)

    def percentile(p: float) -> int:
        idx = int(p * (len(lengths) - 1))
        return lengths[idx]

    print("prompt token 长度统计：") # 更新打印信息
    print(f"- 最小长度: {min_len}")
    print(f"- 最大长度: {max_len}")
    print(f"- 平均长度: {avg_len:.2f}")
    print(f"- 25% 分位: {percentile(0.25)}")
    print(f"- 50% 分位(中位数): {percentile(0.5)}")
    print(f"- 75% 分位: {percentile(0.75)}")
    print(f"- 95% 分位: {percentile(0.95)}")

    # 简单做一个按 100 token 分桶的分布 (调整分桶大小以适应 token 长度)
    bucket_size = 100
    buckets = Counter((l // bucket_size) * bucket_size for l in lengths)
    print("\n按 100 token 一档的粗略分布：") # 更新打印信息
    for start in sorted(buckets):
        end = start + bucket_size - 1
        cnt = buckets[start]
        print(f"- [{start:4d}, {end:4d}] : {cnt}")


def main():
    root = Path(__file__).resolve().parents[1]

    # 加载 tokenizer
    model_path = "/workspace/models/DeepSeek-R1-Distill-Qwen-1.5B"
    tokenizer = AutoTokenizer.from_pretrained(model_path)

    # 1) 就地修改 boba_106k_roll.jsonl 的 source，并统计 prompt 长度
    boba_path = root / "data" / "boba_106k_roll.jsonl"
    boba_lengths: list[int] = []  # 只统计保留下来的样本
    modified_objs: list[dict] = []
    dropped = 0

    with boba_path.open("r", encoding="utf-8") as fin:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)

            # 统一修改 source 字段
            obj["source"] = "boba"

            # 统计 prompt token 长度
            prompt = obj.get("prompt", "")
            plen = len(tokenizer.encode(prompt)) # 使用 tokenizer 编码并获取 token 长度

            # 丢弃长度超过 1000 的样本（按 token 数，根据之前 yaml 里的 prompt_length 1024 调整，这里给个经验值）
            if plen >= 1000: # 调整丢弃阈值
                dropped += 1
                continue

            boba_lengths.append(plen)

            modified_objs.append(obj)

    # 覆盖原文件
    with boba_path.open("w", encoding="utf-8") as fout:
        for new_id, obj in enumerate(modified_objs, start=1):
            obj["id"] = new_id
            fout.write(json.dumps(obj, ensure_ascii=False) + "\n")

    print(f"boba_106k_roll.jsonl 丢弃的样本数（prompt token 长度 >= 1000）: {dropped}") # 更新打印信息
    _analyze_lengths("boba_106k_roll.jsonl", boba_lengths)

    # 2) 仅统计 gsm8k_train.jsonl 的 prompt 长度，不修改文件
    gsm8k_path = root / "data" / "gsm8k_train.jsonl"
    gsm_lengths: list[int] = []
    with gsm8k_path.open("r", encoding="utf-8") as fin:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            prompt = obj.get("prompt", "")
            gsm_lengths.append(len(tokenizer.encode(prompt))) # 使用 tokenizer 编码并获取 token 长度

    _analyze_lengths("gsm8k_train.jsonl", gsm_lengths)


if __name__ == "__main__":
    main()


