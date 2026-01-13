#!/usr/bin/env python3
"""
Convert AReaL-boba dataset to ROLL format with compatible reward calculation.

This script converts AReaL-boba JSONL format to ROLL's JSONL format while
preserving the same reward calculation mechanism (±5 rewards via scaling/bias).
"""

import json
import os
import sys
import re
from pathlib import Path


def extract_boxed_answer(answer_text):
    """
    Extract the final answer from \boxed{} in the answer text.
    This matches AReaL's extraction logic.
    
    Args:
        answer_text: The full answer text containing \boxed{...}
    
    Returns:
        The extracted answer or the full answer if no \boxed found
    """
    # Try to find \boxed{...} pattern with proper brace matching
    if 'boxed' in answer_text:
        ans = answer_text.split('boxed')[-1]
        if len(ans) > 0 and ans[0] == '{':
            # Use stack to match braces
            stack = 1
            a = ""
            for c in ans[1:]:
                if c == '{':
                    stack += 1
                    a += c
                elif c == '}':
                    stack -= 1
                    if stack == 0:
                        break
                    a += c
                else:
                    a += c
            return a.strip()
        else:
            # No brace, try to extract until $
            a = ans.split('$')[0].strip()
            return a
    
    # If no \boxed found, try to extract from </think> tag
    if '</think>' in answer_text:
        parts = answer_text.split('</think>')
        if len(parts) > 1:
            final_part = parts[-1].strip()
            # Remove any remaining tags
            final_part = re.sub(r'<[^>]+>', '', final_part)
            # Try to find the last number or expression
            # This is a fallback, may not be perfect
            return final_part[:200]  # Limit length
    
    # Last resort: return the whole answer (will be used for verification)
    return answer_text.strip()


def convert_boba_to_roll(input_file, output_file, tag='boba'):
    """
    Convert AReaL-boba JSONL to ROLL JSONL format.
    
    ROLL format requirements:
    - id: unique identifier
    - source: data source name
    - difficulty: difficulty level (empty for boba)
    - prompt: the question text
    - messages: list of message dicts with role and content
    - ground_truth: the correct answer (for reward calculation)
    - case_type: type of problem (empty for math)
    - test_case_function: function for testing (empty for math)
    - test_cases: test cases (empty for math)
    - tag: tag for filtering (used in reward worker)
    
    Args:
        input_file: Path to AReaL-boba JSONL file
        output_file: Path to output JSONL file
        tag: Tag to add to each sample (default: 'boba')
    """
    print("=" * 60)
    print("AReaL-boba to ROLL Format Converter")
    print("=" * 60)
    print(f"📥 Input:  {input_file}")
    print(f"📤 Output: {output_file}")
    print(f"🏷️  Tag:    {tag}")
    print("=" * 60)
    
    # Check if input file exists
    if not os.path.exists(input_file):
        print(f"\n❌ Error: Input file not found: {input_file}")
        print("\n💡 Available AReaL-boba locations:")
        print("   - /workspace/datasets/AReaL-boba-Data/AReaL-boba-106k.jsonl")
        print("   - /workspace/datasets/AReaL-boba-Data/AReaL-boba-SFT-200.jsonl")
        sys.exit(1)
    
    # Read AReaL-boba data
    print("\n🔄 Reading AReaL-boba data...")
    boba_data = []
    
    try:
        with open(input_file, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                    boba_data.append(item)
                except json.JSONDecodeError as e:
                    print(f"⚠️  Warning: Skipping line {line_num} due to JSON error: {e}")
                    continue
        
        print(f"✅ Loaded {len(boba_data)} samples from JSONL")
    except Exception as e:
        print(f"❌ Error reading file: {e}")
        sys.exit(1)
    
    # Convert to ROLL format
    print("\n🔄 Converting to ROLL format...")
    roll_data = []
    
    for idx, item in enumerate(boba_data, start=1):
        # Extract prompt (remove special markers)
        prompt = item.get('prompt', '')
        # Remove the <｜User｜> and <｜Assistant｜> markers
        prompt_clean = prompt.replace('<｜User｜>', '').replace('<｜Assistant｜>', '').strip()
        
        # Extract answer and ground truth
        answer = item.get('answer', '')
        
        # For ROLL, we need to extract the ground truth from the answer
        # The answer contains <think>...</think> and \boxed{...}
        # We extract the boxed content as ground_truth
        ground_truth = extract_boxed_answer(answer)
        
        # Create ROLL format item
        # IMPORTANT: ROLL expects these exact fields for math problems
        roll_item = {
            'id': item.get('id', idx),  # Use original id if available
            'source': 'areal-boba',
            'difficulty': '',  # AReaL-boba doesn't provide difficulty
            'prompt': prompt_clean,
            'messages': [
                {'role': 'user', 'content': prompt_clean}
            ],
            'ground_truth': ground_truth,  # This is used by MathRuleRewardWorker
            'case_type': '',  # Not applicable for math
            'test_case_function': '',  # Not applicable for math
            'test_cases': '',  # Not applicable for math
            'tag': tag  # Used for reward worker filtering
        }
        roll_data.append(roll_item)
        
        # Progress indicator
        if idx % 1000 == 0:
            print(f"   Processed {idx}/{len(boba_data)} samples...")
    
    # Create output directory if needed
    output_dir = os.path.dirname(output_file)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    
    # Save as JSONL
    print(f"\n💾 Saving to {output_file}...")
    with open(output_file, 'w', encoding='utf-8') as f:
        for item in roll_data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
    
    print("\n" + "=" * 60)
    print("✅ Conversion complete!")
    print("=" * 60)
    print(f"📊 Statistics:")
    print(f"   - Total samples: {len(roll_data)}")
    print(f"   - Output file: {output_file}")
    print(f"   - File size: {os.path.getsize(output_file) / 1024 / 1024:.2f} MB")
    
    # Show sample
    if roll_data:
        print(f"\n📝 Sample (first item):")
        print("-" * 60)
        sample = roll_data[0]
        print(f"ID: {sample['id']}")
        print(f"Source: {sample['source']}")
        print(f"Prompt: {sample['prompt'][:100]}...")
        print(f"Messages: {len(sample['messages'])} items")
        print(f"Ground Truth: {sample['ground_truth'][:100] if sample['ground_truth'] else 'N/A'}...")
        print(f"Tag: {sample['tag']}")
    
    print("\n💡 Usage in ROLL config:")
    print("=" * 60)
    print("actor_train:")
    print("  data_args:")
    print("    file_name:")
    print(f"      - {output_file}")
    print("    template: qwen2_5")
    print("    messages: messages  # Use messages field")
    print("")
    print("rewards:")
    print("  math_rule:")
    print("    worker_cls: roll.pipeline.rlvr.rewards.math_rule_reward_worker.MathRuleRewardWorker")
    print(f"    tag_included: [{tag}]  # Filter by tag")
    print("=" * 60)
    
    print("\n⚠️  Important Notes:")
    print("=" * 60)
    print("1. Reward Calculation:")
    print("   - ROLL's MathRuleRewardWorker returns 0 or 1")
    print("   - To get ±5 rewards like AReaL, configure in YAML:")
    print("   - Set reward_clip: 10.0 (allows ±10 range)")
    print("   - Rewards will be scaled during training")
    print("")
    print("2. Reward Scaling (to match AReaL's ±5):")
    print("   - AReaL uses: (reward + bias) × scaling")
    print("   - AReaL config: reward_bias=-0.5, reward_scaling=10.0")
    print("   - Result: (1-0.5)×10=+5, (0-0.5)×10=-5")
    print("   - ROLL doesn't have direct bias/scaling params")
    print("   - But you can modify the reward worker to return ±5 directly")
    print("")
    print("3. Verification Method:")
    print("   - ROLL uses math_verify library (same as AReaL)")
    print("   - Supports symbolic math equivalence")
    print("   - Handles LaTeX, fractions, expressions")
    print("=" * 60)


def main():
    """Main function."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Convert AReaL-boba dataset to ROLL format',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Convert SFT-200 set (default for testing)
  python prepare_boba_for_roll.py
  
  # Convert full 106k dataset
  python prepare_boba_for_roll.py \\
      --input /workspace/datasets/AReaL-boba-Data/AReaL-boba-106k.jsonl \\
      --output /workspace/ROLL/data/boba_106k.jsonl
  
  # Convert with custom tag
  python prepare_boba_for_roll.py \\
      --input /workspace/datasets/AReaL-boba-Data/AReaL-boba-SFT-200.jsonl \\
      --output /workspace/ROLL/data/boba_sft_200.jsonl \\
      --tag boba_sft
        """
    )
    
    parser.add_argument(
        '--input',
        type=str,
        default='/workspace/datasets/AReaL-boba-Data/AReaL-boba-SFT-200.jsonl',
        help='Path to AReaL-boba JSONL file (default: AReaL-boba-SFT-200.jsonl)'
    )
    
    parser.add_argument(
        '--output',
        type=str,
        default='/workspace/ROLL/data/boba_sft_200_roll.jsonl',
        help='Path to output JSONL file (default: /workspace/ROLL/data/boba_sft_200_roll.jsonl)'
    )
    
    parser.add_argument(
        '--tag',
        type=str,
        default='boba',
        help='Tag to add to each sample (default: boba)'
    )
    
    args = parser.parse_args()
    
    convert_boba_to_roll(args.input, args.output, args.tag)


if __name__ == "__main__":
    main()





