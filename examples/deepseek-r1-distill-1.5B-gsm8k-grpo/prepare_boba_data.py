#!/usr/bin/env python3
"""
Prepare AReaL-boba dataset for ROLL training.

This script converts AReaL-boba JSONL format to ROLL's JSONL format.
AReaL-boba is a math reasoning dataset with detailed thinking process.
"""

import json
import os
import sys
from pathlib import Path


def convert_boba_to_roll(input_file, output_file, tag='boba'):
    """
    Convert AReaL-boba JSONL to ROLL JSONL format.
    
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
        # Extract prompt (remove special markers if needed)
        prompt = item.get('prompt', '')
        # Remove the <｜User｜> marker if present
        prompt_clean = prompt.replace('<｜User｜>', '').strip()
        
        # Extract answer
        answer = item.get('answer', '')
        
        # Extract ground truth (final answer in \boxed{})
        # This is a simple extraction; you might want to improve it
        ground_truth = extract_boxed_answer(answer)
        
        # Create ROLL format item
        roll_item = {
            'id': item.get('id', idx),  # Use original id if available
            'source': 'areal-boba',
            'difficulty': '',  # AReaL-boba doesn't provide difficulty scores
            'prompt': prompt_clean,
            'messages': [
                {'role': 'user', 'content': prompt_clean}
            ],
            'ground_truth': ground_truth,  # Extracted answer for evaluation
            'full_answer': answer,  # Keep full answer with thinking process
            'case_type': 'math_reasoning',  # Indicate this is math reasoning
            'test_case_function': '',  # Not applicable for math reasoning
            'test_cases': '',  # Not applicable for math reasoning
            'tag': tag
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
        print(f"Case Type: {sample['case_type']}")
        print(f"Tag: {sample['tag']}")
    
    print("\n💡 Usage in config:")
    print("=" * 60)
    print("data_args:")
    print("  file_name:")
    print(f"    - {output_file}")
    print("  template: qwen2_5")
    print("=" * 60)


def extract_boxed_answer(answer_text):
    """
    Extract the final answer from \boxed{} in the answer text.
    
    Args:
        answer_text: The full answer text containing \boxed{...}
    
    Returns:
        The extracted answer or empty string if not found
    """
    import re
    
    # Try to find \boxed{...} pattern
    # This handles nested braces by finding the last \boxed
    pattern = r'\\boxed\{([^}]+)\}'
    matches = re.findall(pattern, answer_text)
    
    if matches:
        # Return the last boxed answer (usually the final answer)
        return matches[-1].strip()
    
    # If no \boxed found, try to extract from the end of answer
    # Look for patterns like "The answer is X" or "Therefore, X"
    if '</think>' in answer_text:
        # Get text after </think>
        parts = answer_text.split('</think>')
        if len(parts) > 1:
            final_part = parts[-1].strip()
            # Remove any remaining tags
            final_part = re.sub(r'<[^>]+>', '', final_part)
            return final_part[:200]  # Limit length
    
    return ''


def main():
    """Main function."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Convert AReaL-boba dataset to ROLL format',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Convert SFT-200 set (default for testing)
  python prepare_boba_data.py
  
  # Convert full 106k dataset
  python prepare_boba_data.py \\
      --input /workspace/datasets/AReaL-boba-Data/AReaL-boba-106k.jsonl \\
      --output /workspace/ROLL/data/boba_106k.jsonl
  
  # Convert SFT-200 with custom tag
  python prepare_boba_data.py \\
      --input /workspace/datasets/AReaL-boba-Data/AReaL-boba-SFT-200.jsonl \\
      --output /workspace/ROLL/data/boba_sft_200.jsonl \\
      --tag boba-sft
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
        default='/workspace/ROLL/data/boba_sft_200.jsonl',
        help='Path to output JSONL file (default: /workspace/ROLL/data/boba_sft_200.jsonl)'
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





