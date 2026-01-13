#!/usr/bin/env python3
"""
Prepare GSM8K dataset for ROLL training.

This script converts GSM8K Parquet/JSON format to ROLL's JSONL format.
"""

import json
import os
import sys
from pathlib import Path


def convert_gsm8k_to_roll(input_file, output_file, tag='gsm8k'):
    """
    Convert GSM8K Parquet/JSON to ROLL JSONL format.
    
    Args:
        input_file: Path to GSM8K file (e.g., train.parquet or train.json)
        output_file: Path to output JSONL file
        tag: Tag to add to each sample (default: 'gsm8k')
    """
    print("=" * 60)
    print("GSM8K to ROLL Format Converter")
    print("=" * 60)
    print(f"📥 Input:  {input_file}")
    print(f"📤 Output: {output_file}")
    print(f"🏷️  Tag:    {tag}")
    print("=" * 60)
    
    # Check if input file exists
    if not os.path.exists(input_file):
        print(f"\n❌ Error: Input file not found: {input_file}")
        print("\n💡 Available GSM8K locations:")
        print("   - /workspace/datasets/gsm8k/main/train-00000-of-00001.parquet")
        print("   - /workspace/models/gsm8k/train.json")
        sys.exit(1)
    
    # Read GSM8K data based on file format
    print("\n🔄 Reading GSM8K data...")
    
    if input_file.endswith('.parquet'):
        # Read Parquet format
        try:
            import pandas as pd
        except ImportError:
            print("❌ Error: pandas is required to read Parquet files")
            print("Please install: pip install pandas pyarrow")
            sys.exit(1)
        
        df = pd.read_parquet(input_file)
        print(f"✅ Loaded {len(df)} samples from Parquet")
        
        # Convert DataFrame to list of dicts
        gsm8k_data = []
        for _, row in df.iterrows():
            gsm8k_data.append({
                'question': row['question'],
                'answer': row['answer']
            })
    else:
        # Read JSON format
        with open(input_file, 'r', encoding='utf-8') as f:
            gsm8k_data = json.load(f)
        print(f"✅ Loaded {len(gsm8k_data)} samples from JSON")
    
    # Convert to ROLL format
    print("\n🔄 Converting to ROLL format...")
    roll_data = []
    for idx, item in enumerate(gsm8k_data, start=1):
        roll_item = {
            'id': idx,
            'source': 'gsm8k',
            'difficulty': '',  # GSM8K doesn't provide difficulty scores
            'prompt': item['question'],
            'messages': [
                {'role': 'user', 'content': item['question']}
            ],
            'ground_truth': item['answer'],  # Standard field for evaluation
            'case_type': '',  # Not applicable for GSM8K
            'test_case_function': '',  # Not applicable for GSM8K
            'test_cases': '',  # Not applicable for GSM8K
            'tag': tag
        }
        roll_data.append(roll_item)
    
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
        print(f"Ground Truth: {sample['ground_truth'][:100]}...")
        print(f"Tag: {sample['tag']}")
    
    print("\n💡 Usage in config:")
    print("=" * 60)
    print("data_args:")
    print("  file_name:")
    print(f"    - {output_file}")
    print("  template: qwen2_5")
    print("=" * 60)


def main():
    """Main function."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Convert GSM8K dataset to ROLL format',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Convert train set from Parquet (default)
  python prepare_gsm8k_data.py
  
  # Convert test set from Parquet
  python prepare_gsm8k_data.py \\
      --input /workspace/datasets/gsm8k/main/test-00000-of-00001.parquet \\
      --output /workspace/ROLL/data/gsm8k_test.jsonl
  
  # Convert from JSON format
  python prepare_gsm8k_data.py \\
      --input /workspace/models/gsm8k/train.json \\
      --output /workspace/ROLL/data/gsm8k_train.jsonl
        """
    )
    
    parser.add_argument(
        '--input',
        type=str,
        default='/workspace/datasets/gsm8k/main/train-00000-of-00001.parquet',
        help='Path to GSM8K file (default: /workspace/datasets/gsm8k/main/train-00000-of-00001.parquet)'
    )
    
    parser.add_argument(
        '--output',
        type=str,
        default='/workspace/ROLL/data/gsm8k_train.jsonl',
        help='Path to output JSONL file (default: /workspace/ROLL/data/gsm8k_train.jsonl)'
    )
    
    parser.add_argument(
        '--tag',
        type=str,
        default='gsm8k',
        help='Tag to add to each sample (default: gsm8k)'
    )
    
    args = parser.parse_args()
    
    convert_gsm8k_to_roll(args.input, args.output, args.tag)


if __name__ == "__main__":
    main()

