import json
import re
import sys
import os

def analyze_log(file_path):
    data = {}

    print(f"Reading {file_path}...")
    
    with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            # Look for JSON structure in the line
            # The JSON typically starts with { and contains "time/step_total"
            if '"time/step_total":' not in line:
                continue
            
            try:
                # Find the start of the JSON object
                json_start = line.find('{')
                if json_start == -1:
                    continue
                
                json_str = line[json_start:].strip()
                # Sometimes there might be trailing garbage, try to parse
                try:
                    record = json.loads(json_str)
                except json.JSONDecodeError:
                    # simplistic retry if there are extra chars at the end
                    # Assuming the log line ends with the json, but just in case
                    continue

                if 'system/global_step' in record:
                    step = record['system/global_step']
                    
                    # Filter out steps > 91
                    if step > 91:
                        continue
                        
                    # Only keep the first occurrence of each step
                    if step in data:
                        continue

                    # Extract desired metrics
                    step_time = record.get('time/step_total', 0)
                    # The user asked for "length" (token count)
                    # Available fields typically: token/total_length/mean, token/prompt_length/mean, token/response_length/mean
                    # We'll grab total_length mean as the primary "length" metric
                    total_len_mean = record.get('token/total_length/mean', 0)
                    prompt_len_mean = record.get('token/prompt_length/mean', 0)
                    response_len_mean = record.get('token/response_length/mean', 0)
                    batch_size = record.get('system/batch_size', 0)
                    
                    tokens_per_sec = 0
                    samples_per_sec = 0
                    if step_time > 0:
                        # throughput = (batch_size * mean_tokens_per_sample) / time
                        tokens_per_sec = (batch_size * total_len_mean) / step_time
                        samples_per_sec = batch_size / step_time

                    data[step] = {
                        'step_total_time': step_time,
                        'total_length_mean': total_len_mean,
                        'prompt_length_mean': prompt_len_mean,
                        'response_length_mean': response_len_mean,
                        'batch_size': batch_size,
                        'tokens_per_sec': tokens_per_sec,
                        'samples_per_sec': samples_per_sec
                    }
            except Exception as e:
                # print(f"Error parsing line: {e}")
                continue

    # Sort by step
    sorted_steps = sorted(data.keys())
    
    print(f"{'Step':<10} | {'Total Time (s)':<15} | {'Tokens/s':<15} | {'Samples/s':<15} | {'Total Tokens':<15} | {'Batch Size':<10}")
    print("-" * 100)
    
    for step in sorted_steps:
        info = data[step]
        print(f"{step:<10} | {info['step_total_time']:<15.4f} | {info['tokens_per_sec']:<15.4f} | {info['samples_per_sec']:<15.4f} | {info['total_length_mean']:<15.4f} | {info['batch_size']:<10}")

    # Calculate averages ignoring the first few warmup steps if there are enough steps
    if len(sorted_steps) > 5:
        warmup = 5
        valid_steps = sorted_steps[warmup:]
        
        # Calculate totals across all valid steps
        total_time = sum(data[s]['step_total_time'] for s in valid_steps)
        total_samples = sum(data[s]['batch_size'] for s in valid_steps)
        # Total tokens = sum(mean_tokens_per_sample * batch_size) for each step
        total_tokens = sum(data[s]['total_length_mean'] * data[s]['batch_size'] for s in valid_steps)
        
        avg_time = total_time / len(valid_steps)
        # Weighted average of token length per sample
        avg_tokens_mean = total_tokens / total_samples
        
        # Calculate global throughput (Total Tokens / Total Time)
        global_tps = total_tokens / total_time
        global_sps = total_samples / total_time
        
        print("-" * 100)
        print(f"Average (skipping first {warmup} steps):")
        print(f"Time per step:    {avg_time:.4f} s")
        print(f"Tokens per step:  {avg_tokens_mean:.4f} (weighted mean per sample)")
        print(f"Throughput (TPS): {global_tps:.4f} tokens/s")
        print(f"Throughput (SPS): {global_sps:.4f} samples/s")

if __name__ == "__main__":
    if len(sys.argv) > 1:
        log_file = sys.argv[1]
    else:
        # Default path based on user query
        log_file = "/workspace/ROLL/output/8gpu_sync.log"
    
    if os.path.exists(log_file):
        analyze_log(log_file)
    else:
        print(f"File not found: {log_file}")

