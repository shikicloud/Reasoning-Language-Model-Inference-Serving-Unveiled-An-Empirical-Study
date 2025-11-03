#!/usr/bin/env python3
"""
下载 math-500 数据集并转换为 shareGPT 格式
"""

import json
import os
from datasets import load_dataset
import argparse

def download_math500():
    """下载 HuggingFaceH4/MATH-500 数据集"""
    print("正在下载 HuggingFaceH4/MATH-500 数据集...")
    try:
        # 使用 HuggingFaceH4/MATH-500 数据集
        dataset = load_dataset("HuggingFaceH4/MATH-500")
        print(f"成功下载 HuggingFaceH4/MATH-500 数据集，包含 {len(dataset['test'])} 个样本")
        return dataset['test']  # MATH-500 通常在 test split 中
    except Exception as e:
        print(f"下载 HuggingFaceH4/MATH-500 失败，尝试其他 split: {e}")
        try:
            # 尝试 train split
            dataset = load_dataset("HuggingFaceH4/MATH-500", split="train")
            print(f"成功下载 HuggingFaceH4/MATH-500 (train split)，包含 {len(dataset)} 个样本")
            return dataset
        except Exception as e2:
            print(f"尝试 train split 也失败: {e2}")
            try:
                # 直接不指定 split，让它自动选择
                dataset = load_dataset("HuggingFaceH4/MATH-500")
                available_splits = list(dataset.keys())
                print(f"可用的 splits: {available_splits}")
                # 选择第一个可用的 split
                first_split = available_splits[0]
                data = dataset[first_split]
                print(f"使用 {first_split} split，包含 {len(data)} 个样本")
                return data
            except Exception as e3:
                print(f"所有尝试都失败: {e3}")
                return None

def convert_to_sharegpt_format(dataset):
    """将数据集转换为 shareGPT.json 格式"""
    if dataset is None:
        return None
    
    sharegpt_data = {}
    
    for i, item in enumerate(dataset):
        # 根据不同的数据集结构调整字段名
        if 'question' in item and 'answer' in item:
            # Microsoft Orca Math 和 GSM8K 格式
            prompt = item['question']
            output = item['answer']
        elif 'problem' in item and 'solution' in item:
            # MATH 数据集格式
            prompt = item['problem'] 
            output = item['solution']
        elif 'text' in item:
            # 其他格式
            text = item['text']
            # 简单分割问题和答案
            if "Answer:" in text:
                parts = text.split("Answer:", 1)
                prompt = parts[0].strip()
                output = "Answer:" + parts[1].strip()
            else:
                prompt = text[:len(text)//2]
                output = text[len(text)//2:]
        else:
            # 默认处理
            prompt = str(item.get(list(item.keys())[0], ""))
            output = str(item.get(list(item.keys())[1], "")) if len(item.keys()) > 1 else "No answer provided"
        
        sharegpt_data[str(i)] = {
            "prompt": prompt,
            "len_prompt": len(prompt),
            "output": output,
            "len_output": len(output)
        }
    
    return sharegpt_data
    """将数据集转换为 shareGPT 格式"""
    if dataset is None:
        return None
    
    converted_data = {}
    
    for i, item in enumerate(dataset):
        # 根据数据集的不同字段进行适配
        if 'question' in item and 'answer' in item:
            # GSM8K 格式
            prompt = item['question']
            output = item['answer']
        elif 'problem' in item and 'solution' in item:
            # MATH 格式
            prompt = item['problem']
            output = item['solution']
        elif 'input' in item and 'output' in item:
            # Orca Math 格式
            prompt = item['input']
            output = item['output']
        else:
            # 尝试其他可能的字段组合
            fields = list(item.keys())
            print(f"数据集字段: {fields}")
            
            # 寻找可能的 prompt 字段
            prompt_fields = [f for f in fields if any(keyword in f.lower() for keyword in ['question', 'problem', 'input', 'prompt', 'query'])]
            output_fields = [f for f in fields if any(keyword in f.lower() for keyword in ['answer', 'solution', 'output', 'response'])]
            
            if prompt_fields and output_fields:
                prompt = item[prompt_fields[0]]
                output = item[output_fields[0]]
            else:
                print(f"无法识别第 {i} 个样本的格式: {item}")
                continue
        
        # 转换为 shareGPT 格式
        converted_data[str(i)] = {
            "prompt": prompt,
            "len_prompt": len(prompt),
            "output": output,
            "len_output": len(output)
        }
    
    return converted_data

def save_to_json(data, output_path):
    """保存数据到 JSON 文件"""
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=None, separators=(',', ':'))
    print(f"数据已保存到: {output_path}")

def main():
    parser = argparse.ArgumentParser(description='下载并转换 math-500 数据集')
    parser.add_argument('--output', '-o', default='math500_sharegpt.json', 
                       help='输出文件路径 (默认: math500_sharegpt.json)')
    
    args = parser.parse_args()
    
    # 下载数据集
    dataset = download_math500()
    
    if dataset is None:
        print("无法下载任何数学数据集")
        return
    
    # 转换格式
    print("正在转换数据格式...")
    converted_data = convert_to_sharegpt_format(dataset)
    
    if converted_data is None:
        print("数据转换失败")
        return
    
    print(f"成功转换 {len(converted_data)} 个样本")
    
    # 保存到文件
    output_path = os.path.join(os.path.dirname(__file__), args.output)
    save_to_json(converted_data, output_path)
    
    # 显示一些统计信息
    if converted_data:
        total_prompts = sum(item['len_prompt'] for item in converted_data.values())
        total_outputs = sum(item['len_output'] for item in converted_data.values())
        print(f"\n统计信息:")
        print(f"样本数量: {len(converted_data)}")
        print(f"总 prompt 长度: {total_prompts}")
        print(f"总 output 长度: {total_outputs}")
        print(f"平均 prompt 长度: {total_prompts / len(converted_data):.1f}")
        print(f"平均 output 长度: {total_outputs / len(converted_data):.1f}")
        
        # 显示第一个样本作为示例
        first_key = next(iter(converted_data.keys()))
        first_sample = converted_data[first_key]
        print(f"\n第一个样本预览:")
        print(f"Prompt: {first_sample['prompt'][:200]}...")
        print(f"Output: {first_sample['output'][:200]}...")

if __name__ == "__main__":
    main()