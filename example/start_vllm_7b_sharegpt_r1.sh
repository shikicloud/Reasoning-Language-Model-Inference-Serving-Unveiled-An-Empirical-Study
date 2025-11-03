#!/bin/bash 

export CUDA_VISIBLE_DEVICES=1,2,3,4

python -m vllm.entrypoints.openai.api_server --port 8002 --model deepseek-ai/DeepSeek-R1-Distill-Qwen-7B --gpu-memory-utilization 0.7

