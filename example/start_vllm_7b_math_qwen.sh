#!/bin/bash 

export CUDA_VISIBLE_DEVICES=1

python -m vllm.entrypoints.openai.api_server --port 8002 --model Qwen/Qwen2.5-Math-7B --gpu-memory-utilization 0.7

