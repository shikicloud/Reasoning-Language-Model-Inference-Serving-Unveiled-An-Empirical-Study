#!/bin/bash 

export CUDA_VISIBLE_DEVICES=1,2,3,4

python -m vllm.entrypoints.openai.api_server --port 8002 --model Qwen/Qwen2.5-32B --tensor-parallel-size 4 --gpu-memory-utilization 0.7

