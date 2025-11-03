#!/bin/bash 

python profile_vllm_server.py --port=8002 --temperature=0.6 --qps 32 --data_path=preprocess_data/shareGPT.json --stream --surplus_prompts_num=2000 --use_burstgpt --prompt_num=2000 --scale=30 --burstgpt_path=../data/BurstGPT_1.csv --max_num_seqs=1024
