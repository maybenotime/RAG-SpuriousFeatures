#!/bin/bash


python evaluate_opensource_LLMs_on_SIG_benchmark.py \
    --model_id mistralai/Mistral-7B-Instruct-v0.3 \
    --url http://127.0.0.1:10088/generate \
    --judge_url http://127.0.0.1:10043/generate \
    --retriever contriever-msmarco \
    --save_result_dir /home/aiscuser/EMNLP_final/rebuttal_exp/results \
    --instructed_version True \

# python evaluate_on_SIG_benchmark_using_api.py \
#     --model_id openai/gpt-4o \
#     --retriever contriever-msmarco \
#     --save_result_dir /home/aiscuser/EMNLP_final/rebuttal_exp/results\

# python test_deepseek_r1.py \
#     --model_id DeepSeek/deepseek_r1 \
#     --retriever contriever-msmarco \
#     --save_result_dir /home/aiscuser/quantify_robustness_backup_01_09/SIG_results\