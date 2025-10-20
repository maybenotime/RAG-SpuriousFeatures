#!/bin/bash

HF_TOKEN=""
huggingface-cli login --token $HF_TOKEN

export CUDA_VISIBLE_DEVICES=0


python ../rerank_with_oracle.py \
    --saved_path ~/Quantify_Preference/retrieved_results/contriever_IP_NQ_testset_search_results_top100_closebook_and_openbook_answers.json \
    --oracle_rerank_path ~/Quantify_Preference/reranked_results/contriever_NQ_testset_Llama-3.1-8B-Instruct_baseprompt_reranked_results_top100.json \
    --model_id meta-llama/Llama-3.1-8B-Instruct\
    --instructed_version False \
    --batch_size 32 \
