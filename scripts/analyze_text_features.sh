#!/bin/bash

# cd ..

HF_TOKEN=""
huggingface-cli login --token $HF_TOKEN

export CUDA_VISIBLE_DEVICES=0

python ../analyze_oracle_reranking_results.py  \
    --oracle_rerank_path /home/aiscuser/nfs/Quantify_Preference/results/contriever-msmarco_NQ_testset_Mistral-7B-Instruct-v0.3_chatprompt_reranked_results_top100.json \
    --features_saved_path /home/aiscuser/nfs/Quantify_Preference/features/contriever-msmarco_NQ_testset_Mistral-7B-Instruct-v0.3_chatprompt_random.json \
    --prefer_select_strategy random \
    --picture_saved_path /home/aiscuser/nfs/Quantify_Preference/pictures/contriever-msmarco_NQ_testset_Mistral-7B-Instruct-v0.3_chatprompt_random.jpg \
    --model_id mistralai/Mistral-7B-Instruct-v0.3 \