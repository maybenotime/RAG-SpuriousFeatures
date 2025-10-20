#!/bin/bash

python ../evaluate_QA_task.py \
    --oracle_rerank_path /home/aiscuser/nfs/Quantify_Preference/results/contriever-msmarco_NQ_testset_Mistral-7B-Instruct-v0.3_baseprompt_reranked_results_top100.json \
    --model_id mistralai/Mistral-7B-Instruct-v0.3 \
    --retriever_or_oracle oracle \