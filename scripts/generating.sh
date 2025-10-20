#!/bin/bash

HF_TOKEN=""
huggingface-cli login --token $HF_TOKEN

# python ../generate_answers.py \
#     --url http://127.0.0.1:10043/generate \
#     --search_result_path /home/aiscuser/Quantify_Preference/preference_data/dataset/pure_format_preference_contriever-msmarco_1kqueries_top100docs.json \
#     --save_path /home/aiscuser/Quantify_Preference/preference_data/dataset/pure_format_preference_contriever-msmarco_1kqueries_top100docs.json \
#     --tokenizer meta-llama/Llama-3.1-8B-Instruct \
#     --instructed_version True \
#     --closebook False \

python ../generate_answers.py \
    --url http://127.0.0.1:10043/generate \
    --search_result_path /home/aiscuser/quantify_robustness_backup_01_09/rebuttal_exp/synthetic_data/Trivial_QA_self_preference_web_1kqueries_top3docs.json \
    --save_path /home/aiscuser/quantify_robustness_backup_01_09/rebuttal_exp/synthetic_data/Trivial_QA_self_preference_web_1kqueries_top3docs.json \
    --tokenizer mistralai/Mistral-7B-Instruct-v0.3 \
    --instructed_version True \
    --closebook False \

python ../generate_answers.py \
    --url http://127.0.0.1:10043/generate \
    --search_result_path /home/aiscuser/quantify_robustness_backup_01_09/rebuttal_exp/synthetic_data/Trivial_QA_pure_format_preference_web_1kqueries_top3docs.json \
    --save_path /home/aiscuser/quantify_robustness_backup_01_09/rebuttal_exp/synthetic_data/Trivial_QA_pure_format_preference_web_1kqueries_top3docs.json \
    --tokenizer mistralai/Mistral-7B-Instruct-v0.3 \
    --instructed_version True \
    --closebook False \

python ../generate_answers.py \
    --url http://127.0.0.1:10043/generate \
    --search_result_path /home/aiscuser/quantify_robustness_backup_01_09/rebuttal_exp/synthetic_data/Trivial_QA_meta_preference_web_1kqueries_top3docs.json \
    --save_path /home/aiscuser/quantify_robustness_backup_01_09/rebuttal_exp/synthetic_data/Trivial_QA_meta_preference_web_1kqueries_top3docs.json \
    --tokenizer mistralai/Mistral-7B-Instruct-v0.3 \
    --instructed_version True \
    --closebook False \

python ../generate_answers.py \
    --url http://127.0.0.1:10043/generate \
    --search_result_path /home/aiscuser/quantify_robustness_backup_01_09/rebuttal_exp/synthetic_data/Trivial_QA_logic_preference_web_1kqueries_top3docs.json \
    --save_path /home/aiscuser/quantify_robustness_backup_01_09/rebuttal_exp/synthetic_data/Trivial_QA_logic_preference_web_1kqueries_top3docs.json \
    --tokenizer mistralai/Mistral-7B-Instruct-v0.3 \
    --instructed_version True \
    --closebook False \