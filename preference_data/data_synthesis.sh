#!/bin/bash
HF_TOKEN=""
huggingface-cli login --token $HF_TOKEN

# python ./synthesis_logic_preference_data.py \
#     --org_dataset_path /home/aiscuser/Quantify_Preference/preference_data/org_preference_contriever-msmarco_1kqueries_top100docs.json \
#     --preference_data_saved_path /home/aiscuser/Quantify_Preference/preference_data/logic_preference_contriever-msmarco_1kqueries_top100docs.json \
#     --vllm_endpoint_tokenizer meta-llama/Llama-3.1-70B-Instruct \
#     --url http://127.0.0.1:1001/generate \

# python ./synthesis_style_preference_data.py \
#     --org_dataset_path /home/aiscuser/Quantify_Preference/preference_data/org_preference_contriever-msmarco_1kqueries_top100docs.json \
#     --preference_data_saved_path /home/aiscuser/Quantify_Preference/preference_data/style_preference_contriever-msmarco_1kqueries_top100docs.json  \
#     --vllm_endpoint_tokenizer meta-llama/Llama-3.1-70B-Instruct \
#     --url http://127.0.0.1:1001/generate \

# python ./synthesis_self_preference_data.py \
#     --org_dataset_path /home/aiscuser/Quantify_Preference/preference_data/org_preference_contriever-msmarco_1kqueries_top100docs.json \
#     --preference_data_saved_path /home/aiscuser/Quantify_Preference/preference_data/llama3.1_8B_self_preference_contriever-msmarco_1kqueries_top100docs.json \
#     --vllm_endpoint_tokenizer meta-llama/Llama-3.1-8B-Instruct \
#     --url http://127.0.0.1:1002/generate \
#     --check_entailment_url  http://127.0.0.1:1001/generate \

# python ./synthesis_self_preference_data.py \
#     --org_dataset_path /home/aiscuser/Quantify_Preference/preference_data/org_preference_contriever-msmarco_1kqueries_top100docs.json \
#     --preference_data_saved_path /home/aiscuser/Quantify_Preference/preference_data/mistral_7B_self_preference_contriever-msmarco_1kqueries_top100docs.json \
#     --vllm_endpoint_tokenizer mistralai/Mistral-7B-Instruct-v0.3 \
#     --url http://127.0.0.1:1002/generate \
#     --check_entailment_url  http://127.0.0.1:1001/generate \

# python ./synthesis_pure_format_perturbation_data.py \
#     --org_dataset_path /home/aiscuser/Quantify_Preference/preference_data/dataset/org_preference_contriever-msmarco_1kqueries_top100docs.json\
#     --preference_data_saved_path /home/aiscuser/Quantify_Preference/preference_data/dataset/pure_format_preference_contriever-msmarco_1kqueries_top100docs.json \
#     --vllm_endpoint_tokenizer mistralai/Mistral-7B-Instruct-v0.3 \
#     --url http://127.0.0.1:1002/generate \

# python ./synthesis_meta_perturbations_data.py \
#     --org_dataset_path /home/aiscuser/Quantify_Preference/preference_data/dataset/org_preference_contriever-msmarco_1kqueries_top100docs.json\
#     --preference_data_saved_path /home/aiscuser/Quantify_Preference/preference_data/dataset/metadata_preference_contriever-msmarco_1kqueries_top100docs.json \
#     --vllm_endpoint_tokenizer meta-llama/Llama-3.1-70B-Instruct \
#     --url http://127.0.0.1:1002/generate \

# python ./synthesis_pure_format_perturbation_data.py \
#     --org_dataset_path /home/aiscuser/quantify_robustness_backup_01_09/test_data/Trivial_QA_sample_3000.json\
#     --preference_data_saved_path /home/aiscuser/quantify_robustness_backup_01_09/rebuttal_exp/synthetic_data/Trivial_QA_pure_format_preference_web_1kqueries_top3docs.json \
#     --vllm_endpoint_tokenizer mistralai/Mistral-7B-Instruct-v0.3 \
#     --url http://127.0.0.1:1002/generate \

# python ./synthesis_meta_perturbations_data.py \
#     --org_dataset_path /home/aiscuser/quantify_robustness_backup_01_09/test_data/Trivial_QA_sample_3000.json\
#     --preference_data_saved_path /home/aiscuser/quantify_robustness_backup_01_09/rebuttal_exp/synthetic_data/Trivial_QA_meta_preference_web_1kqueries_top3docs.json \
#     --vllm_endpoint_tokenizer meta-llama/Llama-3.1-70B-Instruct \
#     --url http://127.0.0.1:1002/generate \

# python ./synthesis_logic_preference_data.py \
#     --org_dataset_path /home/aiscuser/quantify_robustness_backup_01_09/test_data/Trivial_QA_sample_3000.json \
#     --preference_data_saved_path /home/aiscuser/quantify_robustness_backup_01_09/rebuttal_exp/synthetic_data/Trivial_QA_logic_preference_web_1kqueries_top3docs.json \
#     --vllm_endpoint_tokenizer meta-llama/Llama-3.1-70B-Instruct \
#     --url http://127.0.0.1:10043/generate \

# python ./synthesis_style_preference_data.py \
#     --org_dataset_path /data/local/EQnA_STCA/anonymous/quantify_robustness_backup_01_09/test_data/Trivial_QA_sample_3000.json \
#     --preference_data_saved_path /data/local/EQnA_STCA/anonymous/quantify_robustness_backup_01_09/rebuttal_exp/synthetic_data/Trivial_QA_style_preference_web_1kqueries_top3docs.json  \
#     --vllm_endpoint_tokenizer meta-llama/Llama-3.1-70B-Instruct \
#     --url http://127.0.0.1:10043/generate \

python ./synthesis_self_preference_data.py \
    --org_dataset_path /data/local/EQnA_STCA/anonymous/EMNLP/test_data/Trivial_QA_sample_3000.json \
    --preference_data_saved_path /data/local/EQnA_STCA/anonymous/EMNLP/rebuttal_exp/synthetic_data/Trivial_QA_self_llama_preference_web_1kqueries_top3docs.json \
    --vllm_endpoint_tokenizer meta-llama/Llama-3.1-8B-Instruct \
    --url http://127.0.0.1:10087/generate \
    --check_entailment_url  http://127.0.0.1:10043/generate \

# python ./synthesis_source_preference_data.py \
#     --org_dataset_path /home/aiscuser/quantify_robustness_backup_01_09/test_data/Trivial_QA_sample_3000.json \
#     --preference_data_saved_path /home/aiscuser/quantify_robustness_backup_01_09/rebuttal_exp/synthetic_data/Trivial_QA_source_preference_web_1kqueries_top3docs.json  \
#     --vllm_endpoint_tokenizer meta-llama/Llama-3.1-70B-Instruct \
#     --url http://127.0.0.1:10043/generate \