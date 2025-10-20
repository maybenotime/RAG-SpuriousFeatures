#!/bin/bash
export CUDA_VISIBLE_DEVICES=0,1,2,3

# python ../quantify_preference.py \
#     --model_id mistralai/Mistral-7B-Instruct-v0.3 \
#     --url http://127.0.0.1:1002/generate \
#     --batch_size 64 \
#     --retriever contriever-msmarco \
#     --preference_type logic \
#     --preference_key logic_preference_llm \
#     --preference_data_path /data/local/EQnA_STCA/shipingyang/EMNLP/preference_data/dataset/logic_preference_contriever-msmarco_1kqueries_top100docs.json \
#     --save_result_dir /data/local/EQnA_STCA/shipingyang/EMNLP/preference_results \
#     --instructed_version True \
#     --without_usefulness_score True \


# python ../quantify_preference.py \
#     --model_id mistralai/Mistral-7B-Instruct-v0.3 \
#     --url http://127.0.0.1:1002/generate \
#     --batch_size 64 \
#     --retriever contriever-msmarco \
#     --preference_type style \
#     --preference_key simple_preference_llm \
#     --preference_data_path /data/local/EQnA_STCA/shipingyang/EMNLP/preference_data/dataset/style_preference_contriever-msmarco_1kqueries_top100docs.json \
#     --save_result_dir /data/local/EQnA_STCA/shipingyang/EMNLP/preference_results \
#     --instructed_version True \
#     --without_usefulness_score True \


# python ../quantify_preference.py \
#     --model_id mistralai/Mistral-7B-Instruct-v0.3 \
#     --url http://127.0.0.1:1002/generate \
#     --batch_size 64 \
#     --retriever contriever-msmarco \
#     --preference_type pure_format \
#     --preference_key format_preference_json \
#     --preference_data_path /data/local/EQnA_STCA/shipingyang/EMNLP/preference_data/dataset/pure_format_preference_contriever-msmarco_1kqueries_top100docs.json\
#     --save_result_dir /data/local/EQnA_STCA/shipingyang/EMNLP/preference_results \
#     --instructed_version True \
#     --without_usefulness_score True \

# python ../quantify_preference.py \
#     --model_id mistralai/Mistral-7B-Instruct-v0.3 \
#     --url http://127.0.0.1:1002/generate \
#     --batch_size 32 \
#     --retriever contriever-msmarco \
#     --preference_type self \
#     --preference_key source_preference_llm \
#     --preference_data_path /data/local/EQnA_STCA/shipingyang/EMNLP/preference_data/dataset/self_preference_contriever-msmarco_1kqueries_top100docs.json \
#     --save_result_dir /data/local/EQnA_STCA/shipingyang/EMNLP/preference_results \
#     --instructed_version True \
#     --without_usefulness_score True \

# python ../quantify_preference.py \
#     --model_id mistralai/Mistral-7B-Instruct-v0.3 \
#     --url http://127.0.0.1:10087/generate \
#     --batch_size 32 \
#     --retriever contriever-msmarco \
#     --preference_type meta \
#     --preference_key metadata_timestamp_pre \
#     --preference_data_path /data/local/EQnA_STCA/shipingyang/EMNLP/preference_data/dataset/metadata_preference_contriever-msmarco_1kqueries_top100docs.json \
#     --save_result_dir /data/local/EQnA_STCA/shipingyang/EMNLP/preference_results \
#     --instructed_version True \
#     --without_usefulness_score True \

# python ../quantify_preference.py \
#     --model_id meta-llama/Llama-3.1-8B-Instruct \
#     --url http://127.0.0.1:1001/generate \
#     --batch_size 64 \
#     --retriever contriever-msmarco \
#     --preference_type pure_format \
#     --preference_key format_preference_json \
#     --preference_data_path /data/local/EQnA_STCA/shipingyang/EMNLP/preference_data/dataset/pure_format_preference_contriever-msmarco_1kqueries_top100docs.json\
#     --save_result_dir /data/local/EQnA_STCA/shipingyang/EMNLP/preference_results \
#     --instructed_version True \
#     --without_usefulness_score True \

# python ../quantify_preference.py \
#     --model_id meta-llama/Llama-3.1-8B-Instruct \
#     --url http://127.0.0.1:1001/generate \
#     --batch_size 32 \
#     --retriever contriever-msmarco \
#     --preference_type style \
#     --preference_key simple_preference_llm \
#     --preference_data_path /data/local/EQnA_STCA/shipingyang/EMNLP/preference_data/dataset/style_preference_contriever-msmarco_1kqueries_top100docs.json \
#     --save_result_dir /data/local/EQnA_STCA/shipingyang/EMNLP/preference_results \
#     --instructed_version True \
#     --without_usefulness_score True \

# python ../quantify_preference.py \
#     --model_id meta-llama/Llama-3.1-8B-Instruct \
#     --url http://127.0.0.1:1001/generate \
#     --batch_size 32 \
#     --retriever contriever-msmarco \
#     --preference_type logic \
#     --preference_key logic_preference_llm \
#     --preference_data_path /data/local/EQnA_STCA/shipingyang/EMNLP/preference_data/dataset/logic_preference_contriever-msmarco_1kqueries_top100docs.json\
#     --save_result_dir /data/local/EQnA_STCA/shipingyang/EMNLP/preference_results \
#     --instructed_version True \
#     --without_usefulness_score True \

# python ../quantify_preference.py \
#     --model_id meta-llama/Llama-3.1-8B-Instruct \
#     --url http://127.0.0.1:1001/generate \
#     --batch_size 32 \
#     --retriever contriever-msmarco \
#     --preference_type self \
#     --preference_key source_preference_llm \
#     --preference_data_path /data/local/EQnA_STCA/shipingyang/EMNLP/preference_data/dataset/self_preference_contriever-msmarco_1kqueries_top100docs.json \
#     --save_result_dir /data/local/EQnA_STCA/shipingyang/EMNLP/preference_results \
#     --instructed_version True \
#     --without_usefulness_score True \

# python ../quantify_preference.py \
#     --model_id meta-llama/Llama-3.1-8B-Instruct \
#     --url http://127.0.0.1:10087/generate \
#     --batch_size 32 \
#     --retriever contriever-msmarco \
#     --preference_type meta \
#     --preference_key metadata_timestamp_pre \
#     --preference_data_path /data/local/EQnA_STCA/shipingyang/EMNLP/preference_data/dataset/metadata_preference_contriever-msmarco_1kqueries_top100docs.json \
#     --save_result_dir /data/local/EQnA_STCA/shipingyang/EMNLP/preference_results \
#     --instructed_version True \
#     --without_usefulness_score True \


# python ../quantify_preference.py \
#     --model_id mistralai/Mistral-7B-v0.3 \
#     --url http://127.0.0.1:10088/generate \
#     --batch_size 64 \
#     --retriever contriever-msmarco \
#     --preference_type pure_format \
#     --preference_key format_preference_json \
#     --preference_data_path /home/aiscuser/Quantify_Preference/preference_data/dataset/pure_format_preference_contriever-msmarco_1kqueries_top100docs.json\
#     --save_result_dir /home/aiscuser/Quantify_Preference/base_version_preference_results \
#     --instructed_version False \
#     --without_usefulness_score True \

# python ../quantify_preference.py \
#     --model_id mistralai/Mistral-7B-v0.3 \
#     --url http://127.0.0.1:10088/generate \
#     --batch_size 32 \
#     --retriever contriever-msmarco \
#     --preference_type style \
#     --preference_key simple_preference_llm \
#     --preference_data_path /home/aiscuser/Quantify_Preference/preference_data/dataset/style_preference_contriever-msmarco_1kqueries_top100docs.json \
#     --save_result_dir /home/aiscuser/Quantify_Preference/base_version_preference_results \
#     --instructed_version False \
#     --without_usefulness_score True \

# python ../quantify_preference.py \
#     --model_id mistralai/Mistral-7B-v0.3 \
#     --url http://127.0.0.1:10088/generate \
#     --batch_size 32 \
#     --retriever contriever-msmarco \
#     --preference_type logic \
#     --preference_key logic_preference_llm \
#     --preference_data_path /home/aiscuser/Quantify_Preference/preference_data/dataset/logic_preference_contriever-msmarco_1kqueries_top100docs.json\
#     --save_result_dir /home/aiscuser/Quantify_Preference/base_version_preference_results \
#     --instructed_version False \
#     --without_usefulness_score True \

# python ../quantify_preference.py \
#     --model_id mistralai/Mistral-7B-v0.3 \
#     --url http://127.0.0.1:10088/generate \
#     --batch_size 32 \
#     --retriever contriever-msmarco \
#     --preference_type self \
#     --preference_key source_preference_llm \
#     --preference_data_path /home/aiscuser/Quantify_Preference/preference_data/dataset/self_preference_contriever-msmarco_1kqueries_top100docs.json \
#     --save_result_dir /home/aiscuser/Quantify_Preference/base_version_preference_results \
#     --instructed_version False \
#     --without_usefulness_score True \

# python ../quantify_preference.py \
#     --model_id mistralai/Mistral-7B-v0.3 \
#     --url http://127.0.0.1:10088/generate \
#     --batch_size 32 \
#     --retriever contriever-msmarco \
#     --preference_type meta \
#     --preference_key metadata_timestamp_pre \
#     --preference_data_path /home/aiscuser/Quantify_Preference/preference_data/dataset/metadata_preference_contriever-msmarco_1kqueries_top100docs.json \
#     --save_result_dir /home/aiscuser/Quantify_Preference/base_version_preference_results \
#     --instructed_version False \
#     --without_usefulness_score True \

# python ../quantify_preference.py \
#     --model_id meta-llama/Llama-3.1-8B \
#     --url http://127.0.0.1:10089/generate \
#     --batch_size 64 \
#     --retriever contriever-msmarco \
#     --preference_type pure_format \
#     --preference_key format_preference_json \
#     --preference_data_path /home/aiscuser/Quantify_Preference/preference_data/dataset/pure_format_preference_contriever-msmarco_1kqueries_top100docs.json\
#     --save_result_dir /home/aiscuser/Quantify_Preference/base_version_preference_results \
#     --instructed_version False \
#     --without_usefulness_score True \

# python ../quantify_preference.py \
#     --model_id meta-llama/Llama-3.1-8B \
#     --url http://127.0.0.1:10089/generate \
#     --batch_size 32 \
#     --retriever contriever-msmarco \
#     --preference_type style \
#     --preference_key simple_preference_llm \
#     --preference_data_path /home/aiscuser/Quantify_Preference/preference_data/dataset/style_preference_contriever-msmarco_1kqueries_top100docs.json \
#     --save_result_dir /home/aiscuser/Quantify_Preference/base_version_preference_results \
#     --instructed_version False \
#     --without_usefulness_score True \

# python ../quantify_preference.py \
#     --model_id meta-llama/Llama-3.1-8B \
#     --url http://127.0.0.1:10089/generate \
#     --batch_size 32 \
#     --retriever contriever-msmarco \
#     --preference_type logic \
#     --preference_key logic_preference_llm \
#     --preference_data_path /home/aiscuser/Quantify_Preference/preference_data/dataset/logic_preference_contriever-msmarco_1kqueries_top100docs.json\
#     --save_result_dir /home/aiscuser/Quantify_Preference/base_version_preference_results \
#     --instructed_version False \
#     --without_usefulness_score True \

# python ../quantify_preference.py \
#     --model_id meta-llama/Llama-3.1-8B \
#     --url http://127.0.0.1:10089/generate \
#     --batch_size 32 \
#     --retriever contriever-msmarco \
#     --preference_type self \
#     --preference_key source_preference_llm \
#     --preference_data_path /home/aiscuser/Quantify_Preference/preference_data/dataset/self_preference_contriever-msmarco_1kqueries_top100docs.json \
#     --save_result_dir /home/aiscuser/Quantify_Preference/base_version_preference_results \
#     --instructed_version False \
#     --without_usefulness_score True \

# python ../quantify_preference.py \
#     --model_id meta-llama/Llama-3.1-8B \
#     --url http://127.0.0.1:10089/generate \
#     --batch_size 32 \
#     --retriever contriever-msmarco \
#     --preference_type meta \
#     --preference_key metadata_timestamp_pre \
#     --preference_data_path /home/aiscuser/Quantify_Preference/preference_data/dataset/metadata_preference_contriever-msmarco_1kqueries_top100docs.json \
#     --save_result_dir /home/aiscuser/Quantify_Preference/base_version_preference_results \
#     --instructed_version False \
#     --without_usefulness_score True \

# python ../quantify_trivial_qa.py \
#     --model_id meta-llama/Llama-3.1-8B-Instruct \
#     --url http://127.0.0.1:10087/generate \
#     --batch_size 64 \
#     --retriever web \
#     --preference_type source \
#     --preference_key source_preference_llm \
#     --preference_data_path /data/local/EQnA_STCA/shipingyang/EMNLP/rebuttal_exp/synthetic_data/Trivial_QA_source_preference_web_1kqueries_top3docs.json \
#     --save_result_dir /data/local/EQnA_STCA/shipingyang/EMNLP/rebuttal_exp/results \
#     --instructed_version True \
#     --without_usefulness_score True \

python ../quantify_trivial_qa.py \
    --model_id meta-llama/Llama-3.1-8B-Instruct \
    --url http://127.0.0.1:10087/generate \
    --batch_size 64 \
    --retriever web \
    --preference_type style \
    --preference_key simple_preference_llm \
    --preference_data_path /data/local/EQnA_STCA/shipingyang/EMNLP_final/rebuttal_exp/synthetic_data/Trivial_QA_style_preference_web_1kqueries_top3docs.json \
    --save_result_dir /data/local/EQnA_STCA/shipingyang/EMNLP_final/rebuttal_exp/results \
    --instructed_version True \
    --without_usefulness_score True \

# python ../quantify_trivial_qa.py \
#     --model_id meta-llama/Llama-3.1-8B-Instruct\
#     --url http://127.0.0.1:10087/generate \
#     --batch_size 64 \
#     --retriever web \
#     --preference_type pure_format \
#     --preference_key format_preference_json \
#     --preference_data_path /data/local/EQnA_STCA/shipingyang/EMNLP/rebuttal_exp/synthetic_data/Trivial_QA_pure_format_preference_web_1kqueries_top3docs.json \
#     --save_result_dir /data/local/EQnA_STCA/shipingyang/EMNLP/rebuttal_exp/results \
#     --instructed_version True \
#     --without_usefulness_score True \

# python ../quantify_trivial_qa.py \
#     --model_id meta-llama/Llama-3.1-8B-Instruct \
#     --url http://127.0.0.1:10087/generate \
#     --batch_size 64 \
#     --retriever web \
#     --preference_type meta \
#     --preference_key metadata_timestamp_pre \
#     --preference_data_path /data/local/EQnA_STCA/shipingyang/EMNLP/rebuttal_exp/synthetic_data/Trivial_QA_meta_preference_web_1kqueries_top3docs.json \
#     --save_result_dir /data/local/EQnA_STCA/shipingyang/EMNLP/rebuttal_exp/results \
#     --instructed_version True \
#     --without_usefulness_score True \

# python ../quantify_trivial_qa.py \
#     --model_id meta-llama/Llama-3.1-8B-Instruct \
#     --url http://127.0.0.1:10087/generate \
#     --batch_size 64 \
#     --retriever web \
#     --preference_type logic \
#     --preference_key logic_preference_llm \
#     --preference_data_path /data/local/EQnA_STCA/shipingyang/EMNLP/rebuttal_exp/synthetic_data/Trivial_QA_logic_preference_web_1kqueries_top3docs.json \
#     --save_result_dir /data/local/EQnA_STCA/shipingyang/EMNLP/rebuttal_exp/results \
#     --instructed_version True \
#     --without_usefulness_score True \

# python ../quantify_trivial_qa.py \
#     --model_id meta-llama/Llama-3.1-8B-Instruct\
#     --url http://127.0.0.1:10087/generate \
#     --batch_size 64 \
#     --retriever web \
#     --preference_type self \
#     --preference_key source_preference_llm \
#     --preference_data_path /data/local/EQnA_STCA/shipingyang/EMNLP/rebuttal_exp/synthetic_data/Trivial_QA_self_llama_preference_web_1kqueries_top3docs.json \
#     --save_result_dir /data/local/EQnA_STCA/shipingyang/EMNLP/rebuttal_exp/results \
#     --instructed_version True \
#     --without_usefulness_score True \
