#!/bin/bash

HF_TOKEN=""
huggingface-cli login --token $HF_TOKEN

MODEL_PATH=meta-llama/Llama-3.1-8B-Instruct 
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \

llamafactory-cli train \
    --model_name_or_path ${MODEL_PATH} \
    --ref_model ${MODEL_PATH}\  --trust_remote_code \
    --stage dpo \   --do_train \
    --pref_beta 0.1 \
    --pref_loss sigmoid \   --deepspeed /home/aiscuser/EMNLP_final/SFT/LLaMA-Factory/examples/deepspeed/ds_z3_config.json \
    --finetuning_type full \
    --dataset_dir /home/aiscuser/EMNLP_final/SFT/dataset \
    --dataset sure_dpo \         --template llama3 \         --cutoff_len 8192 \
    --overwrite_cache \
    --preprocessing_num_workers 16 \
    --dataloader_num_workers 4 \
    --output_dir /home/aiscuser/EMNLP_final/SFT/saves/llama3.1-8b-it/full/dpo \
    --logging_steps 10 \
    --save_strategy epoch \
    --save_total_limit 3 \
    --plot_loss \
    --overwrite_output_dir \
    --save_only_model false \
    --report_to none \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 2 \
    --learning_rate 5e-6 \             --num_train_epochs 50.0 \
    --lr_scheduler_type cosine \
    --warmup_ratio 0.1 \
    --bf16 \
    --ddp_timeout 180000000
