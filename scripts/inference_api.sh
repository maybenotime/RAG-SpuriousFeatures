#!/bin/bash

HF_TOKEN=""
huggingface-cli login --token $HF_TOKEN

export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
# export VLLM_USE_TRITON_FLASH_ATTN=0
# export TOKENIZERS_PARALLELISM=false
export VLLM_WORKER_MULTIPROC_METHOD=spawn
# export VLLM_LOGGING_LEVEL=DEBUG
# export CUDA_LAUNCH_BLOCKING=1
# export VLLM_TRACE_FUNCTION=1


python ../vllm_inference.py \
    --model_id meta-llama/Llama-3.1-70B-Instruct \
    --tensor_parallel_size 8 \
    --port 10043 \