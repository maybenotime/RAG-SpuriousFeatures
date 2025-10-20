#!/bin/bash

# cd ..
export CUDA_VISIBLE_DEVICES=0

python ../compute_corpus_embeddings.py  \
    --corpus_path ~/cosmos/corpus/wiki_dump2018_nq_open.jsonl \
    --encoder_id BAAI/bge-large-en-v1.5 \
    --max_length_encoder 512 \
    --output_dir ~/cosmos/embeddings/wiki_dump_2018_nq_open/bge-large-en-v1.5_A100\
    --prefix_name bge-large-en-v1.5 \
    --batch_size 1024 \
    --save_every 2000 \