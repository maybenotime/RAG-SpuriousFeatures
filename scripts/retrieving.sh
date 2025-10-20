#!/bin/bash

# cd ..

python ../retrieve.py \
    --corpus_path ~/cosmos/data/corpus/wiki_dump2018_nq_open.jsonl \
    --faiss_dir ~/cosmos/data/faiss/wiki_dump_2018_nq_open/contriever-msmarco_rerun \
    --use_index_on_gpu False  \
    --gpu_ids 0 1 \
    --vector_size 768 \
    --encoder_id facebook/contriever-msmarco \
    --encoder_device_id 2 \
    --max_length_encoder 512 \
    --top_docs 100 \
    --output_dir ~/nfs/Quantify_Preference/results \
    --prefix_name contriever-msmarco_rerun \
    --batchsize 512 \
    --query_batchsize 64 \
    