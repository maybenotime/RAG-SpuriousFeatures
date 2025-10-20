#!/bin/bash

# Leave --percentages_for_index_splitting empty to create only one index with all embeddings
# --percentages_for_index_splitting 60 means that two indices will be created, one with 60% of the embeddings and another with 40%

python ../index_embeddings.py \
    --corpus_size 21035236 \
    --vector_sz 768 \
    --idx_type IP \
    --faiss_dir ~/cosmos/data/faiss/wiki_dump_2018_nq_open/contriever \
    --output_dir ~/cosmos/data/embeddings/wiki_dump_2018_nq_open/contriever \
    --prefix_name contriever \
    --batch_size 512 \
    --save_every 2000