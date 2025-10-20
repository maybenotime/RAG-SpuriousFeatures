import os 
import pickle
import argparse
import warnings
from typing import List, Tuple

import numpy as np
import pandas as pd

import torch
from transformers import AutoTokenizer, AutoConfig

from index import Indexer
from retriever import Encoder, Retriever
from utils import *


os.environ["TOKENIZERS_PARALLELISM"] = "false"
device = torch.device(f"cuda:1" if torch.cuda.is_available() else "cpu")
warnings.filterwarnings('ignore')
SEED=42




def load_queries(data_path) -> Tuple[List[str], List[Dict[str, any]]]:
    """Load queries from dataset"""

    df = pd.read_json(data_path)
    pure_queries = df['query'].tolist() if 'query' in df.columns else df['question'].tolist()
    query_dicts = df.to_dict(orient='records')
    
    return pure_queries,query_dicts


def initialize_index(faiss_dir: str, use_index_on_gpu: bool, gpu_ids: List[int], index_type: str, vector_size: int) -> Indexer:
    """Initialize and deserialize FAISS index."""
    gpu_ids = [id for id in gpu_ids]

    if use_index_on_gpu:                #分别load在多个gpu上，并合并成一个逻辑index
        index = Indexer(vector_size, index_type)
        index.deserialize_from(
            dir_path = faiss_dir,
            gpu_ids = gpu_ids, 
        )

    else: # CPU
        index = Indexer(vector_size, index_type)
        index.deserialize_from(faiss_dir)
        
    return index


def initialize_retriever(encoder_id: str, max_length_encoder:int, normalize_embeddings: bool, lower_case: bool, do_normalize_text: bool, device: int = 1) -> Retriever:
    """Initialize the encoder and retriever."""
    config = AutoConfig.from_pretrained(encoder_id)
    device = f"cuda:{device}"
    encoder = Encoder(config).eval()
    tokenizer = AutoTokenizer.from_pretrained(encoder_id)
    retriever = Retriever(
        device=device, 
        tokenizer=tokenizer, 
        query_encoder=encoder, 
        max_length=max_length_encoder,
        norm_query_emb=normalize_embeddings,
        lower_case=lower_case,
        do_normalize_text=do_normalize_text
    )

    return retriever



def embedding_queries(retriever: Retriever, queries: List[str], batch_size: int) -> np.ndarray:
    """Encode queries using the retriever."""
    return retriever.encode_queries(queries, batch_size=batch_size).numpy()


def search_grounding_data(use_index_on_gpu: bool, index:Indexer, query_embeddings: np.ndarray, topn: int, query_batchsize: int) -> List[Tuple[List[str], List[float]]]:
    """Search documents using the index."""
    if use_index_on_gpu:
        search_results = index.search_knn(query_embeddings, top_docs=topn, index_batch_size=query_batchsize)
    else:
        search_results = index.search_knn(query_embeddings, top_docs=topn, index_batch_size=query_batchsize)
    
    return search_results

def combine_search_results_with_queries(corpus_path: str, search_results: List[Tuple[List[str], List[float]]], query_dicts: List[Dict[str, any]]) -> List[Dict[str, any]]:
    """ get original documents from the corpus based on provided indices and then save it with query data  """
    corpus = read_jsonl(corpus_path)
    saved = []
    for search_case, query_dict in zip(search_results,query_dicts):
        documents = [corpus[i] for i in map(int, search_case[0])]        #indices to documents
        scores = [str(score) for score in search_case[1]]                #scores
        query_dict['ctxs'] = [                                           #retrieved contexts(ctxs)                               
            {
                "id":search_case[0][j],
                "score":scores[j],
                "title": documents[j]["title"],
                "text": documents[j]["text"]
            }
            for j in range(len(scores))
        ]
        saved.append(query_dict)
    
    return saved


def save_search_results(output_dir: str, prefix_name: str, idx_type: str, dataset: str, topn: int, saved: List[Dict[str, any]]): 
    """Save search results to a json file."""
    os.makedirs(output_dir, exist_ok=True)
    file_path = os.path.join(
        output_dir, f'{prefix_name}_{idx_type}_{dataset}_testset_search_results_top{topn}.json'
    )
    write_json(saved, file_path)
