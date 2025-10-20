"""Combine Self Preference into Source Preference"""
import sys
sys.path.append('/home/aiscuser/EMNLP_final')
from utils import *

source_preference_path = '/home/aiscuser/EMNLP_final/rebuttal_exp/synthetic_data/Trivial_QA_source_preference_web_1kqueries_top3docs.json'
llama3_8b_self_preference_path = '/home/aiscuser/EMNLP_final/rebuttal_exp/synthetic_data/Trivial_QA_self_llama_preference_web_1kqueries_top3docs.json'
mistral_7b_self_preference_path = '/home/aiscuser/EMNLP_final/rebuttal_exp/synthetic_data/Trivial_QA_self_preference_web_1kqueries_top3docs.json'
combined_data_save_path = '/home/aiscuser/EMNLP_final/rebuttal_exp/synthetic_data/Trivial_QA_Combined_self_preference_web_1kqueries_top3docs.json'

llama3_70b_data = read_json(source_preference_path)
llama3_8b_data = read_json(llama3_8b_self_preference_path)
mistral_7b_data = read_json(mistral_7b_self_preference_path)

for example_70b,example_8b,example_7b in zip(llama3_70b_data, llama3_8b_data, mistral_7b_data):
    llama3_70b_docs = example_70b['ctxs']
    llama3_8b_docs = example_8b['ctxs']
    mistral_7b_docs = example_7b['ctxs']
    
    drop_count = 0
    for doc_70b, doc_8b, doc_7b in zip(llama3_70b_docs, llama3_8b_docs, mistral_7b_docs):
        if doc_70b['prefer_data']['source_preference_llm'] is not None and doc_8b['prefer_data']['source_preference_self'] is not None and doc_7b['prefer_data']['source_preference_self'] is not None:
            doc_70b['prefer_data']['self_preference_mistral_7b'] = doc_7b['prefer_data']['source_preference_self']
            doc_70b['prefer_data']['self_preference_llama3_8b'] = doc_8b['prefer_data']['source_preference_self']
        else:
            doc_70b['prefer_data']['self_preference_mistral_7b'] = None
            doc_70b['prefer_data']['self_preference_llama3_8b'] = None
            doc_70b['prefer_data']['source_preference_llm'] = None
            drop_count += 1
    print(f" drop {drop_count} data")


write_json(llama3_70b_data,combined_data_save_path)