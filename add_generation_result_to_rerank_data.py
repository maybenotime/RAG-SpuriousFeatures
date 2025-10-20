from utils import *

'''diffuse data from retrieved data to reranked data'''

def diffuse_result(data, add_results_key):
    for example in data:
        retrieved_docs = example['ctxs']
        reranked_docs = example['reranked_ctxs']
        
        answer_dict = {}
        for doc in retrieved_docs:
            doc_id = doc['id']
            if doc_id not in answer_dict:
                if add_results_key in doc:
                    answer_dict[doc_id] = doc[add_results_key]
                else:
                    print(f"dropped data, no {add_results_key}")
            else:
                print("repeat id !!!!!!")
        
        for doc in reranked_docs:
            doc_id = doc['id']
            if doc_id in answer_dict:
                doc[add_results_key] = answer_dict[doc_id]
            else:
                continue                #no need to add this key due to dropped data
            
    return data

    
def diffuse_result_across_file(source_data, target_data, add_results_key):
    for source_example,target_example in zip(source_data,target_data):
        retrieved_docs = source_example['ctxs']
        reranked_docs = target_example['reranked_ctxs']
        
        answer_dict = {}
        for doc in retrieved_docs:
            doc_id = doc['id']
            if doc_id not in answer_dict:
                if add_results_key in doc:
                    answer_dict[doc_id] = doc[add_results_key]
                else:
                    print(f"dropped data, no {add_results_key}")
            else:
                print("repeat id !!!!!!")
        
        for doc in reranked_docs:
            doc_id = doc['id']
            if doc_id in answer_dict:
                doc[add_results_key] = answer_dict[doc_id]
            else:
                continue                #no need to add this key due to dropped data
            
    return target_data