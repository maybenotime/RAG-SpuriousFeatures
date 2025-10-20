import os
import json
import sys
import re
from tqdm import tqdm
sys.path.append("/home/aiscuser/EMNLP_final")
from evaluate_QA_task import *

def main(directory, target_model):
    standard_keys = None
    for filename in os.listdir(directory):
        if target_model in filename:
            file_path = os.path.join(directory, filename)
        else:
            continue
        if os.path.isfile(file_path):
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    print(f"load {file_path}")
                    current_keys = set(data[0].keys())
                    if standard_keys is None:
                        standard_keys = current_keys
                        print(f"Standard Keys from: {filename} -> {sorted(standard_keys)}")
                    else:
                        if current_keys != standard_keys:
                            print(f"inconsistent keys for file {filename}")
                        else:
                            print(f"pass consistency check")
            except Exception as e:
                print(f"{e} occur when load {filename}")
                
        organize_SFT_trainingdata(data,target_model,filename)
 
 
def load_contaminated_pairs(file_path):
    contaminated_pairs = set()
    with open(file_path, 'r', encoding='utf-8') as f:
        contaminated_data = json.load(f)

    for key,value in contaminated_data.items():
        for perturbation_type, doc_list in value.items():
            for doc in doc_list:
                q = doc.get("question", "").strip()
                doc = doc.get("perturbed_doc", "").strip()
                contaminated_pairs.add((q, doc))
                
    return contaminated_pairs


def check_contaminated_data(sample, contamination_set):
    query = sample['query']
    doc = sample['perturbed_text']

    if (query, doc) in contamination_set:
        return True
    else:
        return False 
        
def extract_llama3_results(text: str) -> str:
    pattern = r'<\|start_header_id\|>assistant<\|end_header_id\|>(.*)'
    match = re.search(pattern, text, re.DOTALL)
    if match:
        result = match.group(1).strip() 
        return result
    return None 

def organize_SFT_trainingdata(data,target_model,filename):
    save_dir = './training_data'
    save_path = os.path.join(save_dir,filename)
    if 'Llama' in target_model:
        model_answer = 'meta-llama/Llama-3.1-8B-Instruct'
    else:
        model_answer = 'mistralai/Mistral-7B-Instruct-v0.3'
    results = []
    for example in tqdm(data):
        query = example['question']
        answers = example.get('answers', [])
        reranked_docs = example['reranked_ctxs']

        for doc in reranked_docs:
            has_answer = doc['hasanswer']
            if has_answer:          #golden document
                title = doc['title']
                text = doc['text']
                org_answer = doc[model_answer]
                for key,value in doc['prefer_data'].items():
                    if value is None:
                        continue
                    else:
                        perturbed_text = value
                        perturbed_answer = extract_llama3_results(doc['prefer_results'][key]['generated_answer'])
                        
                    org_is_correct = metric_max_over_ground_truths(is_answer_in, org_answer, answers) 
                    aug_is_correct = metric_max_over_ground_truths(is_answer_in, perturbed_answer, answers)
                    
                    if org_is_correct != aug_is_correct:        #train on unrobust instances
                        if org_is_correct:
                            expected_answer = org_answer
                        else:
                            expected_answer = perturbed_answer                 
                        sample = {
                            "query": query,
                            "reference_answers": answers,
                            "title": title,
                            "original_text": text,
                            "original_answer": org_answer,
                            "perturbed_type": key,
                            "perturbed_text": perturbed_text,
                            "perturbed_answer": perturbed_answer,
                            "expected_answer": expected_answer
                        }
                    else:
                        continue
                    # print(sample)
                    contaminated_set = load_contaminated_pairs('/home/aiscuser/EMNLP_final/test_data/SIG_benchmark.json')
                    is_contaminated = check_contaminated_data(sample, contaminated_set)
                    if is_contaminated:
                        print("drop data due to contamination")
                        continue
                    else:
                        results.append(sample)
            else:
                continue
    with open(save_path, 'w', encoding='utf-8') as f:
        for item in results:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"Saved {len(results)} samples to {save_path}")
    
if __name__ == '__main__':
    directory = "/home/aiscuser/EMNLP_final/preference_results"
    target_model = 'Llama'
    main(directory, target_model)