"""construct a relatively balanced dataset using the closebook result of Mistral-7B-Instruct-v0.3, sample 500 Known Queries and 500 UnknownQueries respectively"""
import sys
import json
import random
sys.path.append('/home/aiscuser/Quantify_Preference')
from utils import *
from evaluate_QA_task import metric_max_over_ground_truths, is_answer_in


contriever_msmarco_reranked_results_path = '/home/aiscuser/Quantify_Preference/reranked_results/contriever-msmarco_NQ_testset_Mistral-7B-Instruct-v0.3_chatprompt_reranked_results_top100.json'
model_id = 'mistralai/Mistral-7B-Instruct-v0.3'
dataset_1k_path = '/home/aiscuser/Quantify_Preference/preference_data/org_preference_contriever-msmarco_1kqueries_top100docs.json'

def classify_query(data:List[Dict[str,any]], model_id):
    """Divide query into two classes: one that can be answered by itself, and another that cannot"""
    known_query = []
    unknown_query = []
    
    for example in data:
        prediction = example['closebook' + '_' + model_id]
        answers = example['answers']
        Flag = metric_max_over_ground_truths(is_answer_in, prediction, answers)         #do not use exact match
        if Flag:
            known_query.append(example)
        else:
            unknown_query.append(example)
            
    return known_query, unknown_query

data = read_json(contriever_msmarco_reranked_results_path)
known_subset, unknown_subset = classify_query(data, model_id)
known_sampled = random.sample(known_subset,500)
unknown_sampled = random.sample(unknown_subset,500)

dataset_1k = known_sampled + unknown_sampled
write_json(dataset_1k,dataset_1k_path)


'''Forget to record the random seed at first time, so extract data according to the result of first time'''
