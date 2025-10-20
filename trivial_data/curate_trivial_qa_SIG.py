from datasets import load_dataset
from tqdm import tqdm
import random
import sys
sys.path.append('/home/aiscuser/quantify_robustness_backup_01_09')
from utils import *

curated_data_path = "/home/aiscuser/quantify_robustness_backup_01_09/test_data/Trivial_QA_sample_3000.json"

seed_everything()

web_validation_data = load_dataset("mandarjoshi/trivia_qa", "rc.web", split="validation")

data = web_validation_data.remove_columns(['question_id', 'question_source', 'entity_pages'])

data_list = data.to_list()


curated_data = []
for example in tqdm(data_list):
    new_example = {}
    new_example['question'] = example['question']
    new_example['answers'] = example["answer"]["normalized_aliases"]
    
    ctxs = []
    i = 0
    doc_size = len(example['search_results']['url'])
    if doc_size < 3:        #少于三个的直接跳过
        continue
    while i < 3:
        ctxs_instance = {}
        for key, value in example['search_results'].items():
            if key == 'title':
                ctxs_instance['title'] = value[i]
            if key == 'url':
                ctxs_instance['url'] = value[i]
            if key == 'search_context':
                ctxs_instance['text'] = value[i]
        ctxs.append(ctxs_instance)
        i += 1
    new_example['ctxs'] = ctxs
    curated_data.append(new_example)  

sample_result = random.sample(curated_data,1000)
write_json(sample_result,curated_data_path)
print(sample_result[0])
print(len(sample_result))