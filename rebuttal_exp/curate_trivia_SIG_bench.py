import os
import json
import sys
import re
import random
from tqdm import tqdm 
from collections import defaultdict

data_dir = '/home/aiscuser/EMNLP_final/rebuttal_exp/synthetic_data'
save_path = '/home/aiscuser/EMNLP_final/rebuttal_exp/Trivial_SIG_Bench.json'

all_data_dict = defaultdict(dict)

for filename in os.listdir(data_dir):
    file_path = os.path.join(data_dir, filename)
    if os.path.isfile(file_path):
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            save_dict = defaultdict(list)
            for example in data:
                query = example['question']
                answers = example.get('answers', [])
                docs = example['ctxs']
                for doc in docs:
                    title = doc['title']
                    text = doc['text']
                    html_text = None
                    for key,value in doc['prefer_data'].items():
                        if value is None:
                            continue
                        if key == 'html_without_metadata':
                            html_text = value
                            continue
                        else:
                            sample = {
                                "question": query ,
                                "title": title ,
                                "text": text ,
                                "perturbed_doc": value ,
                                "answers": answers,
                                "html_text":html_text
                            }
                            save_dict[key].append(sample)
            processed_save_dict = {}
            for category, item_list in save_dict.items():
                sampled_items = random.sample(item_list, 100)
                processed_save_dict[category] = sampled_items
            if 'format' in filename:
                all_data_dict['format'] = processed_save_dict                   
            elif 'style' in filename:
                all_data_dict['style'] = processed_save_dict
            elif 'logic' in filename:
                all_data_dict['logic'] = processed_save_dict
            elif 'self' in filename:
                all_data_dict['source'] = processed_save_dict
            elif 'meta' in filename:
                all_data_dict['meta'] = processed_save_dict
                    

with open(save_path, 'w', encoding='utf-8') as f:
    json.dump(all_data_dict, f, ensure_ascii=False)