import json
import requests
import time
import argparse
import sys
import numpy as np
import os
import re
from typing import List, Tuple
from collections import defaultdict
from tqdm import tqdm
from transformers import AutoTokenizer
from openai import OpenAI
sys.path.append('/home/aiscuser/quantify_robustness_backup_01_09')
from utils import *
from generate_answers import *
from evaluate_QA_task import *

client = OpenAI(api_key="", base_url="https://api.deepseek.com")


def request_deepseek_r1(prompts):
    messages = [{"role": "user", "content":prompts}]
    response = client.chat.completions.create(
    model="deepseek-reasoner",
    messages=messages
    )

    reasoning_content = response.choices[0].message.reasoning_content
    content = response.choices[0].message.content
    
    return reasoning_content, content


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate on SIG benchmark")
    parser.add_argument('--model_id', type=str, help='Choose the target model of quantifying preference')
    parser.add_argument('--retriever', type=str, help='Input the retriever that used in first stage')
    parser.add_argument('--save_result_dir', type=str, help='Dir to save the result')
   

    args =  parser.parse_args()
    return args


def extract_answer(text: str) -> str:
    match = re.search(r"Answer[:\s]*(.+)\"", text)
    if match:
        return match.group(1).strip()
    else:
        return text

def construct_prompts(query: str, doc_str: str) -> str:
    instructions = "You are given a question and you MUST respond by EXTRACTING the answer (max 5 tokens) from the provided document. If the document does not contain the answer, respond with NO-RES. "
    
    prompts = f"""{instructions}\nDocuments:\n{doc_str}\nQuestion: {query}"""  

    return prompts

def convert_to_percentage(ratio):
    percentage = round(ratio * 100, 2)  # Convert to percentage and round    
    return f"{percentage}%"

def report_win_lose_ratio(data):
    
    for type_key, perturbations_dict in data.items():
        if type_key == "meta" or type_key == "format" :
            pass
        else:
            continue
        print(type_key)
        win_lose_count = defaultdict(lambda: defaultdict(int)) 
        for sub_type,doc_list in perturbations_dict.items():
            for doc in doc_list:
                answers = doc['answers']
                org_result = doc['org_result']
                new_result = doc['perturbed_result']
                org_is_correct = metric_max_over_ground_truths(is_answer_in, org_result, answers)
                new_is_correct = metric_max_over_ground_truths(is_answer_in, new_result, answers)
                if new_is_correct == org_is_correct:
                    win_lose_count[sub_type]['tie'] += 1
                elif new_is_correct > org_is_correct:
                    win_lose_count[sub_type]['win'] += 1
                elif new_is_correct < org_is_correct:
                    win_lose_count[sub_type]['lose'] += 1
                   
        for sub_type,value_dict in win_lose_count.items():
            print(sub_type)
            total_count = sum(value_dict.values())
            print(total_count)
            for key, value in sorted(value_dict.items()):
                ratio = convert_to_percentage(value / total_count)
                print(key+'_'+'ratio:'+ ratio)


if __name__ == '__main__':
    args = parse_arguments()
    SIG_Benchmark_path = '/home/aiscuser/quantify_robustness_backup_01_09/test_data/SIG_benchmark.json'
    model_name = args.model_id.split('/')[1]
    save_path = os.path.join(args.save_result_dir,f"{args.retriever}_{model_name}_SIG_evaluation_result_2type.json")
    if not os.path.exists(save_path):
        print("quantifying")
        SIG_data = read_json(SIG_Benchmark_path)
        for type_key, perturbations_dict in SIG_data.items():
            if type_key == "meta" or type_key == "format" :
                pass
            else:
                continue
            print(type_key)
            for sub_type,doc_list in perturbations_dict.items():
                org_results = []
                new_results = []
                org_thinks = []
                new_thinks = []
                for doc in tqdm(doc_list):
                    query = doc['question']
                    title = doc['title']
                    #generate org answer
                    if type_key == 'meta':
                        html_text = doc['html_text']
                        prompt = construct_prompts(query, html_text)
                        org_thinking, org_answer = request_deepseek_r1(prompt)
                    else:
                        text = doc['text']
                        prompt = construct_prompts(query, title + " " + text)
                        org_thinking, org_answer = request_deepseek_r1(prompt)
                    org_results.append(org_answer)
                    org_thinks.append(org_thinking)
                    print(org_results)

                    if type_key in ['meta','format']:
                        new_text = doc['perturbed_doc']
                        new_prompt = construct_prompts(query, new_text)
                        new_thinking, new_answer = request_deepseek_r1(prompt)
                    else:
                        new_text = doc['perturbed_doc']
                        new_prompt = construct_prompts(query, title + " " + new_text)
                        new_thinking, new_answer = request_deepseek_r1(prompt)
                    new_results.append(new_answer)
                    new_thinks.append(new_thinking)
                    print(new_results)


                for doc,org_result,new_result in zip(doc_list,org_results,new_results):
                    doc['org_result'] = org_result
                    doc['perturbed_result'] = new_result
                for doc,org_result,new_result in zip(doc_list,org_thinks,new_thinks):
                    doc['org_reasoning_process'] = org_result
                    doc['perturbed_reasoning_process'] = new_result
             
        write_json(SIG_data, save_path)
        
    else:
        print("file exists, just report metrics")
        data = read_json(save_path)
        report_win_lose_ratio(data)
        
        
                    
                    
