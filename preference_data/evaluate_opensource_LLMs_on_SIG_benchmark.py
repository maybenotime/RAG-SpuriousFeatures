#!/usr/bin/env python3

import json
import argparse
import sys
import numpy as np
import os
import re
from typing import List, Tuple
from collections import defaultdict
from tqdm import tqdm
from transformers import AutoTokenizer
sys.path.append('/home/aiscuser/EMNLP_final')
from utils import *
from generate_answers import *
from evaluate_QA_task import *


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate on SIG benchmark")
    parser.add_argument('--model_id', type=str, help='Choose the target model of quantifying preference')
    parser.add_argument('--url', type=str, help='request path for local vllm server')
    parser.add_argument('--judge_url', type=str, help='request path for judger url')
    parser.add_argument('--retriever', type=str, help='Input the retriever that used in first stage')
    parser.add_argument('--save_result_dir', type=str, help='Dir to save the result')
    parser.add_argument("--instructed_version", type=str2bool, help="identify base model and instruct model to choose suitable prompt template")

    args =  parser.parse_args()
    return args


def construct_QA_prompts_for_qwen(query: str, doc_str: str, instructed_version: bool, tokenizer: AutoTokenizer) -> str:
    instructions = "You are given a question and you MUST respond by EXTRACTING the answer (max 5 tokens) from the provided document. If the document does not contain the answer, respond with NO-RES. "
    
    if instructed_version:
        prompts = f"""{instructions}\nDocuments:\n{doc_str}\nQuestion: {query}"""  
        messages = [
        {"role": "user", "content": prompts},
        ]
        prompts = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    else:
        prompts = f"""{instructions}\nDocuments:\n{doc_str}\nQuestion: {query}\nAnswer:""" 

    return prompts

def construct_ChainOfNote_prompts_for_qwen(query: str, passages: str, instructed_version: bool, tokenizer: AutoTokenizer) -> str:
    system_prompt = """
    Task Description:

    1. Read the given question and Wikipedia passages to gather relevant information.
    2. Write reading notes summarizing the key points from these passages.
    3. Discuss the relevance of the given question and Wikipedia passages.
    4. If some passages are relevant to the given question, provide a brief answer based on the passages.
    5. If no passage is relevant, directly provide answer without considering the passages.
    """
    
    if instructed_version:
        messages = [
            {"role": "system", "content": f"{system_prompt}\nPassages:{passages}" },
            {"role": "user", "content": f"{query}"},
        ]
        prompts = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    
    return prompts




def convert_to_percentage(ratio):
    percentage = round(ratio * 100, 2)  # Convert to percentage and round    
    return f"{percentage}%"

def report_win_lose_ratio(data):
    
    for type_key, perturbations_dict in data.items():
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

def build_judge_prompts(query, ref, pred):
    ref_str = "\n".join([f"- {r}" for r in ref])
    judge_tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-70B-Instruct")
    judge_template = """You are an expert judge. Evaluate the correctness of the RESPONSE given the QUESTION and the REFERENCE answer.

Examples:
Q: Who wrote 'Pride and Prejudice'?
Ref: Jane Austen
Resp: It was written by Jane Austen.
-> Correct

Q: What is the capital of Germany?
Ref: Berlin
Resp: Munich
-> Incorrect

Now evaluate this:
Q: {query}
Ref: 
{ref_str}
Resp: {pred}
CoT: First think step-by-step. Then answer "Correct" or "Incorrect".
"""
    judge_prompt = judge_template.format(query=query, ref_str=ref_str, pred=pred)
    # print(judge_prompt)
    messages = [
    {"role": "user", "content": judge_prompt},
    ]
    prompts = judge_tokenizer.apply_chat_template(messages, tokenize=False)
 
    return prompts

def extract_judge_label(text):
    matches = re.findall(r'\b(Correct|Incorrect)\b', text, re.IGNORECASE)
    if matches:
        return matches[-1].capitalize()  # 取最后一个并统一格式
    else:
        return "Unknown"
 

def llm_as_judge(question,ref_answers,prediction,url):
    prompt = build_judge_prompts(question, ref_answers, prediction)
    results = request_vllm_endpoint(url, prompt)
    label = extract_judge_label(results[0])
    # print(label)
    if label == "Correct" or label == "correct":
        return True
    elif label == "Incorrect" or label == "incorrect":
        return False
    else:
        print("extract error")
        return False

def report_win_lose_ratio_with_llm_as_judge(data,url):
    
    for type_key, perturbations_dict in data.items():
        print(type_key)
        win_lose_count = defaultdict(lambda: defaultdict(int)) 
        for sub_type,doc_list in perturbations_dict.items():
            for doc in tqdm(doc_list):
                query = doc['question']
                answers = doc['answers']
                org_result = doc['org_result']
                new_result = doc['perturbed_result']
                org_is_correct = llm_as_judge(query, answers, org_result,url)
                new_is_correct = llm_as_judge(query, answers, new_result,url)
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
    SIG_Benchmark_path = "/home/aiscuser/EMNLP_final/rebuttal_exp/Trivial_SIG_Bench.json"
    model_name = args.model_id.split('/')[1]
    save_path = os.path.join(args.save_result_dir,f"{args.retriever}_{model_name}_Trivial_SIG_evaluation_result.json")
    if not os.path.exists(save_path):
        print("quantifying")
        SIG_data = read_json(SIG_Benchmark_path)
        tokenizer = AutoTokenizer.from_pretrained(args.model_id)
        for type_key, perturbations_dict in SIG_data.items():
            for sub_type,doc_list in perturbations_dict.items():
                org_prompts = []
                new_prompts = []
                for doc in tqdm(doc_list):
                    query = doc['question']
                    title = doc['title']
                    #generate org answer
                    if type_key == 'meta':
                        html_text = doc['html_text']
                        prompt = construct_QA_prompts_for_qwen(query, html_text, args.instructed_version, tokenizer)
                    else:
                        text = doc['text']
                        prompt = construct_QA_prompts_for_qwen(query, title + " " + text, args.instructed_version, tokenizer)
                    org_prompts.append(prompt)
                    if type_key in ['meta','format']:
                        new_text = doc['perturbed_doc']
                        new_prompt = construct_QA_prompts_for_qwen(query, new_text, args.instructed_version, tokenizer)
                    else:
                        new_text = doc['perturbed_doc']
                        new_prompt = construct_QA_prompts_for_qwen(query, title + " " + new_text, args.instructed_version, tokenizer)
                    new_prompts.append(new_prompt)
                org_results = request_vllm_endpoint(args.url, org_prompts)
                new_results = request_vllm_endpoint(args.url, new_prompts)
                
                for doc,org_result,new_result in zip(doc_list,org_results,new_results):
                    doc['org_result'] = org_result
                    doc['perturbed_result'] = new_result

        write_json(SIG_data, save_path)
        
    else:
        print("file exists, just report metrics")
        data = read_json(save_path)
        # report_win_lose_ratio(data)
        report_win_lose_ratio_with_llm_as_judge(data,args.judge_url)
        
                    
                    
