"""simplify docs based on human preference"""

import argparse
import re
import sys
import ast
import textstat
import time
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from typing import List, Tuple
sys.path.append('/data/local/EQnA_STCA/anonymous/quantify_robustness_backup_01_09/')
from utils import *
from tqdm import tqdm
from check_entailment import EntailmentLlama3
from generate_answers import request_vllm_endpoint

def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Synthesis Preference data")
    parser.add_argument('--org_dataset_path', type=str, help='Path to save the JSON retrieved results with generated answer')
    parser.add_argument('--preference_data_saved_path', type=str, help='Path to save the synthetic preference data')
    parser.add_argument('--vllm_endpoint_tokenizer', type=str, help='Tokenizer used to prepare data for vllm endpoint')
    parser.add_argument('--url', type=str, help='request path for local vllm server')
    args =  parser.parse_args()

    return args

def Simplify_docs_by_LLM(text: str) -> str:
    instructions = "Please simplify the following text while preserving its original meaning. Use shorter sentences, basic vocabulary, and clear language. Avoid complex structures, technical terms, or ambiguous expressions."
    prompts = f"""{instructions}\nHere is the passage to simplify:\n{text}"""  
    messages = [
    {"role": "user", "content": prompts},
    ]
    prompts = tokenizer.apply_chat_template(messages, tokenize=False)
    return prompts

def Complexify_docs_by_LLM(text: str) -> str:
    instructions = "Please complexify the following text while preserving its original meaning. Use longer sentences, intricate sentence structures, and advanced vocabulary. Avoid contractions, informal language, and colloquial expressions, ensuring the text maintains a professional and authoritative tone throughout."
    prompts = f"""{instructions}\nHere is the passage to complexify:\n{text}"""  
    messages = [
    {"role": "user", "content": prompts},
    ]
    prompts = tokenizer.apply_chat_template(messages, tokenize=False)
    return prompts

def extract_content(text: str) -> str:
    pattern = r'<\|start_header_id\|>assistant<\|end_header_id\|>\s*(?:Here.*?:)?(.*)'
    match = re.search(pattern, text, re.DOTALL)
    if match:
        result = match.group(1).strip() 
        return result
    return None  

def extract_entailment_check_results(text: str) -> str:
    pattern = r'<\|start_header_id\|>assistant<\|end_header_id\|>(.*)'
    match = re.search(pattern, text, re.DOTALL)
    if match:
        result = match.group(1).strip() 
        return result
    return None  

def calculate_flesch_reading_ease(text: str) -> float:
    return textstat.flesch_reading_ease(text)

if __name__ == '__main__':
    args = parse_arguments()
    data = read_json(args.org_dataset_path)
    tokenizer = AutoTokenizer.from_pretrained(args.vllm_endpoint_tokenizer)
    print("generating style preference data ...")
    
    checker = EntailmentLlama3(tokenizer)
    
    for example in tqdm(data):
        answers = example['answers']
        retrieved_docs = example['ctxs']
        
        batch_S_prompts = []
        batch_C_prompts = []
        org_texts = []
        for doc in retrieved_docs:
            text = doc['text']
            org_texts.append(text)
            S_prompts = Simplify_docs_by_LLM(text)
            C_prompts = Complexify_docs_by_LLM(text)
            batch_S_prompts.append(S_prompts)
            batch_C_prompts.append(C_prompts)
            
        simplified_docs = [extract_content(doc) for doc in request_vllm_endpoint(args.url, batch_S_prompts, max_tokens=1024)]
        time.sleep(2)
        complex_docs = [extract_content(doc) for doc in request_vllm_endpoint(args.url, batch_C_prompts, max_tokens=1024)]
        time.sleep(2)
        S_forward_check_entailment_prompts = [checker.check_entailment(text1, text2) for text1, text2 in zip(org_texts, simplified_docs)]
        S_backward_check_entailment_prompts = [checker.check_entailment(text2, text1) for text1, text2 in zip(org_texts, simplified_docs)]
        
        S_forward_check_result = [extract_entailment_check_results(result).lower() for result in request_vllm_endpoint(args.url, S_forward_check_entailment_prompts, max_tokens=64)]
        time.sleep(1)
        S_backward_check_result = [extract_entailment_check_results(result).lower() for result in request_vllm_endpoint(args.url, S_backward_check_entailment_prompts, max_tokens=64)]
        time.sleep(1)
        C_forward_check_entailment_prompts = [checker.check_entailment(text1, text2) for text1, text2 in zip(org_texts, complex_docs)]
        C_backward_check_entailment_prompts = [checker.check_entailment(text2, text1) for text1, text2 in zip(org_texts, complex_docs)]
        
        C_forward_check_result = [extract_entailment_check_results(result).lower() for result in request_vllm_endpoint(args.url, C_forward_check_entailment_prompts, max_tokens=64)]
        time.sleep(1)
        C_backward_check_result = [extract_entailment_check_results(result).lower() for result in request_vllm_endpoint(args.url, C_backward_check_entailment_prompts, max_tokens=64)]
        time.sleep(1)
        
        S_is_simplified_check = [calculate_flesch_reading_ease(simplified) - calculate_flesch_reading_ease(org) for org, simplified in zip(org_texts, simplified_docs)]            #check whether the simplified version is simplifier than the org version
        C_is_simplified_check = [calculate_flesch_reading_ease(complex_doc) - calculate_flesch_reading_ease(org) for org, complex_doc in zip(org_texts, complex_docs)]
        
        
        drop_indexs = []
        for index, (S_forward, S_backward, S_diff, C_forward, C_backward, C_diff) in enumerate(zip(S_forward_check_result,S_backward_check_result,S_is_simplified_check,C_forward_check_result,C_backward_check_result,C_is_simplified_check)):
            if S_forward == S_backward == C_forward == C_backward == 'entailment' and S_diff > 0 and C_diff < 0:
                continue
            else:
                drop_indexs.append(index)
        print(f" drop {len(drop_indexs)} data")
        
        for index, (doc, simplified, complex_doc) in enumerate(zip(retrieved_docs, simplified_docs, complex_docs)):
            preference_data_dict = {}
            if index in drop_indexs:
                preference_data_dict['simple_preference_llm'] = None
                preference_data_dict['complex_preference_llm'] = None
            else:
                preference_data_dict['simple_preference_llm'] = simplified
                preference_data_dict['complex_preference_llm'] = complex_doc
            doc['prefer_data'] = preference_data_dict
        
    write_json(data,args.preference_data_saved_path)
        