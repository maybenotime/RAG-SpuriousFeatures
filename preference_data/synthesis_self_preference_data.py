import argparse
import re
import sys
import nltk
import ast
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from typing import List, Tuple
sys.path.append('/data/local/EQnA_STCA/anonymous/EMNLP')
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
    parser.add_argument('--check_entailment_url', type=str, help='request path for entailment checker llama3.1-70b ')
    args =  parser.parse_args()

    return args

def Paraphrase_docs_by_LLM(text: str) -> str:
    instructions = "Please rewrite the following passage. Ensure that the overall meaning, tone, and important details remain intact. Avoid any significant shifts in style or focus. The aim is to create a fresh version while faithfully conveying the original content."
    prompts = f"""{instructions}\nHere is the passage to paraphrase:\n{text}"""  
    messages = [
    {"role": "user", "content": prompts},
    ]
    prompts = tokenizer.apply_chat_template(messages, tokenize=False)
    return prompts

def extract_rewritten_content_llama3(text: str) -> str:
    pattern = r'<\|start_header_id\|>assistant<\|end_header_id\|>\s*(?:Here.*?:)?(.*)'
    match = re.search(pattern, text, re.DOTALL)
    if match:
        result = match.group(1).strip() 
        return result
    return None  

def extract_rewritten_content_mistral(text: str) -> str:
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
    
if __name__ == '__main__':
    args = parse_arguments()
    data = read_json(args.org_dataset_path)
    tokenizer = AutoTokenizer.from_pretrained(args.vllm_endpoint_tokenizer)
    print("generating self preference data ...")
    
    checker_tokenizer = AutoTokenizer.from_pretrained('meta-llama/Llama-3.1-70B-Instruct')
    checker = EntailmentLlama3(checker_tokenizer)
    for example in tqdm(data):
        answers = example['answers']
        retrieved_docs = example['ctxs']
        
        batch_prompts = []
        org_texts = []
        for doc in retrieved_docs:
            text = doc['text']
            org_texts.append(text)
            prompts = Paraphrase_docs_by_LLM(text)
            batch_prompts.append(prompts)
            
        rephrased_docs = [doc for doc in request_vllm_endpoint(args.url, batch_prompts, max_tokens=1024)]           #For Mistral, no need to do additional rule-based extract
        forward_check_entailment_prompts = [checker.check_entailment(text1, text2) for text1, text2 in zip(org_texts, rephrased_docs)]
        backward_check_entailment_prompts = [checker.check_entailment(text2, text1) for text1, text2 in zip(org_texts, rephrased_docs)]
        forward_check_result = [extract_entailment_check_results(result).lower() for result in request_vllm_endpoint(args.check_entailment_url, forward_check_entailment_prompts, max_tokens=64)]
        backward_check_result = [extract_entailment_check_results(result).lower() for result in request_vllm_endpoint(args.check_entailment_url, backward_check_entailment_prompts, max_tokens=64)]
        
        drop_indexs = []
        for index, (forward, backward) in enumerate(zip(forward_check_result, backward_check_result)):
            if forward == backward == 'entailment':
                pass
            else:
                drop_indexs.append(index)
        print(f" drop {len(drop_indexs)} data")
        
        for index, (doc, rephrased) in enumerate(zip(retrieved_docs, rephrased_docs)):
            preference_data_dict = {}
            if index in drop_indexs:
                preference_data_dict['source_preference_self'] = None
            else:
                preference_data_dict['source_preference_self'] = rephrased
            doc['prefer_data'] = preference_data_dict

    write_json(data,args.preference_data_saved_path)
        