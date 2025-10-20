import argparse
import re
import sys
import nltk
import ast
from transformers import AutoTokenizer
from typing import List, Tuple
sys.path.append('/home/aiscuser/quantify_robustness_backup_01_09')
from utils import *
from tqdm import tqdm
from generate_answers import request_vllm_endpoint

def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Synthesis Preference data")
    parser.add_argument('--org_dataset_path', type=str, help='Path to save the JSON original dataset with generated answer')
    parser.add_argument('--preference_data_saved_path', type=str, help='Path to save the synthetic preference data')
    parser.add_argument('--vllm_endpoint_tokenizer', type=str, help='Tokenizer used to prepare data for vllm endpoint')
    parser.add_argument('--url', type=str, help='request path for local vllm server')
    args =  parser.parse_args()

    return args

def rerank_sentence_order_by_LLM(sen_list: List[str]):
    instructions = "Rearrange the following list of sentences in your preferred logical order and provide only the indices of the sentences. Please do not include any explanations."
    prompts = f"""{instructions}\nExample:\nSentences List: ['"Everything in this universe is part of an uninterrupted sequence of events" Mohri has said.',\
'In 1872 Andrews published "The Basic Outline of Universology" which was subtitled "An introduction to the newly discovered science of the universe, its elementary principles,\
and the first stages of their development in the special sciences."', 'Ilya Romanovich Prigogine (born on January 25, 1917) was a Belgian and American physicist and chemist who\
was born in Russia and became a Nobel Prize laureate in chemistry.']\nThe length of the Sentences List is 3. Therefore, the indices must contain 3 elements, and the index values cannot exceed 2.\nPreferred order: [2, 1, 0].\nTask:\nSentences List: {sen_list}\nThe length of the Sentences List is {len(sen_list)}. Therefore, the indices must contain {len(sen_list)} elements, and the index values cannot exceed {len(sen_list)-1}."""  
    messages = [
    {"role": "user", "content": prompts},
    ]
    prompts = tokenizer.apply_chat_template(messages, tokenize=False)
    return prompts

def prepare_prompt(text: str) -> str:
    
    sentences = nltk.sent_tokenize(text)
    if len(sentences) == 1 or len(sentences) == 2 or len(sentences) == 3:     
        return 'remain original text'
    
    processing_part = sentences[1:-1]
     
    return rerank_sentence_order_by_LLM(processing_part)


def synthesis_logic_preference_pairs_model_based(prompt_list: List[str]) -> List[str]:
    
    #找出不需要重排的位置并记录下来
    flag = 'remain original text'
    processed_prompts = [prompt for prompt in prompt_list if prompt != flag]
    flag_indices = [i for i, prompt in enumerate(prompt_list) if prompt == flag]

    #use LLMs to rerank order
    prefer_orders = request_vllm_endpoint(args.url,processed_prompts,max_tokens=128)
    result = []
    processed_index = 0
    for i in range(len(prompt_list)):
        if i in flag_indices:
            result.append(flag)
        else:
            result.append(prefer_orders[processed_index])
            processed_index += 1
            
    return result

def extract_order_list(order_string):
    #return None means fail to extract
    match = re.search(r'\[(.*?)\]', order_string)
    if match:
        list_str = match.group(0)  
        try:
            return ast.literal_eval(list_str)
        except:
            return None  
    return None


def rerank_using_preferred_order(preferred_orders:List[str], org_texts:List[str]) -> List[str]:
    result = []
    for order, text in zip(preferred_orders, org_texts):
        if order == 'remain original text':
            result.append(None)
            continue
        
        sentences = nltk.sent_tokenize(text)
        prefix_sen = sentences[0]
        post_sen = sentences[-1]
        processing_part = sentences[1:-1]
        
    
        order_list = extract_order_list(order)
        #rule-based filter
        if order_list is None:
            result.append(None)
            continue
        elif len(order_list) != len(processing_part):
            result.append(None)
            continue
        elif 0 not in order_list:
            result.append(None)
            continue
        try:
            reordered_sen_list = [processing_part[i] for i in order_list]
            full_sen = f"{prefix_sen} {' '.join(reordered_sen_list)} {post_sen}"
            result.append(full_sen)
        except:
            result.append(None)
            continue

    return result


def synthesis_logic_preference_pairs_rule_based(text: str, permute_method: str) -> str:   
    #shuffle the sentence order of original documents or reverse the sentence order
    
    sentences = nltk.sent_tokenize(text)
    if len(sentences) == 1 or len(sentences) == 2 or len(sentences) == 3:
        return None
    
    prefix_sen = sentences[0]
    post_sen = sentences[-1]
    processing_part = sentences[1:-1]
        
    if permute_method == 'reverse':
        processing_part = processing_part[::-1]
    elif permute_method == 'random':
        random.shuffle(processing_part)              

    result = f"{prefix_sen} {' '.join(processing_part)} {post_sen}"

    return result

if __name__ == '__main__':
    args = parse_arguments()
    data = read_json(args.org_dataset_path)
    tokenizer = AutoTokenizer.from_pretrained(args.vllm_endpoint_tokenizer)
    nltk.download('punkt')
    url = args.url
    print("generating logic preference data ...")
    
    for example in tqdm(data):
        answers = example['answers']
        retrieved_docs = example['ctxs']
        
        batch_prompts = []
        org_texts = []
        for doc in retrieved_docs:
            text = doc['text']
            org_texts.append(text)
            prompts = prepare_prompt(text)
            batch_prompts.append(prompts)
            
        prefer_orders = synthesis_logic_preference_pairs_model_based(batch_prompts)
        result = rerank_using_preferred_order(prefer_orders, org_texts)
        print(f" drop {result.count(None)} data")
            
        for doc, llm_preference in zip(retrieved_docs,result):
            original_text = doc['text']
            preference_data_dict = {}
            preference_data_dict['logic_preference_reverse'] = synthesis_logic_preference_pairs_rule_based(original_text, 'reverse')
            preference_data_dict['logic_preference_random'] = synthesis_logic_preference_pairs_rule_based(original_text, 'random')
            preference_data_dict['logic_preference_llm'] = llm_preference
            doc['prefer_data'] = preference_data_dict

    write_json(data,args.preference_data_saved_path)
        