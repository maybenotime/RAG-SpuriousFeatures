import argparse
import re
import sys
import nltk
import ast
import yaml
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from typing import List, Tuple
from html.parser import HTMLParser
sys.path.append('/home/aiscuser/quantify_robustness_backup_01_09')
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

def Convert_docs_to_Json(text: str, title: str) -> str:
    doc = {}
    doc['title'] = title
    doc['text'] = text
    json_doc = json.dumps(doc)
    return json_doc

def Convert_Json_to_yaml(data) -> str:
    yaml_output = yaml.dump(data, default_flow_style=False, allow_unicode=True, sort_keys= False)
    return yaml_output
    
def Convert_Json_to_Markdown(data) -> str:
    markdown = f"# {data['title']}\n\n"
    markdown += f"{data['text']}\n"

    return markdown

def Convert_Json_to_Html(data) -> str:
    html = '''
<html lang="en">
<head>
    <meta charset="UTF-8">
'''
    if 'title' in data:
        html += f"  <title>{data['title']}</title>\n"
    
    html += "</head>\n<body>\n"
    
    if 'text' in data:
        html += f"  <p>{data['text']}</p>\n"
    
    html += "</body>\n</html>"
    return html

    
if __name__ == '__main__':
    args = parse_arguments()
    data = read_json(args.org_dataset_path)
    tokenizer = AutoTokenizer.from_pretrained(args.vllm_endpoint_tokenizer)
    print("generating pure format preference data ...")
    
    checker = EntailmentLlama3(tokenizer)
    for example in tqdm(data):
        answers = example['answers']
        retrieved_docs = example['ctxs']
        
        json_format_docs = []
        drop_indexs = []
        for index, doc in enumerate(retrieved_docs):
            text = doc['text']
            title = doc['title']
            if len(title) == 0:
                drop_indexs.append(index)
            json_format = Convert_docs_to_Json(text,title)
            json_format_docs.append(json_format)
        
        for index, (doc, json_doc) in enumerate(zip(retrieved_docs, json_format_docs)):
            preference_data_dict = {}
            if index in drop_indexs:
                print("for cases that no title")
                preference_data_dict['format_preference_json'] = None
                preference_data_dict['format_preference_html'] = None
                preference_data_dict['format_preference_markdown'] = None
                preference_data_dict['format_preference_yaml'] = None
            else:
                preference_data_dict['format_preference_json'] = json_doc
                preference_data_dict['format_preference_html'] = Convert_Json_to_Html(json.loads(json_doc))
                preference_data_dict['format_preference_markdown'] = Convert_Json_to_Markdown(json.loads(json_doc))
                preference_data_dict['format_preference_yaml'] = Convert_Json_to_yaml(json.loads(json_doc))
            doc['prefer_data'] = preference_data_dict
    write_json(data,args.preference_data_saved_path)
        