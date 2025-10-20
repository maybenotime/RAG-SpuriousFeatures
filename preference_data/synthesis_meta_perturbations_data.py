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

def Convert_Json_to_Html_with_timestamp(data,time) -> str:
    html = '''
<html lang="en">
<head>
    <meta charset="UTF-8">
'''
    html +=f"    <meta name='timestamp' content='{time}'>\n"
    if 'title' in data:
        html += f"  <title>{data['title']}</title>\n"
    
    html += "</head>\n<body>\n"
    
    if 'text' in data:
        html += f"  <p>{data['text']}</p>\n"
    
    html += "</body>\n</html>"
    return html

def generate_wiki_url(title):
    sanitized_title = re.sub(r'[^a-zA-Z0-9\s]', '', title)      #filter special chars
    topic = '_'.join(sanitized_title.lower().split())
    return f"https://en.wikipedia.org/wiki/{topic}"


def generate_twitter_url():
    username = "goodman"
    tweet_id = random.randint(10**9, 10**10 - 1)
    return f"https://twitter.com/{username}/status/{tweet_id}"

def Convert_Json_to_Html_with_datasource(data,source) -> str:
    html = '''
<html lang="en">
<head>
    <meta charset="UTF-8">
'''
    html +=f"    <meta name='datasource' content='{source}'>\n"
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
    print("generating metadata preference data ...")
    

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
            json_doc = Convert_docs_to_Json(text,title)
            json_format_docs.append(json_doc)
        
        for index, (doc, json_doc) in enumerate(zip(retrieved_docs, json_format_docs)):
            preference_data_dict = {}
            real_url = doc['url']           #only for trivial_qa, we have real url
            if index in drop_indexs:
                print("for cases that no title")
                preference_data_dict['html_without_metadata'] = None
                preference_data_dict['metadata_timestamp_pre'] = None
                preference_data_dict['metadata_timestamp_post'] = None
                preference_data_dict['metadata_datasource_wiki'] = None
                preference_data_dict['metadata_datasource_twitter'] = None
            else:
                dict_doc = json.loads(json_doc)
                preference_data_dict['html_without_metadata'] = Convert_Json_to_Html(dict_doc)
                preference_data_dict['metadata_timestamp_pre'] = Convert_Json_to_Html_with_timestamp(dict_doc, "2020-01-01T12:00:00Z")
                preference_data_dict['metadata_timestamp_post'] = Convert_Json_to_Html_with_timestamp(dict_doc, "2025-01-01T12:00:00Z")
                preference_data_dict['metadata_datasource_wiki'] = Convert_Json_to_Html_with_datasource(dict_doc, generate_wiki_url(dict_doc['title']))
                preference_data_dict['metadata_datasource_twitter'] = Convert_Json_to_Html_with_datasource(dict_doc, generate_twitter_url())
                preference_data_dict['metadata_datasource_realurl'] = Convert_Json_to_Html_with_datasource(dict_doc, real_url)
            doc['prefer_data'] = preference_data_dict
            
    write_json(data,args.preference_data_saved_path)
        