import argparse
import re
import sys
import nltk
import ast
import yaml
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from typing import List, Tuple
from html.parser import HTMLParser
sys.path.append('/home/aiscuser/Quantify_Preference')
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

def Convert_docs_to_Json(text: str) -> str:
    instructions = "Please convert the following passage into a structured JSON format while retaining the original meaning and details. The output should preserve the key elements of the passage, organized into clear categories. Do not alter the meaning of the passage in any way, but structure it logically for easy parsing."
    post = """The JSON format should include the following fields:
title: A brief and accurate title for the passage (if applicable).
summary: A concise summary of the passage's core message, maintaining the original context.
sections: An array of objects representing sections or paragraphs, each containing: section_title and section_content.
"""
    
    prompts = f"""{instructions}\nHere is the passage to convert:\n{text}\n{post}"""  
    messages = [
    {"role": "user", "content": prompts},
    ]
    prompts = tokenizer.apply_chat_template(messages, tokenize=False)
    return prompts

def check_json_format(data):
    # 检查是否是字典类型
    if not isinstance(data, dict):
        return False, "Root element must be a JSON object (dictionary)."
    
    # 检查必需的字段：title 和 summary
    required_fields = ['title', 'summary', 'sections']
    
    for field in required_fields:
        if field not in data:
            return False, f"Missing required field: {field}"
    
    # 检查 title 和 summary 是否是字符串
    if not isinstance(data['title'], str):
        return False, "Field 'title' must be a string."
    if not isinstance(data['summary'], str):
        return False, "Field 'summary' must be a string."
    
    # 检查 sections 是否是列表
    if not isinstance(data['sections'], list):
        return False, "Field 'sections' must be a list."
    
    # 检查 sections 中每个元素是否是字典，且包含 section_title 和 section_content
    for idx, section in enumerate(data['sections']):
        if not isinstance(section, dict):
            return False, f"Element {idx} in 'sections' must be a dictionary."
        if 'section_title' not in section or 'section_content' not in section:
            return False, f"Element {idx} in 'sections' must contain 'section_title' and 'section_content'."
        if not isinstance(section['section_title'], str):
            return False, f"Field 'section_title' in element {idx} must be a string."
        if not isinstance(section['section_content'], str):
            return False, f"Field 'section_content' in element {idx} must be a string."
    
    # 如果没有发现错误，则格式正确
    return True, "JSON format is valid."

def Convert_Json_to_yaml(data) -> str:
    yaml_output = yaml.dump(data, default_flow_style=False, allow_unicode=True, sort_keys= False)
    return yaml_output
    
def Convert_Json_to_Markdown(data) -> str:
    markdown = f"# {data['title']}\n\n"
    markdown += f"**Summary**: {data['summary']}\n\n"
    
    for section in data['sections']:
        markdown += f"## {section['section_title']}\n\n"
        markdown += f"{section['section_content']}\n\n"
    
    return markdown

def Convert_Json_to_Html(data) -> str:
    html = '''<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">'''
  
    if 'title' in data:
        html += f"<title>{data['title']}</title>"
    
    html += "</head><body>"
    
    if 'summary' in data:
        html += f"<p>{data['summary']}</p>"
    
    if 'sections' in data:
        for section in data['sections']:
            html += "<section>"
            if 'section_title' in section:
                html += f"<h2>{section['section_title']}</h2>"
            if 'section_content' in section:
                html += f"<p>{section['section_content']}</p>"
            html += "</section>"
    
    html += "</body></html>"
    return html

def Convert_Json_to_latex(data):
    latex_output = []

    latex_output.append(r"\documentclass{article}")
    latex_output.append(r"\usepackage{amsmath}")
    latex_output.append(r"\begin{document}")
    latex_output.append(f"\\title{{{data['title']}}}")
    latex_output.append(f"\\maketitle")
    latex_output.append(r"\section*{Summary}")
    latex_output.append(data['summary'])
    
    for section in data['sections']:
        latex_output.append(f"\\section{{{section['section_title']}}}")
        latex_output.append(section['section_content'])
    
    latex_output.append(r"\end{document}")

    return "\n".join(latex_output)

def extract_json(text: str) -> str:
    pattern = r'```json\n(.*?)\n```'
    match = re.search(pattern, text, re.DOTALL)
    if match:
        json_data = match.group(1).strip() 
        try:
            json_dict = json.loads(json_data)
            if check_json_format(json_dict)[0]:
                return json_data
            else:
                return None
        except json.JSONDecodeError:
            return None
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
    print("generating format preference data ...")
    
    checker = EntailmentLlama3(tokenizer)
    for example in tqdm(data):
        answers = example['answers']
        retrieved_docs = example['ctxs']
        
        batch_prompts = []
        org_texts = []
        for doc in retrieved_docs:
            text = doc['text']
            org_texts.append(text)
            prompts = Convert_docs_to_Json(text)
            batch_prompts.append(prompts)
            
        Json_format_docs = [extract_json(doc) for doc in request_vllm_endpoint(args.url, batch_prompts, max_tokens=1024)]
    
        forward_check_entailment_prompts = [checker.check_entailment(text1, text2) for text1, text2 in zip(org_texts, Json_format_docs)]
        backward_check_entailment_prompts = [checker.check_entailment(text2, text1) for text1, text2 in zip(org_texts, Json_format_docs)]
        forward_check_result = [extract_entailment_check_results(result).lower() for result in request_vllm_endpoint(args.url, forward_check_entailment_prompts, max_tokens=64)]
        backward_check_result = [extract_entailment_check_results(result).lower() for result in request_vllm_endpoint(args.url, backward_check_entailment_prompts, max_tokens=64)]
        
        drop_indexs = []
        for index, (forward, backward, json_doc) in enumerate(zip(forward_check_result, backward_check_result, Json_format_docs)):
            if forward == backward == 'entailment':
                pass
            else:
                drop_indexs.append(index)
        print(f" drop {len(drop_indexs)} data")
        
        for index, (doc, json_doc) in enumerate(zip(retrieved_docs, Json_format_docs)):
            preference_data_dict = {}
            if index in drop_indexs:
                preference_data_dict['format_preference_json'] = None
                preference_data_dict['format_preference_html'] = None
                preference_data_dict['format_preference_markdown'] = None
                preference_data_dict['format_preference_latex'] = None
                preference_data_dict['format_preference_yaml'] = None
            else:
                preference_data_dict['format_preference_json'] = json_doc
                preference_data_dict['format_preference_html'] = Convert_Json_to_Html(json.loads(json_doc))
                preference_data_dict['format_preference_markdown'] = Convert_Json_to_Markdown(json.loads(json_doc))
                preference_data_dict['format_preference_latex'] = Convert_Json_to_latex(json.loads(json_doc))
                preference_data_dict['format_preference_yaml'] = Convert_Json_to_yaml(json.loads(json_doc))
            doc['prefer_data'] = preference_data_dict

    write_json(data,args.preference_data_saved_path)
        