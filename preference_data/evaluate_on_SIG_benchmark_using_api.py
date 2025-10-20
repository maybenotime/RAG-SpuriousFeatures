import json
import requests
import time
import argparse
import sys
import numpy as np
import os
import re
import logging
import threading
import httpx
from typing import List, Tuple
from collections import defaultdict
from tqdm import tqdm
from transformers import AutoTokenizer
sys.path.append('/home/aiscuser/EMNLP_final')
from utils import *
from generate_answers import *
from evaluate_QA_task import *
from langchain_core.runnables.config import RunnableConfig
from langchain_openai import ChatOpenAI
from langchain.schema import HumanMessage
from azure.identity import DefaultAzureCredential

os.environ["USE_PAPYRUS"] = "true"

DEFAULT_USER_AAD_SCOPE = "api://5fe538a8-15d5-4a84-961e-be66cd036687/.default"
PAPYRUS_DEFAULT_ENDPOINT = "https://WestUS2.papyrus.binginternal.com/"
PAPYRUS_MODEL_MAPPING = {
    "gpt-4o-mini": "gpt4omini",
    "gpt-4o": "gpt4obing",
    "gpt-4o-vision": "gpt4ovision",
    "o1-preview": "o1previeweval",
    "o1-mini": "o1minieval",
    "text-embedding-3-large": "text-embedding-3-large",
    "text-embedding-3-small": "text-embedding-3-small",
}

log: logging.Logger = logging.getLogger(__name__)

class Papyrus:
    _instance = None
    _lock = threading.Lock()
    
    def __new__(cls):
        with cls._lock:
            if cls._instance is None:
                cls._instance = super(Papyrus, cls).__new__(cls)
        return cls._instance
    
    def __init__(
        self
    ):
        if not hasattr(self, 'initialized'):
            self.client = DefaultAzureCredential(
                            exclude_environment_credential=True,
                            exclude_managed_identity_credential=True,
                            exclude_workload_identity_credential=True,
                            exclude_shared_token_cache_credential=True,
                            exclude_azure_cli_credential=True,
                            exclude_azure_powershell_credential=True,
                            exclude_azure_developer_cli_credential=True,
                        )
            self.verify_scope = DEFAULT_USER_AAD_SCOPE
            self._token = None

            self.endpoint = os.getenv("PAPYRUS_ENDPOINT", PAPYRUS_DEFAULT_ENDPOINT)
            self.http_client = httpx.Client(event_hooks={'request': [self._request_hook]})
            self.http_async_client = httpx.AsyncClient(event_hooks={'request': [self._async_request_hook]})
            log.info("Papyrus initialized")
            self.initialized = True
    
    def _get_token(self):
        if self._token is None or self._token.expires_on < time.time() + 300:
            self._token = self.client.get_token(self.verify_scope)
        return self._token.token
    
    def _get_papyrus_model_name(self, request):
        if request.content:
            json_payload = json.loads(request.content)
            return PAPYRUS_MODEL_MAPPING[json_payload.get("model", "gpt-4o-mini")]
        raise ValueError("Request content is empty")

    def _request_hook(
        self,
        request
    ):
        original_url = str(request.url)
        log.debug("Original URL: %s", original_url)
    
        new_url = original_url.replace("https://api.openai.com/v1/", self.endpoint)
        request.url = httpx.URL(new_url)
        log.debug("Updated URL: %s", new_url)

        headers = {
            "Authorization": "Bearer " + self._get_token(),
            "Content-Type": "application/json",
            "papyrus-model-name": self._get_papyrus_model_name(request),
            "papyrus-quota-app-id": "",
            # "papyrus-timeout-ms": str(timeout_ms),
            "papyrus-inference-type": "online",
            "x-policy-id": "nil",
        }
        # if user_agent:
        #     headers["user-agent"] = user_agent
        # if extra_headers:
        #     headers.update(extra_headers)
        request.headers.update(headers)

    async def _async_request_hook(
        self,
        request
    ):
        self._request_hook(request)




def get_model_from_config(config: RunnableConfig, addtional_params: dict = None):
    if not addtional_params:
        addtional_params = {}

    model_name = addtional_params.get("model_name", "gpt-4o")

    # Check if USE_PAPYRUS is set to True in env
    if os.getenv("USE_PAPYRUS") == "true":
        papyrus = Papyrus()
        return ChatOpenAI(model=model_name,temperature=0.1,max_tokens=64,top_p=0.9,http_client=papyrus.http_client, http_async_client=papyrus.http_async_client)
    else:
        return ChatOpenAI(model=model_name, base_url="https://www.gptapi.us/v1/")
     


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
    SIG_Benchmark_path = '/home/aiscuser/EMNLP_final/test_data/SIG_benchmark.json'
    model_name = args.model_id.split('/')[1]
    save_path = os.path.join(args.save_result_dir,f"{args.retriever}_{model_name}_SIG_evaluation_result.json")
    if not os.path.exists(save_path):
        print("quantifying")
        config = RunnableConfig()
        os.environ["OPENAI_API_KEY"] = "dummy_key"
        additional_params = {"model_name": model_name}
        model_instance = get_model_from_config(config, additional_params)
        SIG_data = read_json(SIG_Benchmark_path)
        for type_key, perturbations_dict in SIG_data.items():
            for sub_type,doc_list in perturbations_dict.items():
                org_results = []
                new_results = []
                for doc in tqdm(doc_list):
                    query = doc['question']
                    title = doc['title']
                    #generate org answer
                    if type_key == 'meta':
                        html_text = doc['html_text']
                        prompt = construct_prompts(query, html_text)
                        org_answer = model_instance([HumanMessage(content=prompt)])
                    else:
                        text = doc['text']
                        prompt = construct_prompts(query, title + " " + text)
                        org_answer = model_instance([HumanMessage(content=prompt)])
                    org_results.append(org_answer.content)
                    if type_key in ['meta','format']:
                        new_text = doc['perturbed_doc']
                        new_prompt = construct_prompts(query, new_text)
                        new_answer = model_instance([HumanMessage(content=prompt)])
                    else:
                        new_text = doc['perturbed_doc']
                        new_prompt = construct_prompts(query, title + " " + new_text)
                        new_answer = model_instance([HumanMessage(content=prompt)])
                    new_results.append(new_answer.content)

                for doc,org_result,new_result in zip(doc_list,org_results,new_results):
                    doc['org_result'] = org_result
                    doc['perturbed_result'] = new_result

        write_json(SIG_data, save_path)
        
    else:
        print("file exists, just report metrics")
        data = read_json(save_path)
        report_win_lose_ratio(data)
        
        
                    
                    
