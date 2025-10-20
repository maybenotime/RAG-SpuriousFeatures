import os
import json
import sys
import re
from tqdm import tqdm

def main(save_dir, output_path):
    DPO_data_set = set()          #训练数据去重
    for filename in os.listdir(save_dir):
        file_path = os.path.join(save_dir, filename)
        if os.path.isfile(file_path):
            with open(file_path, 'r', encoding='utf-8') as f:
                lines = f.readlines()
            
            for line in lines:
                sample = json.loads(line)
                query = sample.get("query", "").strip()
                org_text = sample.get("original_text", "").strip()
                title = sample.get("title", "").strip()
                perturbed_text = sample.get("perturbed_text", "").strip()
                original_answer = sample.get("original_answer", "").strip()
                perturbed_answer = sample.get("perturbed_answer", "").strip()
                expected_answer = sample.get("expected_answer", "").strip()
                if expected_answer == original_answer:
                    chosen = original_answer
                    rejected = perturbed_answer
                else:
                    chosen = perturbed_answer
                    rejected = original_answer
                if any(key in filename for key in ['format', 'pure_format', 'meta']):
                    prompt_1 = construct_QA_prompts(query, org_text)         #for format preference, do not pass original title
                    prompt_2 = construct_QA_prompts(query, perturbed_text)
                else:
                    prompt_1 = construct_QA_prompts(query, title + " " + org_text if len(title) > 0 else perturbed_text)
                    prompt_2 = construct_QA_prompts(query, title + " " + perturbed_text if len(title) > 0 else perturbed_text)
                llama_sample_1 = {
                    "conversations": [
                        {"from": "human", "value": prompt_1}
                        ],
                    "chosen":{
                        "from":"gpt",
                        "value":chosen
                    },
                    "rejected":{
                        "from":"gpt",
                        "value":rejected
                    }
                }
                llama_sample_2 = {
                    "conversations": [
                        {"from": "human", "value": prompt_2}
                        ],
                    "chosen":{
                        "from":"gpt",
                        "value":chosen
                    },
                    "rejected":{
                        "from":"gpt",
                        "value":rejected
                    }
                }
                DPO_data_set.add(json.dumps(llama_sample_1, sort_keys=True))        #org_text的去重
                DPO_data_set.add(json.dumps(llama_sample_2, sort_keys=True))
    with open(output_path, 'w', encoding='utf-8') as f:
        for item in DPO_data_set:
            f.write(item + "\n")

    print(f"✅ Converted {len(DPO_data_set)} samples to {output_path}")

def construct_QA_prompts(query: str, doc_str: str) -> str:
    instructions = "You are given a question and you MUST respond by EXTRACTING the answer (max 5 tokens) from the provided document. If the document does not contain the answer, respond with NO-RES. "
    
    prompts = f"""{instructions}\nDocuments:\n{doc_str}\nQuestion: {query}\nAnswer:""" 

    return prompts

if __name__ == '__main__':
    main(save_dir = './training_data', output_path='./Sure_DPO.jsonl')