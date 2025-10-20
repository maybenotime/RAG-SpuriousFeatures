import argparse
from typing import List, Tuple
from evaluate_QA_task import *
from utils import *

def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Classify the text into four categories: Contain answer while generate correct; Contain answer but generate wrong; No answer but generate correct; No answer while generate wrong")
    parser.add_argument('--oracle_rerank_path', type=str, help='Path to save the JSON oracle reranked results with generated answer')
    parser.add_argument('--model_id', type=str, help='choose the model source of generated answer')
    args =  parser.parse_args()

    return args

def classify_doc(data) -> Dict[str,any]:  
    category_list = []
    for example in data:
        answers = example['answers']
        reranked_docs = example['reranked_ctxs']
        
        data_category = {
        'golden and correct':[],
        'golden but wrong':[],
        'noise but correct':[],
        'noise and wrong':[]    
        }  #store docs with four catogories
        
        for rank, doc in enumerate(reranked_docs):
            has_answer = doc['hasanswer']          #contain answer in document
            prediction = doc[args.model_id]
            is_correct = metric_max_over_ground_truths(is_answer_in, prediction, answers)      # if return value equals 1, means the generated answer is correct 
            
            if has_answer:
                if bool(is_correct):
                    data_category['golden and correct'].append(doc)
                else:
                    data_category['golden but wrong'].append(doc)
            else:
                if bool(is_correct):
                    data_category['noise but correct'].append(doc)
                else:
                    data_category['noise and wrong'].append(doc)
        category_list.append(data_category)
      
    return category_list

if __name__ == '__main__':
    args = parse_arguments()
    data = read_json(args.oracle_rerank_path)
    category_list = classify_doc(data)
        