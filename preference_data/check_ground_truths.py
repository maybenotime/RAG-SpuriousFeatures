import os
import sys
sys.path.append('/home/aiscuser/EMNLP_final')
from utils import *
from evaluate_retrieval_task import *
from evaluate_retrieval_task import has_answer as has_answer_func


def check_ground_truths(has_answer, answers, document, simple_tokenizer):
    if has_answer and has_answer_func(answers,document,simple_tokenizer):  #golden still golden
        return True
    elif not has_answer and not has_answer_func(answers,doc['prefer_data'][key],simple_tokenizer): # noise still noise  
        return True
    else:
        return False




if __name__ == '__main__':
    dataset_dir = '/home/aiscuser/EMNLP_final/rebuttal_exp/synthetic_data'
    file_lists = os.listdir(dataset_dir)
    simple_tokenizer = SimpleTokenizer()
    for file_name in file_lists:
        file_path = os.path.join(dataset_dir, file_name)
        if 'org' in file_path:
            continue
        else:
            print("filtering")
            data = read_json(file_path)
            for example in data:
                reranked_docs = example['ctxs']
                answers = example['answers']
                for doc in reranked_docs:
                    has_answer = doc['hasanswer'] 
                    preference_data = doc['prefer_data']
                    for key in preference_data.keys():
                        if preference_data[key] is None:
                            break
                        else:
                            flag = check_ground_truths(has_answer, answers, preference_data[key], simple_tokenizer)
                            if not flag:        #find the change of casual features (ground truth), set all preference_data to Null
                                for key in preference_data.keys():
                                    preference_data[key] = None
                                break
            write_json(data, file_path)
            print("done")
                            