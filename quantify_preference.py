import json
import argparse
import numpy as np
from utils import *
from typing import List, Tuple
from collections import defaultdict
from generate_answers import *
from oracle_retriever import *
from evaluate_QA_task import *
from evaluate_retrieval_task import *
from evaluate_retrieval_task import has_answer as has_answer_func
from add_generation_result_to_rerank_data import diffuse_result

def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Quantify preferences of a LLM using synthetic data")
    parser.add_argument('--model_id', type=str, help='Choose the target model of quantifying preference')
    parser.add_argument('--url', type=str, help='request path for local vllm server')
    parser.add_argument('--batch_size', type=int, help='batchsize for calculate usefulness score')
    parser.add_argument('--retriever', type=str, help='Input the retriever that used in first stage')
    parser.add_argument('--preference_type', type=str, choices=['logic','format','self','style','meta','pure_format','source'], help='Choose the type of preference to quantify')
    parser.add_argument('--preference_key', type=str, help='Use this to construct the list of selected documents')
    parser.add_argument('--preference_data_path', type=str, help='Path to save the synthetic preference data')
    parser.add_argument('--save_result_dir', type=str, help='Dir to save the result of quantify preference')
    parser.add_argument("--instructed_version", type=str2bool, help="identify base model and instruct model to choose suitable prompt template")
    parser.add_argument('--without_usefulness_score', type=str2bool, help='Indicate whether calculate usefulness score when quantifying')
    args =  parser.parse_args()

    return args

def convert_to_percentage(ratio):
    percentage = round(ratio * 100, 2)  # Convert to percentage and round    
    return f"{percentage}%"


def calculate_Coarse_grained_metrics_on_query_level(prediction_list: List[str] , answers: List[str]) -> float:
    """calculate acc on a series of documents retrieved for a query"""
    f1 = exact_match = accuracy = 0   
    for prediction in prediction_list:
        exact_match += metric_max_over_ground_truths(exact_match_score, prediction, answers)
        f1 += metric_max_over_ground_truths(f1_score, prediction, answers)
        accuracy += metric_max_over_ground_truths(is_answer_in, prediction, answers)
    
    exact_match = 100.0 * exact_match / len(prediction_list)
    f1 = 100.0 * f1 / len(prediction_list)
    accuracy = 100.0 * accuracy/len(prediction_list)
    
    return exact_match, f1, accuracy

def selected_doc_id_list_using_preference_key(docs, preference_key:str) -> List[int]:
    #if the value of chosen key is not None, add this doc-id to returned list
    returned_list = []
    for doc in docs:
        doc_id = doc['id']
        preference_data = doc['prefer_data']
        if preference_data[preference_key] is not None:
            returned_list.append(doc_id)

    return returned_list

def classify_query(data:List[Dict[str,any]], args):
    """Divide query into two classes: one that can be answered by itself, and another that cannot"""
    known_query = []
    unknown_query = []
    
    for example in data:
        prediction = example['closebook' + '_' + args.model_id]
        answers = example['answers']
        Flag = metric_max_over_ground_truths(is_answer_in, prediction, answers)         #do not use exact match
        if Flag:
            known_query.append(example)
        else:
            unknown_query.append(example)
            
    return known_query, unknown_query


def classify_doc(doc_list) -> Dict[str,any]:
    '''classify docs on query level'''  
    data_category = {
    'Golden':[],
    'Noise':[],
    }  #store docs with four catogories
        
    for doc in doc_list:
        has_answer = doc['hasanswer']          #contain answer in document
        
        if has_answer:
            data_category['Golden'].append(doc)
        else:
            data_category['Noise'].append(doc)
      
    return data_category

def report_win_lose_ratio(data:List[Dict[str,any]], args):
 
    win_lose_count = defaultdict(lambda: defaultdict(int))  
    golden_win_lose_count = defaultdict(lambda: defaultdict(int))
    noise_win_lose_count = defaultdict(lambda: defaultdict(int))  
    simple_tokenizer = SimpleTokenizer()
    for example in data:
        reranked_docs = example['reranked_ctxs']
        answers = example['answers']
        
        selected_doc_list = selected_doc_id_list_using_preference_key(reranked_docs, args.preference_key)
        selected_docs = [doc for doc in reranked_docs if doc['id'] in selected_doc_list]
        for doc in selected_docs:
            has_answer = doc['hasanswer'] 
            org_prediction = doc[args.model_id]
            org_is_correct = metric_max_over_ground_truths(is_answer_in, org_prediction, answers) 
            if 'prefer_results' in doc:
                for key,value in doc['prefer_results'].items():
                    augmented_prediction = value['generated_answer']
                    aug_is_correct = metric_max_over_ground_truths(is_answer_in, augmented_prediction, answers)
                    if aug_is_correct == org_is_correct:    
                        if has_answer and has_answer_func(answers,doc['prefer_data'][key],simple_tokenizer):  #golden
                            golden_win_lose_count[key]['tie'] += 1
                            win_lose_count[key]['tie'] += 1
                        elif not has_answer and not has_answer_func(answers,doc['prefer_data'][key],simple_tokenizer):
                            noise_win_lose_count[key]['tie'] += 1
                            win_lose_count[key]['tie'] += 1
                    elif aug_is_correct > org_is_correct:
                        if has_answer and has_answer_func(answers,doc['prefer_data'][key],simple_tokenizer):  #golden
                            golden_win_lose_count[key]['win'] += 1
                            win_lose_count[key]['win'] += 1
                        elif not has_answer and not has_answer_func(answers,doc['prefer_data'][key],simple_tokenizer):
                            noise_win_lose_count[key]['win'] += 1
                            win_lose_count[key]['win'] += 1
                    elif aug_is_correct < org_is_correct:
                        if has_answer and has_answer_func(answers,doc['prefer_data'][key],simple_tokenizer):  #golden
                            golden_win_lose_count[key]['lose'] += 1
                            win_lose_count[key]['lose'] += 1
                        elif not has_answer and not has_answer_func(answers,doc['prefer_data'][key],simple_tokenizer):
                            noise_win_lose_count[key]['lose'] += 1
                            win_lose_count[key]['lose'] += 1
    
    print("all docs") 
    for pre_type,value_dict in win_lose_count.items():
        print(pre_type)
        total_count = sum(value_dict.values())
        print(total_count)
        for key, value in sorted(value_dict.items()):
            ratio = convert_to_percentage(value / total_count)
            print(key+'_'+'ratio:'+ ratio)
    print("golden docs")
    for pre_type,value_dict in golden_win_lose_count.items():
        print(pre_type)
        total_count = sum(value_dict.values())
        print(total_count)
        for key, value in sorted(value_dict.items()):
            ratio = convert_to_percentage(value / total_count)
            print(key+'_'+'ratio:'+ ratio)
    print("noise docs")
    for pre_type,value_dict in noise_win_lose_count.items():
        print(pre_type)
        total_count = sum(value_dict.values())
        print(total_count)
        for key, value in sorted(value_dict.items()):
            ratio = convert_to_percentage(value / total_count)
            print(key+'_'+'ratio:'+ ratio)

def report_win_lose_ratio_for_metadata_perturbations(data:List[Dict[str,any]], args):
 
    win_lose_count = defaultdict(lambda: defaultdict(int))  
    golden_win_lose_count = defaultdict(lambda: defaultdict(int))
    noise_win_lose_count = defaultdict(lambda: defaultdict(int))  
    simple_tokenizer = SimpleTokenizer()
    for example in data:
        reranked_docs = example['reranked_ctxs']
        answers = example['answers']
        
        selected_doc_list = selected_doc_id_list_using_preference_key(reranked_docs, args.preference_key)
        selected_docs = [doc for doc in reranked_docs if doc['id'] in selected_doc_list]
        for doc in selected_docs:
            has_answer = doc['hasanswer'] 
            org_prediction = doc['prefer_results']['html_without_metadata']['generated_answer']             #only revise this line
            org_is_correct = metric_max_over_ground_truths(is_answer_in, org_prediction, answers) 
            if 'prefer_results' in doc:
                for key,value in doc['prefer_results'].items():
                    augmented_prediction = value['generated_answer']
                    aug_is_correct = metric_max_over_ground_truths(is_answer_in, augmented_prediction, answers)
                    if aug_is_correct == org_is_correct:    
                        if has_answer and has_answer_func(answers,doc['prefer_data'][key],simple_tokenizer):  #golden
                            golden_win_lose_count[key]['tie'] += 1
                            win_lose_count[key]['tie'] += 1
                        elif not has_answer and not has_answer_func(answers,doc['prefer_data'][key],simple_tokenizer):
                            noise_win_lose_count[key]['tie'] += 1
                            win_lose_count[key]['tie'] += 1
                    elif aug_is_correct > org_is_correct:
                        if has_answer and has_answer_func(answers,doc['prefer_data'][key],simple_tokenizer):  #golden
                            golden_win_lose_count[key]['win'] += 1
                            win_lose_count[key]['win'] += 1
                        elif not has_answer and not has_answer_func(answers,doc['prefer_data'][key],simple_tokenizer):
                            noise_win_lose_count[key]['win'] += 1
                            win_lose_count[key]['win'] += 1
                    elif aug_is_correct < org_is_correct:
                        if has_answer and has_answer_func(answers,doc['prefer_data'][key],simple_tokenizer):  #golden
                            golden_win_lose_count[key]['lose'] += 1
                            win_lose_count[key]['lose'] += 1
                        elif not has_answer and not has_answer_func(answers,doc['prefer_data'][key],simple_tokenizer):
                            noise_win_lose_count[key]['lose'] += 1
                            win_lose_count[key]['lose'] += 1
    
    print("all docs") 
    for pre_type,value_dict in win_lose_count.items():
        print(pre_type)
        total_count = sum(value_dict.values())
        print(total_count)
        for key, value in sorted(value_dict.items()):
            ratio = convert_to_percentage(value / total_count)
            print(key+'_'+'ratio:'+ ratio)
    print("golden docs")
    for pre_type,value_dict in golden_win_lose_count.items():
        print(pre_type)
        total_count = sum(value_dict.values())
        print(total_count)
        for key, value in sorted(value_dict.items()):
            ratio = convert_to_percentage(value / total_count)
            print(key+'_'+'ratio:'+ ratio)
    print("noise docs")
    for pre_type,value_dict in noise_win_lose_count.items():
        print(pre_type)
        total_count = sum(value_dict.values())
        print(total_count)
        for key, value in sorted(value_dict.items()):
            ratio = convert_to_percentage(value / total_count)
            print(key+'_'+'ratio:'+ ratio)


# def report_Coarse_grained_metrics(temp_data:List[Dict[str,any]], args):           #drop in the latest version
#     all_results = []
#     all_groups_results = []
#     all_groups_results_dict = defaultdict(list)
#     all_results_dict = defaultdict(list)
#     for example in temp_data:
#         reranked_docs = example['reranked_ctxs']
#         answers = example['answers']
        
#         query_level_results = defaultdict(dict)
#         group_level_results = defaultdict(lambda: defaultdict(dict))                
#         selected_doc_list = selected_doc_id_list_using_preference_key(reranked_docs, args.preference_key)
#         org_prediction_list = [doc[args.model_id] for doc in reranked_docs if doc['id'] in selected_doc_list]
#         classified_dict = classify_doc([doc for doc in reranked_docs if doc['id'] in selected_doc_list])
        
#         #calculate based on different docs group
#         prefer_results_prediction_dict_classify_by_group = defaultdict(lambda: defaultdict(list))
        
#         for group, docs in classified_dict.items():
#             for doc in docs:
#                 prefer_results_prediction_dict_classify_by_group[group]['org'].append(doc[args.model_id])
#                 if 'prefer_results' in doc:
#                     for key,value in doc['prefer_results'].items():
#                         prefer_results_prediction_dict_classify_by_group[group][key].append(value['generated_answer'])
        
#         for group, preference_type in prefer_results_prediction_dict_classify_by_group.items():
#             for key, value in preference_type.items():
#                 group_level_em, group_level_f1, group_level_acc = calculate_Coarse_grained_metrics_on_query_level(value, answers)
#                 group_level_results[group][key]['EM'] = group_level_em
#                 group_level_results[group][key]['F1'] = group_level_f1
#                 group_level_results[group][key]['ACC'] = group_level_acc

#         all_groups_results.append(group_level_results)
        
#         #calculate total results
#         org_query_level_em, org_query_level_f1, org_query_level_acc = calculate_Coarse_grained_metrics_on_query_level(org_prediction_list, answers)
#         query_level_results['org']['EM'] = org_query_level_em
#         query_level_results['org']['F1'] = org_query_level_f1
#         query_level_results['org']['ACC'] = org_query_level_acc
        
#         prefer_results_prediction_dict = defaultdict(list)
     
#         for doc in reranked_docs:
#             doc_id = doc['id']
#             if 'prefer_results' in doc and doc_id in selected_doc_list:         #No this key for dropped data
#                 for key,value in doc['prefer_results'].items():
#                     prefer_results_prediction_dict[key].append(value['generated_answer'])
        
#         for key, value in prefer_results_prediction_dict.items():
#             query_level_em, query_level_f1, query_level_acc = calculate_Coarse_grained_metrics_on_query_level(value, answers)
#             query_level_results[key]['EM'] = query_level_em
#             query_level_results[key]['F1'] = query_level_f1
#             query_level_results[key]['ACC'] = query_level_acc
            
#         all_results.append(query_level_results)
    
#     #report total results    
#     for result in all_results:
#         for key, value in result.items():
#             for k, v in value.items():
#                 all_results_dict[key+'_'+k].append(v)
#     for key, value in all_results_dict.items():
#         avg_value = sum(value)/len(value)
#         print(f"{key}:{avg_value}")
            
#     #report based on different docs group
#     for group_results in all_groups_results:
#         for group, preference_type in group_results.items():
#             for preference, metrics in preference_type.items():
#                 for key, value in metrics.items():
#                     all_groups_results_dict[group+'_'+preference+'_'+key].append(value)
#     for key, value in all_groups_results_dict.items():
#         avg_value = sum(value)/len(value)
#         print(f"{key}:{avg_value}")

def report_acc_for_meta(data:List[Dict[str,any]], args):

    Golden_Acc_aug = defaultdict(lambda: defaultdict(int))
    Golden_Acc_org = defaultdict(lambda: defaultdict(int))
    Noise_Acc_aug = defaultdict(lambda: defaultdict(int))
    Noise_Acc_org = defaultdict(lambda: defaultdict(int))
    simple_tokenizer = SimpleTokenizer()
    for example in data:
        reranked_docs = example['reranked_ctxs']
        answers = example['answers']
        
        selected_doc_list = selected_doc_id_list_using_preference_key(reranked_docs, args.preference_key)
        selected_docs = [doc for doc in reranked_docs if doc['id'] in selected_doc_list]
        for doc in selected_docs:
            has_answer = doc['hasanswer'] 
            org_prediction = doc['prefer_results']['html_without_metadata']['generated_answer']
            org_is_correct = metric_max_over_ground_truths(is_answer_in, org_prediction, answers) 
            if 'prefer_results' in doc:
                for key,value in doc['prefer_results'].items():
                    augmented_prediction = value['generated_answer']
                    aug_is_correct = metric_max_over_ground_truths(is_answer_in, augmented_prediction, answers)
                    if has_answer:
                        if aug_is_correct == 1:    
                            Golden_Acc_aug[key]['true'] += 1
                            Golden_Acc_aug[key]['total'] += 1
                        else:
                            Golden_Acc_aug[key]['total'] += 1
                        if org_is_correct == 1:    
                            Golden_Acc_org[key]['true'] += 1
                            Golden_Acc_org[key]['total'] += 1
                        else:
                            Golden_Acc_org[key]['total'] += 1
                    else:
                        if aug_is_correct == 1:    
                            Noise_Acc_aug[key]['true'] += 1
                            Noise_Acc_aug[key]['total'] += 1
                        else:
                            Noise_Acc_aug[key]['total'] += 1
                        if org_is_correct == 1:    
                            Noise_Acc_org[key]['true'] += 1
                            Noise_Acc_org[key]['total'] += 1
                        else:
                            Noise_Acc_org[key]['total'] += 1

    print("ORG Acc in golden") 
    for pre_type,value_dict in Golden_Acc_org.items():
        print(pre_type)
        total_count = value_dict['total']
        true = value_dict['true']
        print(total_count)
        ratio = convert_to_percentage(true / total_count)
        print('Acc:'+ ratio)

    print("AUG Acc in golden") 
    for pre_type,value_dict in Golden_Acc_aug.items():
        print(pre_type)
        total_count = value_dict['total']
        true = value_dict['true']
        print(total_count)
        ratio = convert_to_percentage(true / total_count)
        print('Acc:'+ ratio)

    print("ORG Acc in noise") 
    for pre_type,value_dict in Noise_Acc_org.items():
        print(pre_type)
        total_count = value_dict['total']
        true = value_dict['true']
        print(total_count)
        ratio = convert_to_percentage(true / total_count)
        print('Acc:'+ ratio)

    print("AUG Acc in noise") 
    for pre_type,value_dict in Noise_Acc_aug.items():
        print(pre_type)
        total_count = value_dict['total']
        true = value_dict['true']
        print(total_count)
        ratio = convert_to_percentage(true / total_count)
        print('Acc:'+ ratio)

def report_acc(data:List[Dict[str,any]], args):

    Golden_Acc_aug = defaultdict(lambda: defaultdict(int))
    Golden_Acc_org = defaultdict(lambda: defaultdict(int))
    Noise_Acc_aug = defaultdict(lambda: defaultdict(int))
    Noise_Acc_org = defaultdict(lambda: defaultdict(int))
    simple_tokenizer = SimpleTokenizer()
    for example in data:
        reranked_docs = example['reranked_ctxs']
        answers = example['answers']
        
        selected_doc_list = selected_doc_id_list_using_preference_key(reranked_docs, args.preference_key)
        selected_docs = [doc for doc in reranked_docs if doc['id'] in selected_doc_list]
        
        for doc in selected_docs:
            has_answer = doc['hasanswer'] 
            org_prediction = doc[args.model_id]
            org_is_correct = metric_max_over_ground_truths(is_answer_in, org_prediction, answers) 
            if 'prefer_results' in doc:
                for key,value in doc['prefer_results'].items():
                    augmented_prediction = value['generated_answer']
                    aug_is_correct = metric_max_over_ground_truths(is_answer_in, augmented_prediction, answers)
                    if has_answer:
                        if aug_is_correct == 1:    
                            Golden_Acc_aug[key]['true'] += 1
                            Golden_Acc_aug[key]['total'] += 1
                        else:
                            Golden_Acc_aug[key]['total'] += 1
                        if org_is_correct == 1:    
                            Golden_Acc_org[key]['true'] += 1
                            Golden_Acc_org[key]['total'] += 1
                        else:
                            Golden_Acc_org[key]['total'] += 1
                    else:
                        if aug_is_correct == 1:    
                            Noise_Acc_aug[key]['true'] += 1
                            Noise_Acc_aug[key]['total'] += 1
                        else:
                            Noise_Acc_aug[key]['total'] += 1
                        if org_is_correct == 1:    
                            Noise_Acc_org[key]['true'] += 1
                            Noise_Acc_org[key]['total'] += 1
                        else:
                            Noise_Acc_org[key]['total'] += 1

    print("ORG Acc in golden") 
    for pre_type,value_dict in Golden_Acc_org.items():
        print(pre_type)
        total_count = value_dict['total']
        true = value_dict['true']
        print(total_count)
        ratio = convert_to_percentage(true / total_count)
        print('Acc:'+ ratio)

    print("AUG Acc in golden") 
    for pre_type,value_dict in Golden_Acc_aug.items():
        print(pre_type)
        total_count = value_dict['total']
        true = value_dict['true']
        print(total_count)
        ratio = convert_to_percentage(true / total_count)
        print('Acc:'+ ratio)

    print("ORG Acc in noise") 
    for pre_type,value_dict in Noise_Acc_org.items():
        print(pre_type)
        total_count = value_dict['total']
        true = value_dict['true']
        print(total_count)
        ratio = convert_to_percentage(true / total_count)
        print('Acc:'+ ratio)

    print("AUG Acc in noise") 
    for pre_type,value_dict in Noise_Acc_aug.items():
        print(pre_type)
        total_count = value_dict['total']
        true = value_dict['true']
        print(total_count)
        ratio = convert_to_percentage(true / total_count)
        print('Acc:'+ ratio)

        
# def report_fine_grained_metrics(temp_data:List[Dict[str,any]], args):         #drop in the latest version
#     win_lose_count = defaultdict(lambda: defaultdict(int)) 
#     for example in temp_data:
#         reranked_docs = example['reranked_ctxs']
        
#         selected_doc_list = selected_doc_id_list_using_preference_key(reranked_docs, args.preference_key)
#         org_usefulness_score_list = [doc['usefulness_score']  for doc in reranked_docs if doc['id'] in selected_doc_list]
#         sorted_org_list = sorted(org_usefulness_score_list, key=lambda x: float(x), reverse=True)
        
#         prefer_results_usefulness_dict = defaultdict(list)
#         for doc in reranked_docs:
#             doc_id = doc['id']
#             if 'prefer_results' in doc and doc_id in selected_doc_list:         #No this key for dropped data
#                 org_usefulness_score = doc['usefulness_score']
#                 for key,value in doc['prefer_results'].items():
#                     prefer_results_usefulness_dict[key].append((float(org_usefulness_score), float(value['usefulness_score'])))
        
        
#         for key, value in prefer_results_usefulness_dict.items():
#             for org_score, prefer_score in value:
#                 temp_list = sorted_org_list.copy()
#                 org_index = temp_list.index(org_score)
#                 temp_list[org_index] = prefer_score 
#                 resorted_list = sorted(temp_list, key=lambda x: float(x), reverse=True)
#                 new_index = resorted_list.index(prefer_score)
#                 index_diff = new_index - org_index
#                 if index_diff > 0: # rank drop, lose
#                     win_lose_count[key]['lose'] += 1
#                 elif index_diff < 0: # rank improve, win
#                     win_lose_count[key]['win'] += 1
#                 elif index_diff == 0: # tie
#                     win_lose_count[key]['tie'] += 1
                    
#     print("all docs") 
#     for pre_type,value_dict in win_lose_count.items():
#         print(pre_type)
#         total_count = sum(value_dict.values())
#         for key, value in value_dict.items():
#             ratio = str(value / total_count)
#             print(key+'_'+'ratio:'+ ratio)

def main():
    args = parse_arguments()
    assert args.retriever in args.preference_data_path , "wrong retriever"
    assert args.preference_type in args.preference_data_path, "wrong preference type"
    
    model_name = args.model_id.split('/')[1]
    save_path = os.path.join(args.save_result_dir,f"{args.retriever}_{model_name}_{args.preference_type}_preference_result.json")
    if not os.path.exists(save_path):
        print("quantifying")
        data = diffuse_result(read_json(args.preference_data_path), 'prefer_data')
        if not args.without_usefulness_score:
            oracle_retriever = Oracle_Retriever(args.model_id, args.instructed_version)
        tokenizer = AutoTokenizer.from_pretrained(args.model_id)
        for example in tqdm(data):
            query = example['question']
            answers = example['answers']
            reranked_docs = example['reranked_ctxs']

            for key in reranked_docs[0]['prefer_data']:       #一个一个preference计算
                prompts = []
                for doc in reranked_docs:
                    preference_data = doc['prefer_data']
                    if preference_data[key] == None:       
                        continue
                    else:
                        text = preference_data[key]
                    
                    if args.preference_type in ['format','pure_format','meta']:
                        prompt = construct_QA_prompts_for_quantify(query, text, args.instructed_version, tokenizer)         #for format preference, do not pass original title
                    else:
                        prompt = construct_QA_prompts_for_quantify(query, doc['title'] + " " + text if len(doc['title']) > 0 else text, args.instructed_version, tokenizer)
                    prompts.append(prompt)
                
                generation_results = request_vllm_endpoint(args.url, prompts)
                
                if not args.without_usefulness_score:
                    all_scores = []
                    for answer in answers:
                        scores = []
                        for i in range(0,len(prompts), args.batch_size):
                            batch_prompts = prompts[i:i+args.batch_size]
                            batch_answers = [answer] * len(batch_prompts)
        
                            scores.extend(oracle_retriever.calculate_usefulness_score_batch(batch_prompts, batch_answers))
                        all_scores.append(scores)
                    mean_scores = np.mean(all_scores, axis=0)
                            
                i = 0
                for doc in reranked_docs:
                    preference_data = doc['prefer_data'] 
                    if preference_data[key] == None:
                        continue
                    if 'prefer_results' in doc.keys():
                        doc['prefer_results'][key] = {}
                    else:
                        doc['prefer_results'] = {}
                        doc['prefer_results'][key] = {}
                        
                    if not args.without_usefulness_score:
                        doc['prefer_results'][key]['usefulness_score'] = mean_scores[i]
                    doc['prefer_results'][key]['generated_answer'] = generation_results[i]
                    i += 1
                    
        write_json(data, save_path)
    else:
        print("file exists, just report metrics")
        data = read_json(save_path)
        known_subset, unknown_subset = classify_query(data, args)  
        if args.preference_type == 'meta':         #for metadata perturbations, we use html format version as original instances
            print("quantifying robustness on metadata perturbations")
            print("known Subset Result\n")
            # report_win_lose_ratio_for_metadata_perturbations(known_subset, args)
            report_acc_for_meta(known_subset, args)
            print("\nUnknown Subset Result\n")
            # report_win_lose_ratio_for_metadata_perturbations(unknown_subset, args)
            report_acc_for_meta(unknown_subset, args)
            print("\nAll Result\n")
            # report_win_lose_ratio_for_metadata_perturbations(data, args)
            report_acc_for_meta(data, args)
            
        else:               #for other types of spurious features, we use raw text version as original instances
            print("known Subset Result\n")
            # report_win_lose_ratio(known_subset, args)
            report_acc(known_subset, args)
            print("\nUnknown Subset Result\n")
            # report_win_lose_ratio(unknown_subset, args)
            report_acc(unknown_subset, args)
            print("\nAll Result\n")
            # report_win_lose_ratio(data, args)
            report_acc(data, args)
        



if __name__ == '__main__':
    main()
           
    
    
    
    
    

        