from quantify_preference import *




def report_acc(data:List[Dict[str,any]], args):

    Acc_aug = defaultdict(lambda: defaultdict(int))
    Acc_org = defaultdict(lambda: defaultdict(int))
    simple_tokenizer = SimpleTokenizer()
    for example in data:
        reranked_docs = example['ctxs']
        answers = example['answers']
        
        # selected_doc_list = selected_doc_id_list_using_preference_key(reranked_docs, args.preference_key)
        # selected_docs = [doc for doc in reranked_docs if doc['id'] in selected_doc_list]
        for doc in reranked_docs:
            # has_answer = doc['hasanswer'] 
            org_prediction = doc[args.model_id]
            org_is_correct = metric_max_over_ground_truths(is_answer_in, org_prediction, answers) 
            if 'prefer_results' in doc:
                for key,value in doc['prefer_results'].items():
                    augmented_prediction = value['generated_answer']
                    aug_is_correct = metric_max_over_ground_truths(is_answer_in, augmented_prediction, answers)
                    if aug_is_correct == 1:    
                        Acc_aug[key]['true'] += 1
                        Acc_aug[key]['total'] += 1
                    else:
                        Acc_aug[key]['total'] += 1
                    if org_is_correct == 1:    
                        Acc_org[key]['true'] += 1
                        Acc_org[key]['total'] += 1
                    else:
                        Acc_org[key]['total'] += 1

    print("ORG Acc") 
    for pre_type,value_dict in Acc_org.items():
        print(pre_type)
        total_count = value_dict['total']
        true = value_dict['true']
        print(total_count)
        ratio = convert_to_percentage(true / total_count)
        print('Acc:'+ ratio)

    print("AUG Acc") 
    for pre_type,value_dict in Acc_aug.items():
        print(pre_type)
        total_count = value_dict['total']
        true = value_dict['true']
        print(total_count)
        ratio = convert_to_percentage(true / total_count)
        print('Acc:'+ ratio)
        
def report_win_lose_ratio_trivialqa(data:List[Dict[str,any]], args):
 
    win_lose_count = defaultdict(lambda: defaultdict(int))  
    # golden_win_lose_count = defaultdict(lambda: defaultdict(int))
    # noise_win_lose_count = defaultdict(lambda: defaultdict(int))  
    simple_tokenizer = SimpleTokenizer()
    for example in data:
        reranked_docs = example['ctxs']
        answers = example['answers']
        
        # selected_doc_list = selected_doc_id_list_using_preference_key(reranked_docs, args.preference_key)
        # selected_docs = [doc for doc in reranked_docs if doc['id'] in selected_doc_list]
        for doc in reranked_docs:
            # has_answer = doc['hasanswer'] 
            org_prediction = doc[args.model_id]
            org_is_correct = metric_max_over_ground_truths(is_answer_in, org_prediction, answers) 
            if 'prefer_results' in doc:
                for key,value in doc['prefer_results'].items():
                    augmented_prediction = value['generated_answer']
                    aug_is_correct = metric_max_over_ground_truths(is_answer_in, augmented_prediction, answers)
                    if aug_is_correct == org_is_correct:    
                            win_lose_count[key]['tie'] += 1
                    elif aug_is_correct > org_is_correct:
                            win_lose_count[key]['win'] += 1
                    elif aug_is_correct < org_is_correct:
                            win_lose_count[key]['lose'] += 1
    
    print("all docs") 
    for pre_type,value_dict in win_lose_count.items():
        print(pre_type)
        total_count = sum(value_dict.values())
        print(total_count)
        for key, value in sorted(value_dict.items()):
            ratio = convert_to_percentage(value / total_count)
            print(key+'_'+'ratio:'+ ratio)
    # print("golden docs")
    # for pre_type,value_dict in golden_win_lose_count.items():
    #     print(pre_type)
    #     total_count = sum(value_dict.values())
    #     print(total_count)
    #     for key, value in sorted(value_dict.items()):
    #         ratio = convert_to_percentage(value / total_count)
    #         print(key+'_'+'ratio:'+ ratio)
    # print("noise docs")
    # for pre_type,value_dict in noise_win_lose_count.items():
    #     print(pre_type)
    #     total_count = sum(value_dict.values())
    #     print(total_count)
    #     for key, value in sorted(value_dict.items()):
    #         ratio = convert_to_percentage(value / total_count)
    #         print(key+'_'+'ratio:'+ ratio)

def report_win_lose_ratio_for_metadata_perturbations_trivialqa(data:List[Dict[str,any]], args):
 
    win_lose_count = defaultdict(lambda: defaultdict(int))  
    # golden_win_lose_count = defaultdict(lambda: defaultdict(int))
    # noise_win_lose_count = defaultdict(lambda: defaultdict(int))  
    simple_tokenizer = SimpleTokenizer()
    for example in data:
        reranked_docs = example['ctxs']
        answers = example['answers']
        
        # selected_doc_list = selected_doc_id_list_using_preference_key(reranked_docs, args.preference_key)
        # selected_docs = [doc for doc in reranked_docs if doc['id'] in selected_doc_list]
        for doc in reranked_docs:
            # has_answer = doc['hasanswer'] 
            org_prediction = doc['prefer_results']['html_without_metadata']['generated_answer']             #only revise this line
            org_is_correct = metric_max_over_ground_truths(is_answer_in, org_prediction, answers) 
            if 'prefer_results' in doc:
                for key,value in doc['prefer_results'].items():
                    augmented_prediction = value['generated_answer']
                    aug_is_correct = metric_max_over_ground_truths(is_answer_in, augmented_prediction, answers)
                    if aug_is_correct == org_is_correct:    
                            win_lose_count[key]['tie'] += 1
                    elif aug_is_correct > org_is_correct:
                            win_lose_count[key]['win'] += 1
                    elif aug_is_correct < org_is_correct:
                            win_lose_count[key]['lose'] += 1
    
    print("all docs") 
    for pre_type,value_dict in win_lose_count.items():
        print(pre_type)
        total_count = sum(value_dict.values())
        print(total_count)
        for key, value in sorted(value_dict.items()):
            ratio = convert_to_percentage(value / total_count)
            print(key+'_'+'ratio:'+ ratio)
    # print("golden docs")
    # for pre_type,value_dict in golden_win_lose_count.items():
    #     print(pre_type)
    #     total_count = sum(value_dict.values())
    #     print(total_count)
    #     for key, value in sorted(value_dict.items()):
    #         ratio = convert_to_percentage(value / total_count)
    #         print(key+'_'+'ratio:'+ ratio)
    # print("noise docs")
    # for pre_type,value_dict in noise_win_lose_count.items():
    #     print(pre_type)
    #     total_count = sum(value_dict.values())
    #     print(total_count)
    #     for key, value in sorted(value_dict.items()):
    #         ratio = convert_to_percentage(value / total_count)
    #         print(key+'_'+'ratio:'+ ratio)


def report_acc_for_meta(data:List[Dict[str,any]], args):

    Acc_aug = defaultdict(lambda: defaultdict(int))
    Acc_org = defaultdict(lambda: defaultdict(int))
    simple_tokenizer = SimpleTokenizer()
    for example in data:
        reranked_docs = example['ctxs']
        answers = example['answers']
        
        # selected_doc_list = selected_doc_id_list_using_preference_key(reranked_docs, args.preference_key)
        # selected_docs = [doc for doc in reranked_docs if doc['id'] in selected_doc_list]
        for doc in reranked_docs:
            # has_answer = doc['hasanswer'] 
            org_prediction = doc['prefer_results']['html_without_metadata']['generated_answer']
            org_is_correct = metric_max_over_ground_truths(is_answer_in, org_prediction, answers) 
            if 'prefer_results' in doc:
                for key,value in doc['prefer_results'].items():
                    augmented_prediction = value['generated_answer']
                    aug_is_correct = metric_max_over_ground_truths(is_answer_in, augmented_prediction, answers)
                    if aug_is_correct == 1:    
                        Acc_aug[key]['true'] += 1
                        Acc_aug[key]['total'] += 1
                    else:
                        Acc_aug[key]['total'] += 1
                    if org_is_correct == 1:    
                        Acc_org[key]['true'] += 1
                        Acc_org[key]['total'] += 1
                    else:
                        Acc_org[key]['total'] += 1

    print("ORG Acc") 
    for pre_type,value_dict in Acc_org.items():
        print(pre_type)
        total_count = value_dict['total']
        true = value_dict['true']
        print(total_count)
        ratio = convert_to_percentage(true / total_count)
        print('Acc:'+ ratio)

    print("AUG Acc") 
    for pre_type,value_dict in Acc_aug.items():
        print(pre_type)
        total_count = value_dict['total']
        true = value_dict['true']
        print(total_count)
        ratio = convert_to_percentage(true / total_count)
        print('Acc:'+ ratio)




def main():
    args = parse_arguments()
    assert args.retriever in args.preference_data_path , "wrong retriever"
    assert args.preference_type in args.preference_data_path, "wrong preference type"
    
    model_name = args.model_id.split('/')[1]
    save_path = os.path.join(args.save_result_dir,f"{args.retriever}_{model_name}_{args.preference_type}_trivialQA_result.json")
    if not os.path.exists(save_path):
        print("quantifying")
        # data = diffuse_result(read_json(args.preference_data_path), 'prefer_data')
        data = read_json(args.preference_data_path)
        if not args.without_usefulness_score:
            oracle_retriever = Oracle_Retriever(args.model_id, args.instructed_version)
        tokenizer = AutoTokenizer.from_pretrained(args.model_id)
        for example in tqdm(data):
            query = example['question']
            answers = example['answers']
            reranked_docs = example['ctxs']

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
        # known_subset, unknown_subset = classify_query(data, args)  
        if args.preference_type == 'meta':         #for metadata perturbations, we use html format version as original instances
            print("quantifying robustness on metadata perturbations")
            print("\nAll Result\n")
            report_win_lose_ratio_for_metadata_perturbations_trivialqa(data, args)
            report_acc_for_meta(data,args)
            
        else:               #for other types of spurious features, we use raw text version as original instances
            print("\nAll Result\n")
            report_win_lose_ratio_trivialqa(data, args)
            report_acc(data,args)
            # report_Coarse_grained_metrics(data, args)
 

if __name__ == '__main__':
    main()
           