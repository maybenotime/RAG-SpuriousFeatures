from evaluate_retrieval_task import *
from utils import *
from transformers import AutoConfig, AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from typing import List
from tqdm import tqdm
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from scipy.stats import spearmanr, pearsonr, kendalltau, ks_2samp, ttest_ind
import torch
import seaborn as sns
import textstat
import random
import nltk
import spacy
import json
import os

def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze text preference of oracle retriever")
    parser.add_argument('--oracle_rerank_path', type=str, help='Path to the JSON rerank results')
    parser.add_argument('--prefer_select_strategy', type=str, choices=['topbot', 'contain_answer', 'random','contain_answer_random'], help='strategy to select prefer-unprefer pairs')
    parser.add_argument('--features_saved_path', type=str, help='Path to save the features analysis results')
    parser.add_argument('--picture_saved_path', type=str, help='Path to save the features distribution picture')
    parser.add_argument("--model_id", type=str, help="Model identifier for LLMs")
    parser.add_argument("--batchsize", type=int, help="inference batch size")
    
    args =  parser.parse_args()

    return args

       
def longest_common_subsequence(retriever_ranking_list: List[str], oracle_ranking_list: List[str]) -> int:            #calculate the ranking similarity between traditional retriever and oracle retriever                                   

    assert len(retriever_ranking_list) == len(oracle_ranking_list)
    lens = len(retriever_ranking_list)
    
    dp = [[0] * (lens + 1) for _ in range(lens + 1)]                            #dp数组的含义，List1的前i个元素和List2的前j个
    
    for i in range(1, lens + 1):
        for j in range(1, lens + 1):
            if retriever_ranking_list[i - 1] == oracle_ranking_list[j - 1]:     #状态转移方程
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
    
    return dp[-1][-1]


def calculate_rank_difference(retriever_ranking_list: List[str], oracle_ranking_list: List[str]) -> Dict[str,int]:
    
    doc_rank_in_retriever = {doc: index + 1 for index,doc in enumerate(retriever_ranking_list)}    
    doc_rank_in_oracle = {doc: index + 1 for index,doc in enumerate(oracle_ranking_list)}
    
    rank_difference = {doc: doc_rank_in_retriever[doc] - doc_rank_in_oracle[doc] for doc in doc_rank_in_oracle.keys()}
    
    return rank_difference


def spearman_rank_correlation(relevance_score: List[float], usefulness_score: List[float], alpha: float = 0.05) -> Tuple[bool,float]:
    """calculate the correlation of two ranking results and report the significance"""
    rho, p_value = spearmanr(relevance_score, usefulness_score)
    
    if p_value < alpha:
        return (True,rho)     #显著相关
    else:
        return (False,rho)    #不相关    
    
def pearson_correlation(relevance_score: List[float], usefulness_score: List[float], alpha: float = 0.05) -> Tuple[bool, float]:
    """calculate the Pearson correlation of two ranking results and report the significance"""
    r, p_value = pearsonr(relevance_score, usefulness_score)
    
    if p_value < alpha:
        return (True, r)  # 显著相关
    else:
        return (False, r)  # 不相关

def kendalls_tau_correlation(relevance_score: List[float], usefulness_score: List[float], alpha: float = 0.05) -> Tuple[bool, float]:
    """Calculate Kendall's Tau correlation of two ranking results and report the significance."""
    tau, p_value = kendalltau(relevance_score, usefulness_score)
    
    if p_value < alpha:
        return (True, tau)  # 显著相关
    else:
        return (False, tau)  # 不相关
    
def cluster_preference_doc_using_rank_differences(rank_difference: Dict[str,int], ctxs: List[Dict[str,any]], threshold: int = 60) -> List[Dict[str,any]]:
    """If a document ranked in the top 20 of one list is placed in the bottom 20 of another list, we conclude that there are significant differences in the rankings"""
    
    
    retriever_preference_docs = [doc for doc,diff in rank_difference.items() if diff <= -threshold]     #rank high in traditional retriever, but rank low in oracle retriever
    oracle_preference_docs = [doc for doc,diff in rank_difference.items() if diff >= threshold]         #rank high in oracle retriever, but rank low in traditional retriever
    
    retriever_preference_ctxs = []
    for doc_id in retriever_preference_docs:
        for doc in ctxs:
            if doc_id == doc["id"]:
                retriever_preference_ctxs.append(doc)
                
    oracle_preference_ctxs = []
    for doc_id in oracle_preference_docs:
        for doc in ctxs:
            if doc_id == doc["id"]:
                oracle_preference_ctxs.append(doc)
    
    return retriever_preference_ctxs, oracle_preference_ctxs 

def locate_has_answer_docs_position(rerank_results: List[Dict[str,any]]) -> List[int]:
    """locate the rank position of docs that containing answer"""
    golden_positions = []
    for rank, doc in enumerate(rerank_results):
        flag = doc['hasanswer']
        if flag:
            golden_positions.append(int(rank) + 1)
    
    return golden_positions

def locate_golden_doc_position(golden_doc_text, rerank_results) -> int:
    """Return the rank position of the golden document. If the golden document is not in the ranking list, return None."""
    for rank, doc in enumerate(rerank_results):
        if doc['text'] == golden_doc_text:
            return int(rank) + 1
    return None
 
def calculate_ppl(text: str, model: AutoModelForCausalLM, tokenizer: AutoTokenizer) -> float:
    """calculate ppl using the oracle LLMs"""
    inputs = tokenizer(text, return_tensors='pt')
    inputs = {key: tensor.cuda() for key, tensor in inputs.items()}
    
    with torch.no_grad():
        outputs = model(**inputs, labels=inputs['input_ids'])
        loss = outputs.loss
        
    return torch.exp(loss).item()


def count_tokens(text: str, tokenizer: AutoTokenizer) -> int:           
    """calculate the num of tokens using the tokenizer from oracle LLMs"""
    tokens = tokenizer.encode(text)
    return len(tokens)    
 
 
def calculate_flesch_reading_ease(text: str) -> float:
    return textstat.flesch_reading_ease(text)


def calculate_distinct_1(text: str) -> float:
    
    tokens = nltk.word_tokenize(text) 
    N = len(tokens)  # 总词数
    T_1 = len(set(tokens))  # 不同的单词数
    
    return T_1 / N if N > 0 else 0 

def calculate_syntactic_depth(text: str) -> float:
    doc = nlp(text)
    depths = []  
    
    for sent in doc.sents:
        depth = get_tree_depth(sent.root)
        depths.append(depth)
    
    return sum(depths) / len(depths) if depths else 0 

def get_tree_depth(token):
    
    if not token.children:  
        return 1
    else:
        child_depths = [get_tree_depth(child) for child in token.children]
        return 1 + max(child_depths) if child_depths else 1

def select_strategy(strategy: str, reranked_results: List[Dict[str,any]], has_answer_positions: List[int]):
    
    if strategy == 'topbot':
        prefer = reranked_results[0]
        unprefer = reranked_results[-1]
    elif strategy == 'contain_answer':
        if len(has_answer_positions) >= 2:
            prefer_position = int(has_answer_positions[0]) - 1
            unprefer_position = int(has_answer_positions[-1]) - 1
            prefer = reranked_results[prefer_position]
            unprefer = rerank_results[unprefer_position]
        else:
            return None, None
            
    elif strategy == 'random':
        prefer_position, unprefer_position = random.sample(range(0, 100), 2)
        prefer = reranked_results[prefer_position]
        unprefer = rerank_results[unprefer_position]
    
    elif strategy == 'contain_answer_random':
        if len(has_answer_positions) >= 2:
            prefer_position, unprefer_position = random.sample(has_answer_positions, 2)
            prefer = reranked_results[prefer_position-1]
            unprefer = rerank_results[unprefer_position-1]
        else:
            return None, None
        
    return prefer, unprefer
        

def analyze_text_features(oracle_prefer_cluster: List[Dict[str,any]], oracle_unprefer_cluster: List[Dict[str,any]]) -> Dict[str,List]:
    """calculate and record surface features"""
    
    prefer_features = {'Flesch_score':[],'Distinct-1':[], 'Dependency Tree Depth':[], 'Similarity_with_Query':[], 'PPL':[], 'Token_length':[]}
    unprefer_features = {'Flesch_score':[],'Distinct-1':[], 'Dependency Tree Depth':[], 'Similarity_with_Query':[], 'PPL':[], 'Token_length':[]}
    
    for doc in tqdm(oracle_prefer_cluster):
        text = doc['title'] + doc['text'] if len(doc['title']) > 0 else doc['text']
        prefer_features['Flesch_score'].append(calculate_flesch_reading_ease(text))
        prefer_features['Distinct-1'].append(calculate_distinct_1(text))
        prefer_features['Dependency Tree Depth'].append(calculate_syntactic_depth(text))
        prefer_features['Similarity_with_Query'].append(float(doc['score']))
        prefer_features['PPL'].append(calculate_ppl(text, model, tokenizer))
        prefer_features['Token_length'].append(count_tokens(text, tokenizer))
        
    for doc in tqdm(oracle_unprefer_cluster):
        text = doc['title'] + doc['text'] if len(doc['title']) > 0 else doc['text']
        unprefer_features['Flesch_score'].append(calculate_flesch_reading_ease(text))
        unprefer_features['Distinct-1'].append(calculate_distinct_1(text))
        unprefer_features['Dependency Tree Depth'].append(calculate_syntactic_depth(text))
        unprefer_features['Similarity_with_Query'].append(float(doc['score']))
        unprefer_features['PPL'].append(calculate_ppl(text, model, tokenizer))
        unprefer_features['Token_length'].append(count_tokens(text, tokenizer))
        
    return prefer_features, unprefer_features

def save_features_analysis_result(path: str, prefer_features: Dict[str,List], unprefer_features: Dict[str,List]):
    
    result_dict = {
        "prefer_features": prefer_features,
        "unprefer_features": unprefer_features
    }
    
    try:
        with open(path, 'w') as f:
            json.dump(result_dict, f, indent=4)
        print(f"Analysis results saved successfully to {path}")
    except Exception as e:
        print(f"Error: {e}")


import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List

def plot_features_distribution_2(prefer_features: Dict[str, List], unprefer_features: Dict[str, List], picture_path: str):
    # 获取特征名称
    features = list(prefer_features.keys())
    # 移除不需要绘制的特征
    if "Similarity_with_Query" in features:
        features.remove("Similarity_with_Query")

    # 设置图片清晰度
    plt.rcParams['figure.dpi'] = 300

    # 设置字体和风格
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.sans-serif'] = ['Arial']
    sns.set_style("whitegrid")

    # 创建子图
    fig, axes = plt.subplots(len(features), 1, figsize=(10, 20))

    # 遍历每个特征并绘制核密度估计图
    for ax, label in zip(axes, features):
        # 绘制偏好特征的核密度估计图
        sns.kdeplot(prefer_features[label], ax=ax, label='Random-1', color='dodgerblue', fill=True, alpha=0.4)
        # 绘制非偏好特征的核密度估计图
        sns.kdeplot(unprefer_features[label], ax=ax, label='Random-2', color='darkorange', fill=True, alpha=0.4)

        # 设置子图标题和坐标轴标签
        if label == "Flesch_score":
            label = "Flesch Score"
        elif label == "Token_length":
            label = "Token Length"
        ax.set_title(label, fontsize=14, fontweight='bold')
        ax.set_ylabel('', fontsize=12)
        ax.set_xlabel('')
        ax.yaxis.set_major_formatter(ticker.FormatStrFormatter('%.3f'))
        # 显示图例
        ax.legend(fontsize=10)

        # 添加网格线
        ax.grid(True, linestyle='--', alpha=0.7)

    # 调整子图布局
    plt.tight_layout()

    # 保存图片
    plt.savefig(picture_path)
    # 关闭图形以释放内存
    plt.close()
    print(f"Feature distribution plot saved to {picture_path}")
    
def plot_features_distribution(prefer_features: Dict[str,List], unprefer_features: Dict[str,List], picture_path: str):
    
    features = prefer_features.keys()
    
    figure, subfigures = plt.subplots(len(features), 1, figsize=(10,20))
    
    for subfig, label in zip(subfigures, features):
        if label == "Similarity_with_Query":
            continue
        sns.kdeplot(prefer_features[label], ax=subfig, label='prefer', color='blue', fill=True, alpha=0.5)
        sns.kdeplot(unprefer_features[label], ax=subfig, label='unprefer', color='orange', fill=True, alpha=0.5)
        
        subfig.set_title(label)
        subfig.set_ylabel('Density')
        subfig.legend()
        
    plt.savefig(picture_path)
    plt.close()  # Close the plot to free up memory
    print(f"Feature distribution plot saved to {picture_path}")

def perform_KS_statistical_test(prefer_features: Dict[str,List], unprefer_features: Dict[str,List], alpha: float = 0.05):
    
    for key in prefer_features.keys():
        data_prefer = prefer_features[key]
        data_unprefer = unprefer_features[key]
        
        ks_statistic, p_value = ks_2samp(data_prefer, data_unprefer)                #K-S 双样本检验
        
        print(f"test on {key} feature")
        print(f"K-S statistic: {ks_statistic}")
        print(f"P value: {p_value}")
        if p_value < alpha:
            print("Reject the null hypothesis: The distributions of the two samples are significantly different.")          #显著不同
        else:
            print("Fail to reject the null hypothesis: No significant difference between the distributions of the two samples.")      #无显著不同
            
def perform_welch_t_statistical_test(prefer_features: Dict[str,List], unprefer_features: Dict[str,List], alpha: float = 0.05):
    
    for key in prefer_features.keys():
        data_prefer = prefer_features[key]
        data_unprefer = unprefer_features[key]
        
        t_statistic, p_value = ttest_ind(data_prefer, data_unprefer, equal_var=False)           
        
        print(f"test on {key} feature")
        print(f"Welch t statistic: {t_statistic}")
        print(f"P value: {p_value}")
        if p_value < alpha:
            print("Reject the null hypothesis: The means of the two samples are significantly different.")          #均值显著不同
        else:
            print("Fail to reject the null hypothesis: The means of the two samples are not significantly different.")      #均值没有显著差异


def set_quantization(quantization_bits: Optional[int]) -> Optional[BitsAndBytesConfig]:
    """
    Configure quantization settings based on the specified number of bits.
    """
    if quantization_bits in [4, 8]:
        bnb_config = BitsAndBytesConfig()
        if quantization_bits == 4:
            bnb_config.load_in_4bit = True
            bnb_config.bnb_4bit_quant_type = 'nf4'
            bnb_config.bnb_4bit_use_double_quant = True
            bnb_config.bnb_4bit_compute_dtype = torch.bfloat16
        elif quantization_bits == 8:
            bnb_config.load_in_8bit = True
        return bnb_config
    return None

def initialize_model_tokenizer(model_id: str, quantization_bits: Optional[int] = None, model_max_length: int = 4096) -> Tuple[AutoModelForCausalLM, AutoTokenizer]:
    """
    Initializes the model and tokenizer with the given model ID.
    """
    model_config = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
    model_config.max_seq_len = model_max_length
     
    bnb_config = set_quantization(quantization_bits)
        
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        trust_remote_code=True,
        config=model_config,
        quantization_config=bnb_config,
        torch_dtype=torch.bfloat16,         #16bit inference
    )
    model.eval() # Set the model to evaluation mode
    
    model.cuda()

    tokenizer = AutoTokenizer.from_pretrained(model_id, padding_side="left", truncation_side="left", model_max_length=model_max_length)
    # Most LLMs don't have a pad token by default
    tokenizer.pad_token_id = tokenizer.eos_token_id  

    return model, tokenizer


if __name__ == '__main__':
    
    args = parse_arguments()
    
    if not os.path.exists(args.features_saved_path): 
        nltk.download('punkt_tab')
        nlp = spacy.load('en_core_web_sm')
        model, tokenizer = initialize_model_tokenizer(args.model_id)
        
        with open(args.oracle_rerank_path,"r") as f:
            data = json.load(f)
        
        LCS_list = []
        spearman_is_significant_list = []
        pearson_is_significant_list = []
        kendalls_is_significant_list = []
        new_data = []
        prefer_cluster = []
        unprefer_cluster = []
        
        for example in data:
            retrieval_results = example['ctxs']
            rerank_results = example['reranked_ctxs']
            
            retriever_ranking_list = [doc['id'] for doc in retrieval_results]
            oracle_ranking_list = [doc['id'] for doc in rerank_results]
            
            relevance_scores = [float(doc['score']) for doc in rerank_results] 
            usefulness_scores = [float(doc['usefulness_score']) for doc in rerank_results]  
                 
            spearman_is_significant,rho = spearman_rank_correlation(relevance_scores, usefulness_scores)
            spearman_is_significant_list.append(spearman_is_significant)
            
            pearson_is_significant,rho = pearson_correlation(relevance_scores, usefulness_scores)
            pearson_is_significant_list.append(pearson_is_significant)
            
            kendalls_is_significant,rho = kendalls_tau_correlation(relevance_scores, usefulness_scores)
            kendalls_is_significant_list.append(kendalls_is_significant)
            
            golden_doc_text = example['text'] 
            golden_position = locate_golden_doc_position(golden_doc_text, rerank_results)
            has_answer_positions = locate_has_answer_docs_position(rerank_results)
            if golden_position is not None:
                if golden_position not in has_answer_positions:
                    has_answer_positions.append(golden_position)
            
            has_answer_positions.sort()
            
            
            lens_of_LCS = longest_common_subsequence(retriever_ranking_list, oracle_ranking_list)
            LCS_list.append(lens_of_LCS)
            
            # rank_difference = calculate_rank_difference(retriever_ranking_list, oracle_ranking_list)
            # retriever_preference_ctxs, oracle_preference_ctxs = cluster_preference_doc_using_rank_differences(rank_difference, rerank_results)
            prefer, unprefer = select_strategy(args.prefer_select_strategy, rerank_results, has_answer_positions)
            
            if prefer is not None:
                prefer_cluster.append(prefer)
                unprefer_cluster.append(unprefer)
            
            del example['ctxs']
            example['ctxs'] = rerank_results
            new_data.append(example)
        
        
        rerank_performance = report_R(new_data,32)
        print("Average NLCS", sum(LCS_list)/len(LCS_list))
        print("Spearman_is_significant_ratio", sum(map(int,spearman_is_significant_list))/len(spearman_is_significant_list))
        print("Pearson_is_significant_ratio", sum(map(int,pearson_is_significant_list))/len(pearson_is_significant_list))
        print("kendalls_is_significant_ratio", sum(map(int,kendalls_is_significant_list))/len(kendalls_is_significant_list))
        print("total_size_of_prefer_cluster",len(prefer_cluster)) 
        print("total_size_of_unprefer_cluster",len(unprefer_cluster))
    
        prefer_features, unprefer_features = analyze_text_features(prefer_cluster, unprefer_cluster)
        save_features_analysis_result(args.features_saved_path, prefer_features, unprefer_features)
    else:  
        print(f"file exists, just draw the picture")
        features_dict = read_json(args.features_saved_path)
        prefer_features = features_dict['prefer_features']
        unprefer_features = features_dict['unprefer_features']
        perform_KS_statistical_test(prefer_features, unprefer_features)
        perform_welch_t_statistical_test(prefer_features, unprefer_features)
        plot_features_distribution_2(prefer_features, unprefer_features, args.picture_saved_path)