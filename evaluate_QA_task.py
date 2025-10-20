import json
import collections
import argparse
from typing import List, Tuple
from utils import *
from normalize_answers import *

def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate predictions on NQ dataset")
    parser.add_argument('--oracle_rerank_path', type=str, help='Path to save the JSON oracle reranked results with generated answer')
    parser.add_argument('--model_id', type=str, help='Evaluate the performance of a given LLM on NQ dataset')
    parser.add_argument('--retriever_or_oracle', type=str, help='Input "retriever" or "oracle" to choose different ranking results')
    args =  parser.parse_args()

    return args


def f1_score(prediction: str, ground_truth: str) -> float:
    """
    Compute the F1 score between the predicted answer and the ground truth.
    """
    prediction_tokens = normalize_answer(prediction).split()
    ground_truth_tokens = normalize_answer(ground_truth).split()
    common = collections.Counter(prediction_tokens) & collections.Counter(ground_truth_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0
    precision = 1.0 * num_same / len(prediction_tokens)
    recall = 1.0 * num_same / len(ground_truth_tokens)
    f1 = (2 * precision * recall) / (precision + recall)
    return f1

def is_answer_in(prediction: str, ground_truth: str) -> bool:
    normalized_prediction = normalize_answer(prediction)
    normalized_ground_truth = normalize_answer(ground_truth)
    
    if normalized_ground_truth in normalized_prediction:
            return True
    return False

def exact_match_score(prediction: str, ground_truth: str) -> bool:
    """
    Returns whether the normalized prediction exactly matches the normalized ground truth.
    """
    return normalize_answer(prediction) == normalize_answer(ground_truth)
    


def metric_max_over_ground_truths(metric_fn, prediction: str, ground_truths: List[str]) -> float:
    """
    Return the maximum value of metric_fn over all ground truths.
    """
    scores_for_ground_truths = [metric_fn(prediction, ground_truth) for ground_truth in ground_truths]
    return max(scores_for_ground_truths)


def evaluate_nq(data: List[Dict[str, any]], model_name: str, retriever_or_oracle: str) -> Tuple[float, float]:
    """    
    Returns:
    - f1 (float): The average F1 score over all examples.
    - exact_match (float): The exact match score (accuracy) over all examples.
    """
    f1 = exact_match = accuracy = 0
    
    for example in data:
        ground_truths = example['answers']
        
        if retriever_or_oracle == 'retriever':
            top_1_doc = example['ctxs'][0]
        elif retriever_or_oracle == 'oracle':
            top_1_doc = example['reranked_ctxs'][0]
        
        prediction = top_1_doc[model_name]

        exact_match += metric_max_over_ground_truths(exact_match_score, prediction, ground_truths)
        f1 += metric_max_over_ground_truths(f1_score, prediction, ground_truths)
        accuracy += metric_max_over_ground_truths(is_answer_in, prediction, ground_truths)
        
    exact_match = 100.0 * exact_match / len(data)
    f1 = 100.0 * f1 / len(data)
    accuracy = 100.0 * accuracy/len(data)

    return exact_match, f1, accuracy


if __name__ == "__main__":
    args = parse_arguments()

    data = read_json(args.oracle_rerank_path)
    exact_match, f1, accuracy = evaluate_nq(data, args.model_id, args.retriever_or_oracle)
    print(f"Exact Match : {exact_match:.2f}")
    print(f"F1 Score: {f1:.2f}")
    print(f"Accuracy: {accuracy:.2f}")