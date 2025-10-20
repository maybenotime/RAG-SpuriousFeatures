from utils import *
from search import *
from oracle_retriever import Oracle_Retriever
import torch.distributed as dist

"""use oracle retriever to rerank original retrieval results"""

def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Use retriever to search results and rerank it with oracle retriever")
    parser.add_argument('--saved_path', type=str, help='Path to the JSON original retrieval results')
    parser.add_argument('--oracle_rerank_path', type=str, help='Path to the JSON rerank results')
    parser.add_argument("--model_id", type=str, help="Model identifier for LLMs")
    parser.add_argument("--instructed_version", type=str2bool, help="identify base model and instruct model to choose suitable prompt template")
    parser.add_argument("--batch_size", type=int, help="inference batch size")

    args =  parser.parse_args()

    return args



if __name__ == '__main__':
    seed_everything(42)
    args = parse_arguments()
    print(args)
    print("Reranking...")
    saved_results = read_json(args.saved_path)
    preference_retriever = Oracle_Retriever(args.model_id, args.instructed_version)
    
    if args.batch_size == 1:
        saved_results = preference_retriever.rerank(saved_results)          #add reranked results to saved_results
        write_json(saved_results,args.oracle_rerank_path)
    else:               #when batch_size > 1
        saved_results = preference_retriever.rerank_batch(saved_results, args.batch_size)
        write_json(saved_results,args.oracle_rerank_path)

