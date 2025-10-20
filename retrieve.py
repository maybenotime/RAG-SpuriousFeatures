from retriever import *
from search import *
from evaluate_retrieval_task import *
from oracle_retriever import Oracle_Retriever

"""retrieve using traditional retriever"""

dataset_name2path = {
    "NQ": {
        "data_path": '../test_data/test_dataset.json',
    },
}




def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Use retriever to search results and rerank it with oracle retriever")
    parser.add_argument('--corpus_path', type=str, help='Path to the JSON corpus data')
    parser.add_argument('--faiss_dir', type=str, help='Directory containing FAISS index data')
    parser.add_argument('--use_index_on_gpu', type=str2bool, help='Flag to use index on GPU')
    parser.add_argument('--gpu_ids', nargs='+', type=int, help='GPU IDs for indexing, required if --use_index_on_gpu is set')
    parser.add_argument('--vector_size', type=int, default=768, help='Size of the vectors to be indexed')
    parser.add_argument('--idx_type', type=str, default='IP', help='Index type (IP for Inner Product)')
    parser.add_argument('--dataset', type=str, default='NQ', help='Dataset used for evaluation')
    parser.add_argument('--encoder_id', type=str, default='facebook/contriever', help='Model identifier for the encoder')
    parser.add_argument('--encoder_device_id', type=int, help='Specify which GPU the load encoder should be assigned to')
    parser.add_argument('--max_length_encoder', type=int, default=512, help='Maximum sequence length for the encoder')
    parser.add_argument('--normalize_embeddings', type=str2bool, default=False, help='Whether to normalize embeddings')
    parser.add_argument('--lower_case', type=str2bool, default=False, help='Whether to lower case the query text')
    parser.add_argument('--do_normalize_text', type=str2bool, default=True, help='Whether to normalize the query text')
    parser.add_argument('--top_docs', type=int, default=100, help='Number of documents to retrieve from similarity search')
    parser.add_argument('--output_dir', type=str, default='/data/experiment_results', help='Output directory for saving search results')
    parser.add_argument('--prefix_name', type=str, default='contriever', help='Initial part of the name of the saved search results')
    parser.add_argument('--batchsize', type=int, default=512, help='Batch size for encoding queries')
    parser.add_argument('--query_batchsize', type=int, default=128, help='Batch size for FAISS search operations')
    parser.add_argument("--num_workers", type=int, default=64, help="Number of parallel processes to check results")
    
    args =  parser.parse_args()

    return args



if __name__ == '__main__':
    seed_everything(42)
    args = parse_arguments()
    
    print(f'Now eval on {args.dataset}')
    
    queries, query_dicts = load_queries(dataset_name2path[args.dataset]['data_path'])
    print("Query loaded")
    
    index = initialize_index(args.faiss_dir,args.use_index_on_gpu,args.gpu_ids,args.idx_type,args.vector_size)
    print("Index loaded")
    
    retriever = initialize_retriever(args.encoder_id,args.max_length_encoder,args.normalize_embeddings,args.lower_case,args.do_normalize_text,args.encoder_device_id)
    print("Retriever loaded")
    
    query_embeddings = embedding_queries(retriever,queries,args.batchsize)
    
    print("Searching...")
    search_results = search_grounding_data(args.use_index_on_gpu,index,query_embeddings,args.top_docs,args.query_batchsize)
    print("Searching done")

    print("Saving...")
    saved_results = combine_search_results_with_queries(args.corpus_path,search_results,query_dicts)
    has_answer_label = report_R(saved_results,args.num_workers)
    add_hasanswer_label(saved_results,has_answer_label)
    save_search_results(args.output_dir, args.prefix_name, args.idx_type, args.dataset, args.top_docs, saved_results)
    

