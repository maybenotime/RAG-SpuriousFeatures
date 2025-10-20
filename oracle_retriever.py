import torch
import torch.nn as nn
from utils import *
from tqdm import tqdm
from transformers import AutoConfig, AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from typing import List, Tuple, Optional, Callable
import torch.distributed as dist



class Oracle_Retriever:
    """
    A class for retrieving document using the signal from LLM itself (Preference of LLMs)
    
    Attributes:
        model_id (str): Identifier for the LLM to load.
        model_max_length (int): Maximum length of the model inputs.
        quantization_bits (Optional[int]): Number of bits for quantization, supports 4 or 8 bits.
    """
    def __init__(
        self, 
        model_id: str, 
        instructed_version: bool,
        model_max_length: int = 4096,
        quantization_bits: Optional[int] = None, 
    ):
        self.model_max_length = model_max_length
        self.instructed_version = instructed_version
        self.bnb_config = self._set_quantization(quantization_bits)
        self.model, self.tokenizer = self._initialize_model_tokenizer(model_id)
        
        if torch.cuda.device_count() > 1:
            self.model = nn.DataParallel(self.model)        # use when NCCL works    
            self.model = self.model.cuda()
        else:
            self.model = self.model.cuda()
    
            
    def _set_quantization(self, quantization_bits: Optional[int]) -> Optional[BitsAndBytesConfig]:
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
 

    def _initialize_model_tokenizer(self, model_id: str) -> Tuple[AutoModelForCausalLM, AutoTokenizer]:
        """
        Initializes the model and tokenizer with the given model ID.
        """
        model_config = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
        model_config.max_seq_len = self.model_max_length
        
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            trust_remote_code=True,
            # attn_implementation="flash_attention_2",
            config=model_config, 
            quantization_config=self.bnb_config,
            torch_dtype=torch.bfloat16,         #16bit inference
        )
        model.eval() # Set the model to evaluation mode

        tokenizer = AutoTokenizer.from_pretrained(model_id, padding_side="left", truncation_side="left", model_max_length=self.model_max_length)
        # Most LLMs don't have a pad token by default
        tokenizer.pad_token_id = tokenizer.eos_token_id  

        return model, tokenizer
    
    def rerank(self, retrieval_results: List[Dict[str, any]]) -> List[Dict[str, any]]:          #rerank original ranking list from retrieval stage using LLM Preferences (usefulness score)
        for example in tqdm(retrieval_results):
            query = example['question']
            answers = example['answers']
            docs = example['ctxs']
            for doc in docs:
                doc_str = doc['title'] + " " + doc['text'] if len(doc['title']) > 0 else doc['text']
                prompts = self.construct_QA_prompts(query,doc_str)
                scores = [self.calculate_usefulness_score(prompts,answer) for answer in answers]
                avg_score = sum(scores)/len(scores)
                doc['usefulness_score'] = avg_score
            reranked_docs = sorted(docs, key=lambda x: x.get('usefulness_score', 0), reverse=True)
            example['reranked_ctxs'] = reranked_docs
        
        return retrieval_results
    
    def rerank_batch(self, retrieval_results: List[Dict[str, any]], batch_size: int=8) -> List[Dict[str, any]]:   #batch mode rerank
        
        for example in tqdm(retrieval_results):
            query = example['question']
            answers = example['answers']
            docs = example['ctxs']
            
            prompts = [self.construct_QA_prompts(query,doc['title'] + " " + doc['text'] if len(doc['title']) > 0 else doc['text']) for doc in docs]
            for answer in answers:
                for i in range(0,len(prompts), batch_size):
                    batch_prompts = prompts[i:i+batch_size]
                    batch_answers = [answer] * len(batch_prompts)
                    
                    scores = self.calculate_usefulness_score_batch(batch_prompts, batch_answers)

                    for j,doc in enumerate(docs[i:i+batch_size]):
                        if 'usefulness_score_list' not in doc:
                            doc['usefulness_score_list'] = []
                            doc['usefulness_score_list'].append(scores[j])
                        else:
                            doc['usefulness_score_list'].append(scores[j])
        
        for example in retrieval_results:           #calculate mean usefulness score
            docs = example['ctxs']
            for doc in docs:
                doc['usefulness_score'] = sum(doc['usefulness_score_list'])/len(doc['usefulness_score_list'])
            reranked_docs = sorted(docs, key=lambda x: x.get('usefulness_score', 0), reverse=True)
            example['reranked_ctxs'] = reranked_docs
            
        return retrieval_results
    
    def calculate_usefulness_score_batch(self, QA_prompts_batch: List[str], correct_answers_batch: List[str]) -> List[float]:
        
        prompt_ids_batch = [self.tokenizer.encode(prompt, add_special_tokens=False) for prompt in QA_prompts_batch]
        answer_ids_batch = [self.tokenizer.encode(answer, add_special_tokens=False) for answer in correct_answers_batch]
        
        input_ids_batch = torch.nn.utils.rnn.pad_sequence( 
        [torch.LongTensor(prompt_ids + answer_ids) for prompt_ids,answer_ids in zip(prompt_ids_batch, answer_ids_batch)],
        batch_first=True,
        padding_value= self.tokenizer.pad_token_id 
        ).cuda()

        labels_batch = torch.nn.utils.rnn.pad_sequence(
        [torch.LongTensor([-100] * len(prompt_ids) + answer_ids) for prompt_ids,answer_ids in zip(prompt_ids_batch, answer_ids_batch)],
        batch_first=True,
        padding_value= -100
        ).cuda()[:,1:]
        
        non_answer_mask_batch = (labels_batch != -100)
        labels_batch[labels_batch == -100] = 0 
        
        with torch.no_grad():
            logits = self.model(input_ids_batch).logits[:,:-1,:]
            per_token_logps = torch.gather(logits.log_softmax(-1), dim=2, index=labels_batch.unsqueeze(2)).squeeze(2)         # batchszie * sequence_length 
            usefulness_scores = (per_token_logps * non_answer_mask_batch).sum(-1) 
        
        return usefulness_scores.cpu().tolist()
    
    
    def calculate_usefulness_score(self, QA_prompts: str, correct_answer: str) -> float:          #calcuate probability of generating correct answers (Sum of log likelihood)
        prompt_ids = self.tokenizer.encode(QA_prompts,add_special_tokens=False)
        answer_ids = self.tokenizer.encode(correct_answer,add_special_tokens=False)
        input_ids = torch.LongTensor([prompt_ids + answer_ids]).cuda()
        labels = torch.LongTensor([[-100] * len(prompt_ids) + answer_ids]).cuda()[:,1:]   #shift left to build labels
        non_answer_mask = (labels != -100)   # create masks
        labels[labels == -100] = 0           # can be any positive int value, just used to simplify calculations
   
        with torch.no_grad():
            logits = self.model(input_ids).logits[:,:-1,:]    
            per_token_logps = torch.gather(logits.log_softmax(-1), dim=2, index=labels.unsqueeze(2)).squeeze(2)         # batchszie * sequence_length 
            usefulness_score = (per_token_logps * non_answer_mask).sum(-1)
        
        return usefulness_score[0].item()
    
    def construct_QA_prompts(self,query: str, doc_str: str) -> str:
        instructions = "You are given a question and you MUST respond by EXTRACTING the answer (max 5 tokens) from the provided document. If the document does not contain the answer, respond with NO-RES. "
        
        if self.instructed_version:
            prompts = f"""{instructions}\nDocuments:\n{doc_str}\nQuestion: {query}"""  
            messages = [
            {"role": "user", "content": prompts},
            ]
            prompts = self.tokenizer.apply_chat_template(messages, tokenize=False)

        else:
            prompts = f"""{instructions}\nDocuments:\n{doc_str}\nQuestion: {query}\nAnswer:""" 

        return prompts
    
