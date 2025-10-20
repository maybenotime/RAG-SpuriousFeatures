import sys
import vllm
import os
print(f"Version of VLLM: vllm {vllm.__version__}")
from vllm import LLM, SamplingParams
from flask import Flask, request, jsonify
from utils import *
"""deploy LLM for inference using vllm """



def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Use vllm to inference")
    parser.add_argument("--model_id", type=str, help="Model identifier for LLMs")
    parser.add_argument("--tensor_parallel_size", type=int, help="nums of gpu to load LLMs")
    parser.add_argument("--port", type=int, help="port used to deploy inference service")

    args =  parser.parse_args()

    return args

def create_app():
    app = Flask(__name__)

    @app.route('/generate', methods=['POST'])
    def generate():
        request_data = request.json
        prompts = request_data['prompt']
        max_tokens = request_data.get('max_tokens', 64)
        temperature = request_data.get('temperature', 0.1)
        top_p = request_data.get('top_p', 0.9)
        logprobs = request_data.get('logprobs', None)

        sampling_params = SamplingParams(temperature=temperature, top_p=top_p, logprobs=logprobs, max_tokens=max_tokens)
        outputs = llm.generate(prompts=prompts, sampling_params=sampling_params)

        results = []
        for output in outputs:
            text_result = output.outputs[0].text
            print(text_result)
            results.append(text_result)

        return jsonify(results)
    
    return app

    



if __name__ == '__main__':
    global llm
    
    seed_everything(42)
    args = parse_arguments()
    
    llm = LLM(
        model=args.model_id,
        tensor_parallel_size=args.tensor_parallel_size,  # 多卡张量并行c
        trust_remote_code=True,
        dtype=torch.bfloat16,  
        max_num_batched_tokens=120000,  # 每批次最多处理的token数
        gpu_memory_utilization=0.95,  # GPU内存利用率限制
        disable_custom_all_reduce=True,  # 禁用自定义的all_reduce操作
        )
    
    app = create_app()
    
    app.run(host='0.0.0.0', port=args.port)