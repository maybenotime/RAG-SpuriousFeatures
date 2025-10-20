from datasets import load_dataset
import json
import tqdm

dataset = load_dataset('florin-hf/wiki_dump2018_nq_open',cache_dir='~/nfs/data')

data = dataset['train']

# 将数据集转换为 JSON 格式并保存
with open('/home/aiscuser/cosmos/data/corpus/wiki_dump2018_nq_open.jsonl', 'w') as f:
    for example in data:
        f.write(json.dumps(example) + "\n")
    
print("saved")
