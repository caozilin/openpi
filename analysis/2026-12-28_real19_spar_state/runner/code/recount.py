from episode_format import index_episode_lengths,encode_episode
from pathlib import Path
from transformers import AutoProcessor
import hashlib,json
root=Path(__file__).resolve().parents[1]
raw=(root/'state_view/all_turns.jsonl').read_bytes()
records=list(map(json.loads,raw.splitlines()))
processor=AutoProcessor.from_pretrained('/root/czl/SPAR-9B-CoSFT',local_files_only=True)
processor.image_processor.do_resize=False
sig=hashlib.sha256(raw).hexdigest()
cache=root/'server_lengths.json'
rows=index_episode_lengths(processor,records,sig,cache)
gold=json.loads((root/'lengths.json').read_text())['episodes']
assert len(rows)==len(gold)==380
for r,g in zip(rows,gold):
    assert all(r[k]==g[k] for k in ('episode','images','turns','total_tokens','assistant_tokens'))
print('SERVER_TEMPLATE',sig,len(rows),max(r['total_tokens'] for r in rows),flush=True)
for i in [0,1,max(range(380),key=lambda j:rows[j]['total_tokens'])]:
    r=records[i]
    if not (root/'state_view'/r['parquet']).exists():continue
    sample=encode_episode(processor,root/'state_view',r)
    assert sample['input_ids'].numel()==rows[i]['total_tokens']
    print('ENCODED',i,sample['input_ids'].shape,flush=True)
