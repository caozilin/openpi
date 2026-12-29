from pathlib import Path
import json,hashlib
from inference.serve_async import AutoProcessor,AsyncEpisodeSessionStore
from episode_format import index_episode_lengths,parse_tasktol_action_json,build_tasktol_system_prompt,verify_template_parity
from base64 import b64encode
from PIL import Image
from io import BytesIO
import pyarrow.parquet as pq
view=Path("state_view")
raw=(view/"all_turns.jsonl").read_bytes()
digest=hashlib.sha256(raw).hexdigest()
records=list(map(json.loads,raw.splitlines()))
assert digest==json.load(open("state_view/view_audit.json"))["labels_sha256"]
for rec in records:
    assert "tolerance" in build_tasktol_system_prompt(rec["task"]).lower()
    for t in rec["turns"]:
        a=parse_tasktol_action_json(t["assistant"]["think"])
        assert a==parse_tasktol_action_json(t["assistant"]["fast"])
try:
    parse_tasktol_action_json(json.dumps(dict(a,rotation_tolerance={})))
except ValueError:
    pass
else:raise AssertionError("legacy output accepted")
proc=AutoProcessor.from_pretrained("/root/czl/SPAR-9B-CoSFT",local_files_only=True)
proc.image_processor.do_resize=False
verify_template_parity(proc)
s=AsyncEpisodeSessionStore(proc,omit_state=False)
from episode_format import build_episode_segments
for rec in [records[0],records[44],*(max((x for x in records if x["observation_source"]==k),key=lambda r:len(r["turns"])) for k in [0,1])]:
    segments,trained=build_episode_segments(proc,rec,image_tokens_per_frame=192)
    imgs=pq.read_table(view/rec["parquet"],columns=rec["camera_columns"]).to_pylist()
    for idx,turn in enumerate(rec["turns"]):
        row=imgs[turn["frame"]]
        frames=[b64encode(Image.open(BytesIO(row[k]["bytes"])).convert("RGB").tobytes()).decode() for k in rec["camera_columns"]]
        req=dict(episode_id=str(rec["episode"]),turn_index=idx,images=frames,state=turn["state"])
        if idx:req["prev_assistant_text"]=rec["turns"][idx-1]["assistant"]["think"]
        else:req["task"]=rec["task"]
        r=s.build_prompt_dict(req)
        assert len(r["multi_modal_data"]["image"])==2*(idx+1)
        assert r["prompt"].replace(proc.image_token,proc.image_token*192)=="".join(segments[:idx*2+1])
    print("Full history template verified",rec["episode"],len(rec["turns"]))
lens=index_episode_lengths(proc,records,digest,Path("lengths.json"))
assert len(lens)==800
print("Verified 800 episodes and both output formats, max tokens",max(r["total_tokens"] for r in lens))

from episode_format import encode_episode
assert sum(x["observation_source"] for x in lens)==160
for key in [0,1]:
    item=max((r for r in lens if r["observation_source"]==key),key=lambda r:r["total_tokens"])
    sample=encode_episode(proc,view,records[item["episode"]])
    assert sample["input_ids"].numel()==item["total_tokens"]
    assert int(sample["loss_mask"].sum())==item["assistant_tokens"]
    print("Encoding verified",key,item)
