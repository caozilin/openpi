from pathlib import Path
b=Path('../../2026-12-24_panda_lawam_full_b84_25k')
p=(b/'sampler.py').read_text()
p=p.replace('shards, decode=True):','shards, decode=True, skip=0):').replace('            for i, k in keys:', '''            if skip >= len(keys):
                skip -= len(keys)
                continue
            for i, k in keys[skip:]:
                skip=0''')
p=p.replace('worker, workers, decode=True):','worker, workers, decode=True, resume=0):')
p=p.replace('    pools = [stream(rows,stats,s,shard,world*workers,decode) for s in range(2)]\n    step = worker','''    assert resume%workers==0
    seen=sum(quota(i,rank,world,batch) for i in range(worker,resume,workers))
    skip=[resume//workers*batch-seen,seen]
    pools = [stream(rows,stats,s,shard,world*workers,decode,skip[s]) for s in range(2)]
    step = worker+resume''')
p=p.replace('rank, world, batch):','rank, world, batch, resume):\n        self.resume=resume').replace('info.num_workers if info else 1)','info.num_workers if info else 1, resume=self.resume)')
Path('sampler.py').write_text(p)
p=(b/'train.py').read_text()
p=p.replace('from sampler import PandaWindows, quota','''from sampler import PandaWindows, quota
from common import checkpoint, read, T
resume=int(os.environ['RESUME_STEP'])
stop=int(os.environ['STOP_STEP'])
assert [resume,stop] in [list(pair) for pair in zip(recipe.load()['checkpoints'],recipe.load()['checkpoints'][1:])]
segment=Path(os.environ['SEGMENT'])
''')
p=p.replace('PandaWindows(root,rank,world,b)','PandaWindows(root,rank,world,b,resume)')
p=p.replace('    a=model.policy_backend','''    source=checkpoint(resume)
    weights=torch.load(source/'pytorch_model.pt',map_location="cpu",weights_only=True,mmap=True)
    original=dict(model.named_parameters())
    assert original.keys()==weights.keys() and len(weights)==1419
    with torch.no_grad():
        for k,p in original.items():
            assert p.dtype==weights[k].dtype and p.shape==weights[k].shape
            p.copy_(weights[k])
    del weights,original
    a=model.policy_backend''')
p=p.replace('save_json(root/"params.json",','save_json(segment/"params.json",')
p=p.replace('    torch.manual_seed(c["seed"]+rank)','''    assert sum(p.numel() for p in params)==read(T/f'rank{rank}.json')['local_parameters']
    state=torch.load(source/f"rank{rank}.pt",map_location='cpu',weights_only=True,mmap=True)
    assert (state["step"],state["rank"],state["world"])==(resume,rank,world)
    opt.load_state_dict(state["optimizer"])
    assert math.isclose(opt.param_groups[0]["lr"],recipe.lr_at(c,resume))
    assert len(opt.state)>0
    for parameter,parts in opt.state.items():
        assert int(parts['step'])==resume
        for key in ['exp_avg','exp_avg_sq']:
            assert parts[key].shape==parameter.shape and parts[key].device==parameter.device
    torch.set_rng_state(state['cpu_rng'])
    torch.cuda.set_rng_state(state['gpu_rng'],rank)
    random.setstate(state['python_rng'])
    del state
    print("RESTORED",resume,rank,len(opt.state),flush=True)''')
p=p.replace('save_json(root/f"rank','save_json(segment/f"rank')
p=p.replace('for step in range(1,c["max_steps"]+1):','for step in range(resume+1,stop+1):').replace('if step==1:', 'if step==resume+1:').replace('save_json(root/"first_batch.json",first)','''assert json.loads(json.dumps(first))==read(root/"windows.json")[str(resume)]
                save_json(segment/"first_batch.json",first)''')
p=p.replace('=(time.monotonic()-start)/step','=(time.monotonic()-start)/(step-resume)')
p=p.replace('if step<=5 or','if step<=resume+5 or')
Path('train.py').write_text(p)
p=(b/'record.py').read_text().replace('b84-25k"','b84-25k-staged"')
Path('record.py').write_text(p)
