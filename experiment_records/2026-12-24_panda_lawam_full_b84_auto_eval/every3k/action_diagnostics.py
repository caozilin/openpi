"""Read-only training diagnostics and paired teacher-forced observation probes."""
from pathlib import Path
import json
import random
import numpy as np
import torch
import torch.distributed as dist
from panda_data import ROOT, episode, read_episode, sample

HERE = Path(__file__).resolve().parent
JOBS = json.loads((HERE / "fixed.json").read_text())
ROWS = json.loads((HERE / "episodes.json").read_text())
STATS = json.loads((HERE / "stats.json").read_text())
LOW, HIGH = (np.asarray(STATS[key], np.float32) for key in ("q01","q99"))


def training_forward(ddp, batch, samples):
    flow = ddp.module.policy_backend.flow
    previous = flow.sample_noise
    captured = {}
    def noise(*args, **kwargs):
        z = previous(*args, **kwargs)
        captured['z'] = z.detach()[:, :8, :7]
        return z
    def velocity(module, inputs, output):
        captured['v'] = output.detach()[:, -50:-42, :7]
    handle = flow.action_decoder.register_forward_hook(velocity)
    flow.sample_noise = noise
    try:
        result = ddp(batch=batch)
    finally:
        handle.remove()
        del flow.sample_noise
    with torch.no_grad():
        truth = batch['actions'][:, :8, :7].repeat(2,1,1)
        err = (captured['v'] - (truth - captured['z'])).float().square()
        err = err.view(2,len(samples),8,7).mean((0,2))
        src = err.new_tensor([s['source'] for s in samples])
        source_error = torch.stack((1-src,src)) @ err
        diagnostics = torch.cat((source_error.flatten(), src.sum().reshape(1)))
    return result, diagnostics


def reduce_parts(tensor, count, flow_loss):
    dist.all_reduce(tensor)
    vals = tensor.cpu().numpy().astype(np.float64)
    nt = int(vals[-1])
    a,b = vals[:-1].reshape(2,7)
    pooled = (a+b)/count
    assert abs(float(pooled.mean())-flow_loss) < 2e-5
    out = {}
    for group,vec in [('flow',pooled), ('nominal',a/(count-nt)), ('tolerance',b/nt)]:
        for key, v in [('xyz',vec[:3].mean()),('rotation',vec[3:6].mean()),('gripper',vec[6])]:
            out[group+'/'+key] = float(v)
    out['flow/z'] = float(pooled[2])
    return out


def starts(raw, job):
    gripper = raw[:,6] >= 0
    idx = list(job['random']) + list(job['early'])
    ok = []
    for signal in [gripper, ~gripper]:
        transitions = np.where(signal[1:] & ~signal[:-1])[0]+1
        valid = [int(t) for t in transitions if 5<=t<=len(raw)-3]
        ok.append(bool(valid))
        idx.append(valid[0]-5 if valid else 0)
    assert len(idx)==12 and min(idx)>=0 and max(idx)+8<=len(raw)
    return idx,ok


def measures(pred, target, raw, valid):
    assert pred.shape == target.shape == raw.shape == (12,8,7)
    assert np.isfinite(pred).all()
    act = LOW + .5*(np.clip(pred,-1,1)+1)*(HIGH-LOW)
    delta = (act[:,:5,:3]-raw[:,:5,:3])*1000.
    net = delta.sum(1)
    norm = lambda arr: np.linalg.norm(arr,axis=-1)
    first = norm(act[4,:5,:3].sum(0))*1000
    goal = norm(raw[4,:5,:3].sum(0))*1000
    grip = pred[:,:,6]>=0
    truth = raw[:,:,6]>=0
    data = dict(first5_mm=norm(net[4]),first30_mm=norm(net[4:10].sum(0)),
                first5_z_bias_mm=net[4,2],first5_len_mm=first,first5_gt_mm=goal,
                first5_too_long=float(first>goal),random5_mm=norm(net[:4]).mean(),
                random_step_mm=norm(delta[:4]).mean(),random7_mse=np.square(pred[:4]-target[:4]).mean(),
                rotation_rad=norm(act[:4,:5,3:6]-raw[:4,:5,3:6]).mean(),
                grip_accuracy=(grip[:4,:5]==truth[:4,:5]).mean())
    for i, key in enumerate(['close','release']):
        if valid[i]:
            data[key+'_timing']=float((grip[10+i,4:6]==truth[10+i,4:6]).all())
    return {k:float(v) for k,v in data.items()}


def aggregate(records):
    assert len(records)==len(JOBS)==64 and {r['index'] for r in records}=={j['index'] for j in JOBS}
    out={}
    for group,rows in [('fixed',records),('fixed_nominal',[r for r in records if r['source']==0]),
                       ('fixed_tol',[r for r in records if r['source']==1])]:
        assert len(rows)==(64 if group=='fixed' else 32)
        for key in sorted(set().union(*(r['values'] for r in rows))):
            vals=[r['values'][key] for r in rows if key in r['values']]
            if group=='fixed' or key in ('first5_mm','random5_mm','first30_mm','close_timing','release_timing'):
                out[group+'/'+key]=float(np.mean(vals))
            if group=='fixed' and key.endswith('timing'):
                out[group+'/'+key+'_n']=len(vals)
    assert all(np.isfinite(x) for x in out.values())
    return out


@torch.no_grad()
def run_local(model,collate,rank,step):
    samples_out=[]
    for j in JOBS:
        if j['rank']!=rank: continue
        row=ROWS[j['index']]
        assert row['source']==j['source'] and row['path']==j['path']
        data=episode(row,STATS)
        _,raw,_=read_episode(ROOT/row['path'])
        idx,ok=starts(raw,j)
        items=[sample(row,data,k) for k in idx]
        del data
        truth=np.stack([raw[k:k+8] for k in idx])
        batch=collate(items)
        batch={k:v.cuda() if torch.is_tensor(v) else v for k,v in batch.items()}
        torch.random.default_generator.manual_seed(j['noise_seed'])
        torch.cuda.manual_seed(j['noise_seed'])
        y,x,mask=model.policy_runner.infer_step_with_aligned_targets_from_train_batch(batch)
        assert mask[:,:8,:7].all() and mask.sum()==12*56
        pred=y[:,:8,:7].float().cpu().numpy()
        target=x[:,:8,:7].float().cpu().numpy()
        assert np.allclose(target,np.clip(2*(truth-LOW)/(HIGH-LOW)-1,-1,1),atol=1e-5)
        values=measures(pred,target,truth,ok)
        samples_out.append(dict(index=j['index'],source=j['source'],starts=idx,valid=ok,values=values))
        folder=HERE/'probes'/str(step)
        folder.mkdir(exist_ok=True,parents=True)
        np.savez_compressed(folder/f"{j['index']}.npz",pred=pred,label=target,raw=truth,idx=idx,valid=ok)
        del items,batch,x,y,mask
    return samples_out


def probe(model,collate,rank,step):
    modes=[(module,module.training) for module in model.modules()]
    cpu=torch.get_rng_state()
    cuda=torch.cuda.get_rng_state(rank)
    py=random.getstate()
    npstate=np.random.get_state()
    try:
        with torch.random.fork_rng(devices=[rank]):
            model.eval()
            records=run_local(model,collate,rank,step)
    finally:
        for module,mode in modes:
            module.training=mode
        random.setstate(py)
        np.random.set_state(npstate)
    assert torch.equal(cpu,torch.get_rng_state()) and torch.equal(cuda,torch.cuda.get_rng_state(rank))
    shards=[None]*dist.get_world_size()
    dist.all_gather_object(shards,records)
    records=sorted([row for shard in shards for row in shard],key=lambda r:r['index'])
    scores=aggregate(records)
    if rank==0:
        (HERE/'probes'/str(step)/'records.json').write_text(json.dumps(records,allow_nan=False))
        print('FIXED',step,scores,flush=True)
    return scores
