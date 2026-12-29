"""Dedicated 1228 overlay. Select full episodes from two unmodified LeRobot exports."""
import dataclasses
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
from openpi.training import config, data_loader, weight_loaders

RUN=Path(__file__).resolve().parent
ROOT=Path('/root/czl/datasets/lerobot')
NOM='caozilin/tasktol_real_1228_19x20_nom'
TOL='caozilin/tasktol_real_1228_19x4_tol'
BASE=Path('/dev/shm/czl/pi05_1221_token_a800_bench6_20261226/pi05_base_params')
loader=data_loader.create_torch_dataset
GIB=2**30
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def recipe(kind, resume=False):
    assert kind in ('original','tokens')
    use=kind=='tokens'
    out=RUN/kind
    p=config.get_config(f'pi05_tasktol_real_16x20_{kind}_ttc_4gpu_bs96_15k')
    groups=(('action',0,7,1.),)+((('rotation_tolerance',7,13,1.),) if use else ())
    model=dataclasses.replace(p.model, training_image_keys=('base_0_rgb','left_wrist_0_rgb'), action_loss_groups=groups)
    data=dataclasses.replace(p.data,repo_id=NOM,lerobot_dataset_root=str(ROOT/NOM),hf_datasets_cache_dir=os.environ['HF_DATASETS_CACHE'],
                             assets=dataclasses.replace(p.data.assets,assets_dir=str(out/'normalization'),asset_id=NOM))
    plan=dataclasses.replace(p,name='pi05_real1228_'+kind+'_ttc_dp4_bs128',
        exp_name='TaskTol_real_1228_19x20_'+('tokens_6733_tol1' if use else 'original')+'_ttc_4xA800_bs128_15k',
        data=data,model=model,weight_loader=weight_loaders.CheckpointWeightLoader(str(BASE)),
        freeze_filter=model.get_freeze_filter(),batch_size=128,expected_device_count=4,fsdp_devices=1,
        seed=42,gradient_accumulation_steps=1,num_workers=8,ema_decay=None,
        num_train_steps=15000,save_interval=3000,keep_period=None,log_interval=10,
        tolerance_balanced_sampling=use,tolerance_sample_percent=33 if use else 50,
        assets_base_dir=str(out/'normalization'),checkpoint_base_dir=str(out/'checkpoints'),
        swanlab_enabled=True,swanlab_mode='offline',swanlab_log_dir=str(out/'metrics'),resume=resume,overwrite=False)
    assert (plan.batch_size,plan.expected_device_count,plan.fsdp_devices,plan.gradient_accumulation_steps)==(128,4,1,1)
    assert not model.discrete_state_input and model.ttc.enabled and model.action_horizon==16 and model.action_dim==32
    assert model.tolerance_tokens==data.joint_task_tolerance==use and model.pi05 and model.max_token_len==48
    assert model.paligemma_variant=='gemma_2b_lora' and model.action_expert_variant=='gemma_300m_lora'
    assert (model.ttc.warmup_fraction,model.ttc.ramp_end_fraction,model.ttc.target_delay_probabilities)==(.2,.6,(.1,.05,.8,.05))
    assert data.tolerance_trajectory_action_loss_weight==1 and not plan.tolerance_flow_alignment
    assert (p.lr_schedule.decay_steps,p.lr_schedule.peak_lr,p.lr_schedule.decay_lr,p.lr_schedule.warmup_steps)==(15000,5e-5,5e-6,0)
    return plan

class Pair:
    def __init__(self,nom,tol,rows):
        import datasets
        self.sources=(nom,tol)
        self.src=np.zeros(len(nom),dtype=np.int8)
        self.index=np.arange(len(nom))
        assert len(nom)==67689 and len(tol)==14075
        for row in rows:
            if row['replay'] is None:continue
            v=slice(row['nom_start'],row['nom_start']+row['n'])
            self.src[v]=1
            self.index[v]=np.arange(row['src_start'],row['src_start']+row['n'])
        assert np.array_equal(np.sort(self.index[self.src==1]),np.arange(len(tol)))
        for i,source in enumerate(self.sources):
            raw=source._dataset if isinstance(source,data_loader.TransformedDataset) else source
            flags=raw.hf_dataset.with_format(None,columns=['trajectory_is_tolerance'])['trajectory_is_tolerance']
            assert np.all(np.asarray(flags)==i)
        self.hf_dataset=datasets.Dataset.from_dict({'trajectory_is_tolerance':self.src.tolist()})
    def __len__(self):return len(self.index)
    def __getitem__(self,i):return self.sources[int(self.src[i])][int(self.index[i])]

def paired(data_config,action_horizon,model_config):
    assert data_config.repo_id==NOM
    a=loader(data_config,action_horizon,model_config)
    b=loader(dataclasses.replace(data_config,repo_id=TOL,lerobot_dataset_root=str(ROOT/TOL)),action_horizon,model_config)
    return Pair(a,b,json.loads((RUN/'pairing.json').read_text()))

def describe(kind,p):
    tok=kind=='tokens'
    out=RUN/kind
    stats=out/'normalization'/NOM/'norm_stats.json'
    return dict(name=p.name,experiment=p.exp_name,kind=kind,base_weights=str(BASE),datasets=[NOM,TOL] if tok else [NOM],
        sampling_percent=[67,33] if tok else [100,0],frames=[53614,14075] if tok else [67689,0],
        draws=[1286400,633600] if tok else [1920000,0],episodes=[304,76] if tok else [380,0],
        pairing_sha256=sha(RUN/'pairing.json'),source_id=json.loads((RUN/'datasets.json').read_text())['source_id'],
        checkpoint=str(p.checkpoint_dir),normalization=str(stats),norm_sha256=sha(stats),
        batch=p.batch_size,microbatch_per_gpu=32,gradient_accumulation_steps=p.gradient_accumulation_steps,
        fsdp_devices=p.fsdp_devices,expected_device_count=p.expected_device_count,num_workers=p.num_workers,
        num_train_steps=p.num_train_steps,save_interval=p.save_interval,keep_period=p.keep_period,retain_inference=[9000,12000,15000],
        seed=p.seed,model=dataclasses.asdict(p.model),lr_schedule=dataclasses.asdict(p.lr_schedule),optimizer=dataclasses.asdict(p.optimizer),
        ema_decay=p.ema_decay,tolerance_balanced_sampling=p.tolerance_balanced_sampling,swanlab='separate metrics-only process')

def check(kind,p):
    out=RUN/kind
    tok=kind=='tokens'
    desc=describe(kind,p)
    cfg=p.data.create(p.assets_dirs,p.model)
    assert cfg.norm_stats['actions'].mean.shape==((13,) if tok else (7,))
    ds=data_loader.create_torch_dataset(cfg,16,p.model)
    assert len(ds)==67689
    if tok:
        a,b=data_loader._tolerance_trajectory_indices(ds)
        assert (len(a),len(b))==(53614,14075)
        s=data_loader._ToleranceBalancedBatchSampler(a,b,128,shuffle=True,seed=42,tolerance_sample_percent=33)
        count=0
        for j in range(1,15001):
            ids=next(iter(s))
            count+=int(ds.src[ids].sum())
            assert count==(j*128*33+50)//100
        assert count==633600
    prepared=data_loader.transform_dataset(ds,cfg)
    for r in json.loads((RUN/'pairing.json').read_text()):
        for ix in (0,r['n']-1):
            i=r['nom_start']+ix
            x=ds[i]
            assert int(np.asarray(x['nominal_episode_index']).item())==r['nom']
            assert int(np.asarray(x['frame_index']).item())==ix and x['prompt']==r['prompt']
            assert int(np.asarray(x['trajectory_is_tolerance']).item())==int(tok and r['replay'] is not None)
            for key in cfg.action_sequence_keys:
                y=np.asarray(x[key])
                assert y.shape[0]==16 and np.isfinite(y).all()
                if ix: assert np.all(y==y[0])
            if tok and r['replay'] is not None:
                z=ds.sources[0][i]
                for k in cfg.action_sequence_keys: assert np.array_equal(x[k],z[k])
            sample=prepared[i]
            assert sample['actions'].shape==(16,32) and np.isfinite(sample['actions']).all()
            assert sample['action_loss_weight']==1 and 0<sample['tokenized_prompt_mask'].sum()<48
            for k in p.model.training_image_keys:assert sample['image'][k].shape==(224,224,3)
    (out/'effective-config.json').write_text(json.dumps(desc,indent=2)+'\n')
    print(kind,'verified 760 first/last window samples, TTC, cameras, prompt, action, sampling and norms')

class Metrics:
    def __init__(self,out):self.out=out
    def log(self,metrics,step):
        if not step:return
        data={k:float(v) for k,v in metrics.items()}
        assert all(math.isfinite(v) for v in data.values())
        assert 'loss' in data and step%10==0
        with (self.out/'metrics.jsonl').open('a') as f:
            f.write(json.dumps(dict(step=step,ts=time.time(),values=data),allow_nan=False)+'\n')
    def finish(self):pass

def launch(kind,p):
    import jax
    import train
    assert Path(train.__file__).resolve()==RUN/'code/scripts/train.py'
    out=RUN/kind
    cfg=json.loads((out/'effective-config.json').read_text())
    assert cfg==json.loads(json.dumps(describe(kind,p)))
    assert len(jax.devices())==4 and all(d.platform=='gpu' for d in jax.devices())
    print('validated visible GPUs',os.environ['CUDA_VISIBLE_DEVICES'],p.name,flush=True)
    train.experiment_tracking.init_swanlab=lambda *a,**kw:None
    train.experiment_tracking.camera_image=lambda *a:None
    train.swanlab=Metrics(out)
    old=train._checkpoints.save_state
    def guarded(manager,state,loader,step,**kwargs):
        assert int(state.step)==step and step in range(3000,15001,3000)
        with (RUN/'save.lock').open('a') as f:
            fcntl.flock(f,fcntl.LOCK_EX)
            assert shutil.disk_usage(out).free>12*GIB
            old(manager,state,loader,step,**kwargs)
            manager.wait_until_finished()
            ck=p.checkpoint_dir/str(step)
            assert manager.latest_step()==step and (ck/'_CHECKPOINT_METADATA').is_file()
            assert all((ck/k/'manifest.ocdbt').exists() for k in ('train_state','params'))
            assert json.loads((ck/'assets/ttc.json').read_text())['completed_step']==step
            assert sha(ck/'assets'/NOM/'norm_stats.json')==cfg['norm_sha256']
            (out/f'complete-{step}.json').write_text(json.dumps(dict(step=step,time=time.time(),path=str(ck))))
            if step>=9000:
                env=dict(os.environ,JAX_PLATFORMS='cpu',CUDA_VISIBLE_DEVICES='')
                for attempt in range(3):
                    ret=subprocess.run([sys.executable,str(RUN/'archive.py'),kind,str(step)],env=env)
                    if ret.returncode==0:break
                    time.sleep(8)
                ret.check_returncode()
            print('committed',kind,step,flush=True)
    train._checkpoints.save_state=guarded
    train.main(p)

if __name__=='__main__':
    mode,kind=sys.argv[1:]
    p=recipe(kind,mode=='resume')
    if kind=='tokens':data_loader.create_torch_dataset=paired
    if mode=='check':check(kind,p)
    elif mode in ('train','resume'):launch(kind,p)
    else:raise ValueError(mode)
