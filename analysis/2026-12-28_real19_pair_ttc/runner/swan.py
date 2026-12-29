"""Only send scalar training series and basic model configuration, independently of the GPU jobs."""
import json,math,sys,time
from pathlib import Path
import swanlab
job=sys.argv[1]
assert job in ('tokens','original','spar')
folder=Path(__file__).resolve().parent/job
out=folder/'swan'
out.mkdir(exist_ok=True)
def atomic(key,val):
    path=out/key
    tmp=path.with_suffix('.writing')
    tmp.write_text(str(val)+'\n')
    tmp.replace(path)
def check():
    p=swanlab.Api().project('caozilin/openpi-tasktol')
    assert p.visibility=='PRIVATE' and p.path=='caozilin/openpi-tasktol'
def main():
    while not (folder/'metrics.jsonl').exists():
        if (folder/'train.exit').exists(): return
        time.sleep(8)
    check()
    cfg=json.loads((folder/'effective-config.json').read_text())
    simple={k:cfg[k] for k in ('kind','batch','microbatch_per_gpu','gradient_accumulation_steps','num_train_steps','save_interval','expected_device_count','sampling_percent','seed','model','lr_schedule','optimizer','fsdp_devices') if k in cfg}
    known=(out/'run.id').read_text().strip() if (out/'run.id').exists() else None
    last=int((out/'logged.step').read_text()) if (out/'logged.step').exists() else 0
    assert known or not last
    s=swanlab.Settings(interactive=False,probe={k:False for k in ('hardware','runtime','requirements','conda','git','swanlab','monitor')},terminal={'proxy_type':'none'})
    run=swanlab.init(workspace='caozilin',project='openpi-tasktol',public=False,name=cfg['experiment'],mode='online',
                     on_online_error='raise',config=simple,settings=s,log_dir=str(out/'local'),id=known,resume='must' if known else 'never')
    assert run.id and (not known or known==run.id)
    atomic('run.id',run.id)
    print('RUN',run.id,flush=True)
    stride=1 if job=='spar' else 10
    while True:
        for line in (folder/'metrics.jsonl').read_bytes().splitlines(keepends=True):
            if not line.endswith(b'\n'):break
            row=json.loads(line)
            step=row['step']
            if step<=last:continue
            assert step==last+stride
            if job=='spar':
                keys='loss grad_norm lr_language lr_vision global_episodes nominal_episodes tolerance_episodes global_true_tokens global_supervised_tokens offload_mbs peak_alloc_MiB peak_reserved_MiB step_seconds episodes_per_sec supervised_tok_per_sec'.split()
                values={k:row[k] for k in keys if k in row}
            else:values=row['values']
            assert 'loss' in values and all(type(x) in (int,float) and math.isfinite(x) for x in values.values())
            swanlab.log(values,step=step)
            last=step
            atomic('logged.step',last)
        done=folder/'train.exit'
        if done.exists():
            rc=int(done.read_text())
            if rc==0 and last!=cfg['num_train_steps']:raise RuntimeError('incomplete metrics')
            swanlab.finish()
            atomic('finished.step' if rc==0 else 'interrupted.step',last)
            return
        time.sleep(8)
try:
    if '--verify' in sys.argv:
        check()
        r=swanlab.Api().run('caozilin/openpi-tasktol/'+(out/'run.id').read_text().strip())
        print('CLOUD',r.run_id,r.state)
        for t in r.metrics(['loss','grad_norm'])['list']:
            print('metric',t['key'],len(t['metrics']),t['metrics'][-1]['index'],t['metrics'][-1]['data'])
    else:main()
except Exception as e:
    print('logger error',type(e).__name__,[(t.name,t.lineno) for t in __import__('traceback').extract_tb(e.__traceback__)[-5:]],flush=True)
    sys.exit(1)
