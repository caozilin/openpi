"""Server-only SwanLab publisher. Logs come only from committed metrics and audited reports."""
import collections, hashlib, json, math, os, sys, time
from pathlib import Path
from common import read, digest, R
STEPS=read(R/'config.json')['checkpoints']
NAME='Panda1221-LaWAM-Full-Action7-6733-b84-25k-resume12k'
PROJECT='openpi-tasktol'
KEY=(R/'swan.id').read_text().strip() if (R/'swan.id').exists() else ''
def atomic(name, data):
    f=R/name
    tmp=R/(name+'.'+str(os.getpid()))
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False))
    tmp.replace(f)
def train(line,n):
    row=json.loads(line)
    assert row.pop('step')==n and all(math.isfinite(v) for v in row.values())
    return {k if '/' in k else 'train/'+k:v for k,v in row.items()}
def report(stage):
    final=stage=='final'
    s=read(R/f'summary_{stage}.json')
    assert s['plan_sha']==digest(R/'plan.json')
    assert s['episodes_sha']==digest(R/f'episodes_{stage}.json')
    assert s['model_sha']==read(R/('weights_%s.json'%s['step']))['sha']
    out={}
    if final:
        selection=read(R/'selection.json')
        assert selection['winner']==s['step'] and s['reused_dataset']==40
        assert set(s['groups'])=={'random','dataset','preset'}
        out['selection/winner_step']=s['step']
        out['selection/reused_dataset']=40
        out['selection/winning_random_success']=selection['random_success'][str(s['step'])]
        for k,v in s['paired_off_on'].items():out['paired/off_on_'+k]=v
    else:
        assert s['step']==stage and set(s['groups'])=={'mini_dataset','mini_random'}
    for group,g in s['groups'].items():
        p=('final_'+group if final else 'closed_loop_'+group[5:])+'/'
        assert g['n']==(800 if final else 40) and g['rate']==g['success']/g['n']
        assert sum(x[0] for x in g['by_task'].values())==g['success']
        assert len(g['by_task'])==(16 if final else 4)
        out[p+'success_rate']=g['rate']
        out[p+'success_count']=g['success']
        out[p+'episodes']=g['n']
        out[p+'extra_attempts']=g['extra_attempts']
        for task,(ok,total) in g['by_task'].items():
            assert total==(50 if final else 10)
            out[p+task]=ok/total
    return out
def snapshot():
    rows={}
    with (R/'metrics.jsonl').open() as fp:
        for n,line in enumerate(fp,1):
            if not line.endswith('\n'):break
            rows[n]=train(line,n)
    for n in STEPS:
        if (R/f'summary_{n}.json').is_file():rows[n].update(report(n))
    if (R/'summary_final.json').is_file():rows[25000].update(report('final'))
    return rows
def compare(rows,save=None):
    import swanlab
    run=swanlab.Api().run('caozilin/'+PROJECT+'/'+KEY)
    assert run.name==NAME
    tags=sorted(set().union(*rows.values()))
    seen=collections.defaultdict(set)
    for i in range(0,len(tags),6):
        data=run.metrics(keys=tags[i:i+6],all=True,ignore_timestamp=True)['list']
        for series in data:
            k=series['key']
            for v in series['metrics']:
                n=v['step']
                if n>len(rows):continue
                assert math.isclose(rows[n][k],v['value'],rel_tol=1e-5,abs_tol=1e-8),(n,k)
                seen[k].add(n)
    missing={n:{k:v for k,v in row.items() if n not in seen[k]} for n,row in rows.items()}
    missing={n:v for n,v in missing.items() if v}
    info=dict(run=KEY,state=str(run.state),through=len(rows),url=run.url,columns=len(tags),
              verified=sum(map(len,seen.values())),missing=sum(map(len,missing.values())),
              per_key={k:len(v) for k,v in seen.items()})
    print('cloud audit',KEY,info['state'],len(rows),info['verified'],info['missing'],flush=True)
    if save:atomic(save,info)
    return missing,info
def publish():
    import swanlab
    assert KEY
    resume=(R/'swan.started').exists()
    if resume:
        rows=snapshot()
        missing,info=compare(rows,'swan.retry.json')
        if (R/'exit.status').exists() and not missing and info['state']=='FINISHED':return
    opts={} if resume else dict(name=NAME,config=read(R/'config.json'),description='Restored at 12000 from vuqem56t. History 1–12000 retained, new steps start at 12001. Closed-loop: 4 x 10, tolerance off. Final: 16 x 50 per group, winner_step identifies the evaluated checkpoint. Historical timestamps reflect upload time.')
    settings=swanlab.Settings(interactive=False,probe={k:False for k in ['hardware','runtime','requirements','conda','git','monitor']})
    run=swanlab.init(workspace='caozilin',project=PROJECT,public=False,id=KEY,resume='must' if resume else 'allow',
                     mode='online',on_online_error='raise',log_dir=str(R/'swanlab'),settings=settings,**opts)
    assert run.id==KEY
    (R/'swan.started').touch()
    if resume:
        for n,data in missing.items():swanlab.log(data,step=n)
        print('repaired steps',len(missing))
    last=0
    sent=set()
    with (R/'metrics.jsonl').open() as fp:
        while True:
            offset=fp.tell()
            line=fp.readline()
            if line.endswith('\n'):
                n=last+1
                row=train(line,n)
                if n in STEPS and (R/f'summary_{n}.json').exists():
                    row.update(report(n))
                    sent.add(n)
                if not resume or n>len(rows):swanlab.log(row,step=n)
                last=n
                if n%100==0 or 12001<=n<=12005:print('submitted',n)
                continue
            fp.seek(offset)
            for n in STEPS:
                if n<=last and n not in sent and (R/f'summary_{n}.json').exists():
                    swanlab.log(report(n),step=n)
                    sent.add(n)
                    print('closed_loop',n)
            if 'final' not in sent and (R/'summary_final.json').exists():
                if not resume or 'selection/winner_step' not in rows[25000]:
                    swanlab.log(report('final'),step=25000)
                sent.add('final')
                print('final report submitted')
            if (R/'exit.status').exists() and not line:
                if fp.tell()!=(R/'metrics.jsonl').stat().st_size:continue
                break
            time.sleep(2)
    ok=(R/'exit.status').read_text().strip()=='0' and last==25000 and sent==set(STEPS+['final'])
    if ok:swanlab.finish()
    else:swanlab.finish(state='crashed',error='Training or evaluation stopped. See server logs.')
if __name__=='__main__':
    if sys.argv[1]=='publish':publish()
    else:
        rows=snapshot()
        if sys.argv[1]=='test':
            assert len(rows)>=12000 and sum('closed_loop_dataset/success_rate' in r for r in rows.values())>=4
            print('source OK',len(rows),len(set().union(*rows.values())))
        else:
            final=sys.argv[1]=='final'
            missing,info=compare(rows,'swan.final.json' if final else 'swan.check.json')
            if final:
                assert not missing
                if (R/'exit.status').read_text().strip()=='0':
                    assert len(rows)==25000 and 'selection/winner_step' in rows[25000] and info['state']=='FINISHED'
