import os,sys,json,hashlib,subprocess,fcntl
from pathlib import Path
from multiprocessing import Pipe
import numpy as np
import cv2,torch
from model import load_base
from common import read,checkpoint,root,tasks,digest
from action7_policy import predict

R=Path(__file__).resolve().parent
T=Path(os.environ["TRAIN"])
gpu=int(sys.argv[1])
lock=(R/f'gpu{gpu}.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
torch.set_num_threads(2)
assert torch.cuda.device_count()==1
model=load_base()
model.eval().requires_grad_(False)
params=dict(model.named_parameters())
assert len(params)==1419
stats=read(T/'stats.json')

plan=read(R/'plan.json')
phase=sys.argv[2]
chosen=read(R/'selection.json')['winner'] if phase=='final' else None
loaded=None

@torch.inference_mode()
def infer(seed,images,state,prompt):
    main,wrist=[cv2.resize(im,(256,256),interpolation=cv2.INTER_LINEAR) for im in images]
    ex=dict(primary_image=[main], wrist_image=[wrist],state=state[None],lang=prompt,embodiment_id=25,action_hz=10.)
    torch.manual_seed(seed)
    return predict(model,ex,stats)["actions"]

for step,group in tasks(phase,plan,chosen):
    jobs=[j for j in plan['groups'][group] if j['gpu']==gpu]
    if all((root(group,step)/j['name']/str(j['seed'])/'result.json').exists() for j in jobs):
        continue
    sha=read(R/f'weights_{step}.json')['sha']
    if step!=loaded:
        ck=checkpoint(step)/'pytorch_model.pt'
        assert digest(ck)==sha
        weights=torch.load(ck,map_location="cpu",weights_only=True,mmap=True)
        assert weights.keys()==params.keys()
        for k,p in params.items():
            val=weights[k]
            assert val.dtype==p.dtype and val.shape==p.shape and torch.isfinite(val).all(),k
            p.copy_(val)
        del weights,val
        loaded=step
        print("RESTORED",step,sha,flush=True)
    from multiprocessing.connection import wait
    active={}
    children=[]
    for slot in range(3):
        parent,client=Pipe()
        env=dict(os.environ,MUJOCO_EGL_DEVICE_ID=str(gpu))
        env.pop('CUDA_VISIBLE_DEVICES',None)
        child=subprocess.Popen(['bash',str(R/'sim.sh'),str(R/'client.py'),str(client.fileno()),str(gpu),str(step),sha,str(slot),group],pass_fds=(client.fileno(),),env=env)
        client.close()
        active[parent]=child
        children.append(child)
    try:
        while active:
            for parent in wait(list(active)):
                try: req=parent.recv()
                except EOFError:
                    parent.close()
                    active.pop(parent)
                    continue
                parent.send(infer(*req))
    finally:
        for parent in active: parent.close()
        if sys.exc_info()[0] is not None:
            for child in children:
                if child.poll() is None: child.terminate()
            for child in children: child.wait()
    statuses=[child.wait() for child in children]
    assert statuses==[0]*3,statuses
print('DONE',gpu)
