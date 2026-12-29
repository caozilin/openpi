import hashlib, json, os, sys, time
from multiprocessing.connection import Connection
from pathlib import Path
import numpy as np
from tasktol.benchmark.openpi_parallel import _config_from_dict, _task_from_dict
from tasktol.benchmark.openpi_runner import run_openpi_episode
from tasktol.policies.openpi.clientlib.image_tools import resize_with_pad

R=Path(__file__).resolve().parent
if __name__=="__main__":
    conn=Connection(int(sys.argv[1]))
    gpu=int(sys.argv[2])
    step=int(sys.argv[3])
    digest=sys.argv[4]

    class Policy:
        def __init__(self,job):
            self.job=job
        def reset(self):
            self.idx=0
            self.first=None
        def infer(self,obs):
            seed=int.from_bytes(hashlib.blake2s(f"{self.job['sampling_seed']}:{self.idx}".encode(), digest_size=4).digest(),"little")
            assert obs["prompt"]==self.job["instruction"]
            images=[resize_with_pad(obs["observation/"+k],224,224) for k in ["image","wrist_image"]]
            state=obs["observation/state"].astype(np.float32)
            if self.idx==0:
                assert all(im.std()>1 for im in images)
                self.first=hashlib.sha256(state.tobytes()+b''.join(i.tobytes() for i in images)).hexdigest()
            self.idx+=1
            conn.send((seed,images,state,obs["prompt"]))
            actions=conn.recv()
            assert actions.shape==(8,7) and np.isfinite(actions).all()
            return dict(actions=actions)

    from common import root,read
    from adapter import run_openpi_episode as preset_episode
    group=sys.argv[6]
    assigned=[j for j in read(R/'plan.json')['groups'][group] if j['gpu']==gpu]
    for j in assigned[int(sys.argv[5])::3]:
        p=root(group,step)/j['name']/str(j['seed'])
        if (p/'result.json').exists():
            prior=read(p/'result.json')
            assert prior['job']==j['job_id'] and prior['step']==step and prior['sha']==digest
            continue
        # Do not rerun a completed rollout whose receipt was lost.
        for path in p.glob("attempt_*/episode/rollout.json"):
            if read(path).get('episode',{}).get('result') is not None:
                raise RuntimeError(f"uncommitted completed episode for review: {path}")
        a=p/f"attempt_{time.time_ns()}"
        a.mkdir(parents=True)
        policy=Policy(j)
        preset=group=='preset'
        runner=preset_episode if preset else run_openpi_episode
        result=runner(j if preset else _config_from_dict(j['config']),_task_from_dict(j['task']),policy,
            seed=j['seed'],instruction=j['instruction'],episode_dir=a/'episode',
            environment_randomization=False,episode_index=j['episode_index'])
        assert result.policy_calls==policy.idx and result.frames>0 and policy.first
        row=dict(step=step,sha=digest,gpu=gpu,job=j['job_id'],sampling_seed=j['sampling_seed'],
                 initial=policy.first,attempt=a.name,result=result.as_dict())
        tmp=a/'receipt.json'
        tmp.write_text(json.dumps(row,allow_nan=False))
        os.link(tmp,p/'result.json')
        print("COMMIT",group,step,j['name'],j['seed'],result.success,result.frames,result.termination_reason,flush=True)
    conn.close()
