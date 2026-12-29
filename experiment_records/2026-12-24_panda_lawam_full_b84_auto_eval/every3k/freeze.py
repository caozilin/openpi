from pathlib import Path
from copy import deepcopy
import json,hashlib
from collections import Counter
here=Path(__file__).resolve().parent
src=here.parent/'plan.json'
assert hashlib.sha256(src.read_bytes()).hexdigest()+'  plan.json' in (here.parent/'request.sha256').read_text().splitlines()
plan=json.loads(src.read_bytes())
groups=plan['groups']
names=['adjust_cylindrical_bottle','box_to_narrow_box','geometry_plate_ball','geometry_region_box_upright']
seeds=plan['screen_seeds']
def pick(group):
    result=[]
    for name in names:
        source=sorted((j for j in groups[group] if j['name']==name),key=lambda j:j['episode_index'])
        for i,job in enumerate(source[:10]):
            j=deepcopy(job)
            if group=='random':
                seed=seeds[i]
                j['seed']=seed
                j['sampling_seed']=int.from_bytes(hashlib.blake2s(f'panda:{name}:{i}:{seed}'.encode(),digest_size=4).digest(),'little')
            else:
                assert j['seed']==i
            if group=='dataset':
                result.append(j)
                continue
            j['group']='mini_'+group
            j['job_id']=f"{j['group']}/{name}/{j['seed']}"
            j['config']['count']=10
            j['gpu']=len(result)%7
            result.append(j)
    assert len(result)==40
    return result
groups['mini_random']=pick('random')
groups['mini_dataset']=pick('dataset')
del groups['screen']
plan.update(candidates=[18000,21000,24000,25000],tasks=names,steps=list(range(3000,25000,3000))+[25000])
assert not set(seeds)&set(j['seed'] for j in groups['random'])
assert set(j['name'] for j in groups['mini_dataset'])==set(names)
assert all(j['config']['tolerance_mode']=='off' for g in ['mini_random','mini_dataset'] for j in groups[g])
for g in ['mini_random','mini_dataset']:
 print(g,Counter(j['name'] for j in groups[g]),[j['seed'] for j in groups[g][:10]])
(here/'plan.json').write_text(json.dumps(plan,separators=(',',':')))
