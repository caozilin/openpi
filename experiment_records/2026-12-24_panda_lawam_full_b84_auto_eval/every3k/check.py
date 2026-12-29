from common import *
from adapter import shared
from tasktol.benchmark.openpi_parallel import _config_from_dict,_task_from_dict
import mujoco,cyipopt
assert mujoco.__version__=='3.10.0'
plan=read(R/'plan.json')
groups=plan['groups']
assert plan['steps']==read(T/'config.json')['checkpoints']
assert plan['candidates']==[18000,21000,24000,25000]
for g,items in groups.items():
    assert len(items)==len(set(j['job_id'] for j in items))==(40 if g.startswith('mini') else 800)
    for j in items:
        c=shared(j) if g=='preset' else _config_from_dict(j['config'])
        assert _task_from_dict(j['task']).directory.is_dir() and c.fixed_training
        assert j["task"]["instructions"]==[j["instruction"]] and c.replan_steps==5
        if g=="preset":
            lab=read(BASE/j['label'])
            assert all([s['pregrasp'],s['postgrasp']]==j['bounds'] for s in lab['subtasks'])
        else: assert c.tolerance_mode=='off'
    print('checked',g,len(items))
assert all(x in groups['dataset'] for x in groups['mini_dataset'])
print('passed',mujoco.__version__,cyipopt.__version__)
