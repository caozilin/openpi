import ast
import json
import math

import torch
from recipe import HERE, build, load, lr_at, make_optimizer, set_step

c = load()
assert c == build()
assert c['gpus'] == c['fsdp_devices'] == 7 and c['global_batch'] == 84
assert c['max_steps'] == 25000 and c['warmup'] == 1500
assert c['accumulation'] == 1 and c['batch_per_gpu'] == 12
assert c['monitor']['steps'] == [1, 100, *range(500, 25001, 500)]
assert c['checkpoints'] == [*range(3000,25000,3000),25000]
assert not c['use_state'] and not c['training_time_rtc'] and not c['output_tolerance']
assert c['horizon'] == c['fps'] * c['horizon_sec'] == 8
assert c['views'] == ['main','wrist'] and c['action_dim'] == 7
assert (c['nominal_percent'], c['tolerance_percent']) == (67,33)
assert c['adamw']['betas'] == [0.9671875, 0.98359375]
assert math.isclose(c['adamw']['eps'],1e-8*math.sqrt(256/84))
source = HERE.parent / "2026-12-23_panda_lawam_action7_6733_lr25k/panda_data.py"
# Load only the exact quota function, without importing video/agent dependencies.
fn = next(n for n in ast.parse(source.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='quota')
scope = {}
exec(compile(ast.Module(body=[fn],type_ignores=[]),str(source),'exec'),scope)
quota = scope['quota']
p = torch.nn.Parameter(torch.tensor([0.1]))
opt = make_optimizer([p], c)
assert opt.param_groups[0]['betas'] == tuple(c['adamw']['betas'])
total = 0
rates = {}
prev = 0
for step in range(1,25001):
    lr = set_step(opt,c,step)
    assert lr == opt.param_groups[0]['lr'] and math.isfinite(lr)
    assert (lr>prev if step<=1500 else lr<prev)
    prev = lr
    if step in (1,1500,13250,25000):
        rates[step] = lr
    src = [quota(step-1,r,7,12) for r in range(7)]
    assert min(src)>=0 and max(src)<=12 and sum(src) in (27,28)
    total += sum(src)
    assert total == (step*84*33+50)//100
assert math.isclose(rates[1500],1e-4*math.sqrt(84/256))
assert math.isclose(rates[25000],rates[1500]*0.005)
assert total == 693000
print(json.dumps(dict(status='config_check_passed',local_torch=torch.__version__,optimizer='AdamW',
                      lr_at=rates,windows=25000*84,nominal=25000*84-total,tolerance=total,
                      checkpoints=c['checkpoints'],model_updates=0),indent=2))
