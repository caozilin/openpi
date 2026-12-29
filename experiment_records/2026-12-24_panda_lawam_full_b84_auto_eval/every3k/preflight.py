"""Check sampler continuation and recipe on the deployment host, CPU only."""
import json,os,torch,sampler,model,recipe,action_diagnostics
from common import R,T,read
assert not torch.cuda.is_available()
assert sampler.__file__==str(R/'sampler.py') and action_diagnostics.HERE==R
assert recipe.load()==read(T/'config.json') and read(T/'stats.json')==read(R/'stats.json')
rows=read(R/'episodes.json')
for start,want in read(R/'windows.json').items():
    for rank in range(7):
        ids=next(sampler.batches(rows,None,rank,7,12,0,2,False,resume=int(start)))
        assert [[rows[i]['source'],rows[i]['path'],k] for i,k in ids]==want[rank]
    print('validated next batch',int(start)+1)
p=torch.nn.Parameter(torch.ones(4))
opt=recipe.make_optimizer([p],recipe.load())
p.grad=torch.ones_like(p)
opt.step()
other=recipe.make_optimizer([p],recipe.load())
other.load_state_dict(opt.state_dict())
assert recipe.set_step(other,recipe.load(),3001)==recipe.lr_at(recipe.load(),3001)
print('CPU optimizer roundtrip, continuation schedule, sampler and module imports OK')
