"""Test routing and success ranking without hardware or new rollouts."""
from pathlib import Path
import tempfile
from unittest.mock import patch
import audit,common
from common import read,commit,tasks

plan=read(Path('plan.json'))
assert plan['steps']==[3000,6000,9000,12000,15000,18000,21000,24000,25000]
def fake(j,s,h):
    # The 3k and 25k models would win if the wrong steps or dataset results were used.
    threshold=10 if s==3000 or (j['group']=='dataset' and s==25000) else (8 if s==21000 else 5)
    return dict(task=j['name'],seed=j['seed'],sampling_seed=j['sampling_seed'],success=j['episode_index']<threshold,
                reason='synthetic',attempts=1,physics='same',initial='same')
with tempfile.TemporaryDirectory() as tmp:
    p=Path(tmp)
    commit(p/'plan.json',plan)
    with patch.object(common,'R',p),patch.object(audit,'R',p),patch.object(audit,'audit_job',fake):
        def evaluate(phase,selected=None):
            for step,g in tasks(phase,plan,selected):
                for j in plan['groups'][g]:
                    f=common.root(g,step)/j['name']/str(j['seed'])
                    f.mkdir(parents=True,exist_ok=True)
                    (f/'result.json').touch()
            audit.run(phase)
        for step in plan['steps']:
            commit(p/f'weights_{step}.json',dict(sha=str(step)))
            evaluate(str(step))
        audit.select()
        assert read(p/'selection.json')['winner']==21000
        evaluate('final',21000)
        assert read(p/'summary_final.json')['reused_dataset']==40
        assert len(list((p/'episodes').glob('*/*/*/*/result.json')))==3080
        print('PASS simulated schedule, four late candidates, 720 interim + 2360 new final, 40 reused')
