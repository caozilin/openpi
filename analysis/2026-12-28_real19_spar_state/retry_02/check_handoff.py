"""Verify the completed preflight handoff against the now-local PI05 exports."""
from pathlib import Path
import json,hashlib
root=Path('/root/czl/runs/real19_pair_ttc_20261228')
assert Path.cwd()==root/'spar'
handoff=json.loads((root/'retry_02/handoff.json').read_bytes())
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
backup=root/'retry_02/first'
assert digest(backup/'preflight.log')==handoff['failed_preflight']
assert (backup/'preflight.exit').read_text().strip()=='1'
assert 'torch.OutOfMemoryError' in (backup/'preflight.log').read_text()
assert (backup/'queue.exit').read_text().strip().endswith(' 1')
lines=(root/'ram_spar.log').read_text().splitlines()
assert 'BOTH PI05 JOBS FINISHED WITH ALL SIX EXPORTS' in lines
assert any('INPUTS VERIFIED 380' in line for line in lines)
assert (root/'pair.exit').read_text().strip().endswith(' 0')
assert len(handoff['files'])==42
for j in ['original','tokens']:
    folder=root/j
    assert (folder/'train.exit').read_text().strip()=='0'
    assert json.loads((folder/'complete-15000.json').read_bytes())['step']==15000
    for s in (9000,12000,15000):
        d=folder/'weights'/str(s)
        meta=json.loads((d/'receipt.json').read_bytes())
        assert meta['verified'] and meta['step']==s and not (d/'changed.bin').exists()
        paths=[p for p in d.rglob('*') if p.is_file()]
        assert len(paths)==6
        for p in paths:assert digest(p)==handoff['files'][str(p.relative_to(root))]
        assert len(handoff['files'][str((d/'changed.bin').relative_to(root))])==64
print('RETRY_AFTER_VERIFIED_PI05_LOCAL_RETENTION',handoff['time'],flush=True)
