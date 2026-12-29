"""SPAR phase-label packing: nonnegative signed radii, conservative centiradian binning."""
import math
AXES=('rx','ry','rz')
def encode_bounds(entry,j):
    phase=entry['goals'][j]['label_phase'] if j<len(entry['goals']) else 'strict'
    b=[0]*6 if phase=='strict' else entry['bounds'][phase]
    assert len(b)==6 and all(0<=v<=math.pi/6+1e-12 for v in b)
    compact=[math.floor(v*100+1e-9)/100 or 0 for v in b]
    return {a:compact[i*2:i*2+2] for i,a in enumerate(AXES)}
def values(prediction):
    rt=prediction['rotation_tolerance']
    assert set(rt)==set(AXES)
    bounds=[n for k in AXES for n in rt[k]]
    if len(bounds)!=6 or not all(math.isfinite(n) and n>=0 for n in bounds):
        raise ValueError('Expected six nonnegative finite angular bounds')
    return [min(n,math.pi/6) for n in bounds]
