"""Real 1228 matched observations, original nominal commands and relabelled bounds."""
import os
from pathlib import Path
import cv2
import numpy as np
import pyarrow.parquet as pq
import torch

cv2.setNumThreads(1)
ROOT=Path(os.environ['DATA'])
H=8

def quota(step,rank,world,batch):
    def cumulative(i):
        return (i*world*batch*33+50)//100
    return (cumulative(step+1)+rank)//world - (cumulative(step)+rank)//world

def episode(row,stats):
    cols=['image','wrist_image','actions','state','rotation_tolerance','nominal_episode_index',
          'trajectory_is_tolerance','effective_phase']
    table=pq.ParquetFile(ROOT/row['path']).read(columns=cols,use_threads=False)
    n=len(table)
    assert n==row['frames'] and (table['nominal_episode_index'].to_numpy()==row['nominal_index']).all()
    assert (table['trajectory_is_tolerance'].to_numpy()==row['source']).all()
    x,state,bounds=[np.array(table[key].to_pylist(),np.float32) for key in cols[2:5]]
    assert x.shape==state.shape==(n,7) and bounds.shape==(n,6)
    assert np.isfinite(x).all() and np.isfinite(state).all() and np.isin(x[:,6],[-1.,1.]).all()
    assert (bounds>=0).all() and (bounds<=np.pi/6+1e-6).all()
    lo,hi=[np.asarray(stats[k],np.float32) for k in ('q01','q99')]
    y=np.clip(2*(x-lo)/(hi-lo)-1,-1,1)
    y[:,6]=x[:,6]
    main,wrist=[table[key].combine_chunks().field('bytes') for key in cols[:2]]
    return main,wrist,torch.from_numpy(y),torch.from_numpy(state),torch.from_numpy(bounds),x,table['effective_phase'].to_numpy()

def rgb(data,k):
    bgr=cv2.imdecode(np.frombuffer(data[k].as_py(),np.uint8),cv2.IMREAD_COLOR)
    assert bgr.shape==(224,224,3)
    im=cv2.resize(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB),(256,256),interpolation=cv2.INTER_LINEAR)
    return torch.from_numpy(im).permute(2,0,1).contiguous()

def sample(row,data,k):
    main,wrist,y,state,bounds,_,_=data
    assert 0<=k<=len(y)-H
    return dict(primary_videos=torch.stack([rgb(main,k),rgb(main,min(k+H,len(y)-1))])[None],
                wrist_images=rgb(wrist,k)[None],state=state[k:k+1].clone(),action=y[k:k+H].clone(),
                lang=row['lang'],embodiment_id=25,action_hz=10.,source=row['source'],
                window=(row['path'],k),bounds=bounds[k:k+H].clone())
