"""Shard whole H8 window pools by sample count. No persistent image cache."""
import json
from pathlib import Path

import numpy as np
from torch.utils.data import IterableDataset, get_worker_info

from panda_data import H, episode, sample, quota


def chunks(rows, source, shard, shards, epoch):
    ids = [i for i, r in enumerate(rows) if r["source"] == source]
    ids = np.random.default_rng([42, source, epoch]).permutation(ids)
    sizes = [rows[i]["frames"]-H+1 for i in ids]
    total = sum(sizes)
    begin, end = total*shard//shards, total*(shard+1)//shards
    offset = 0
    group = []
    for i, size in zip(ids, sizes, strict=True):
        if end <= offset:
            break
        if offset+size > begin:
            group.append((int(i), range(max(0, begin-offset), min(size, end-offset))))
            if len(group) == 8:
                yield group
                group = []
        offset += size
    if group:
        yield group


def stream(rows, stats, source, shard, shards, decode=True, skip=0):
    epoch = 0
    while True:
        rng = np.random.default_rng([42, source, shard, epoch])
        for group in chunks(rows, source, shard, shards, epoch):
            keys = [(i,k) for i, offsets in group for k in offsets]
            rng.shuffle(keys)
            cache = {}
            if skip >= len(keys):
                skip -= len(keys)
                continue
            for i, k in keys[skip:]:
                skip=0
                if not decode:
                    yield (i,k)
                    continue
                if i not in cache:
                    cache[i] = episode(rows[i],stats)
                yield sample(rows[i],cache[i],k)
            cache.clear()
        epoch += 1


def batches(rows, stats, rank, world, batch, worker, workers, decode=True, resume=0):
    shard = rank*workers+worker
    assert resume%workers==0
    seen=sum(quota(i,rank,world,batch) for i in range(worker,resume,workers))
    skip=[resume//workers*batch-seen,seen]
    pools = [stream(rows,stats,s,shard,world*workers,decode,skip[s]) for s in range(2)]
    step = worker+resume
    while True:
        n = quota(step,rank,world,batch)
        order = np.random.default_rng([42,rank,step]).permutation([0]*(batch-n)+[1]*n)
        yield [next(pools[s]) for s in order]
        step += workers


class PandaWindows(IterableDataset):
    def __init__(self, root: Path, rank, world, batch, resume):
        self.resume=resume
        self.args = (json.loads((root/"episodes.json").read_text()),
                     json.loads((root/"stats.json").read_text()),rank,world,batch)

    def __iter__(self):
        info = get_worker_info()
        yield from batches(*self.args, info.id if info else 0, info.num_workers if info else 1, resume=self.resume)
