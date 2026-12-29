import math,random
from typing import Any
def build_step_plan(
    recs_by_ep: dict[int, dict[str, Any]],
    total_steps: int,
    world_size: int,
    grad_accum: int,
    sampler_seed: int,
) -> list[list[list[int]]]:
    """Build deterministic 67/33 nominal/tolerance plan with horizontal length-aligned microbatches.

    Returns `plan[step_idx][rank][mb_idx] -> episode_id` where step_idx is 0-based (step 1..total_steps).
    """
    global_batch = world_size * grad_accum
    # Round the cumulative count, not each individual update. For GB=16
    # every 25 updates contain exactly 268 nominal and 132 tolerance draws.
    def nominal_count(steps):
        return (steps * global_batch * 67 + 50) // 100
    nom_pool = sorted(ep for ep, r in recs_by_ep.items() if int(r["observation_source"]) == 0)
    tol_pool = sorted(ep for ep, r in recs_by_ep.items() if int(r["observation_source"]) == 1)
    assert nom_pool and tol_pool

    rng = random.Random(sampler_seed)

    def _draw_cycle(pool: list[int], total_needed: int) -> list[int]:
        out: list[int] = []
        while len(out) < total_needed:
            buf = list(pool)
            rng.shuffle(buf)
            # Keep per-cycle coverage even if a global batch crosses a reshuffle.
            if out:
                width=11 if len(pool)==640 else 6
                previous=set(out[-width:])
                for i in range(width):
                    if buf[i] in previous:
                        j=next(j for j in range(width,len(buf)) if buf[j] not in previous)
                        buf[i],buf[j]=buf[j],buf[i]
            out.extend(buf)
        return out[:total_needed]

    nom_stream = _draw_cycle(nom_pool, nominal_count(total_steps))
    tol_stream = _draw_cycle(tol_pool, total_steps * global_batch - nominal_count(total_steps))

    plan: list[list[list[int]]] = []
    for s in range(total_steps):
        a, b = nominal_count(s), nominal_count(s + 1)
        batch_eps = nom_stream[a:b] + tol_stream[s * global_batch - a : (s + 1) * global_batch - b]
        assert len(batch_eps) == global_batch
        # Sort descending by turn count (correlates >0.998 with exact token length) then episode id
        batch_eps.sort(key=lambda ep: (len(recs_by_ep[ep]["turns"]), ep), reverse=True)
        # Horizontal slices: mb 0 = top world_size longest, mb 1 = next world_size, ..., mb ga-1 = shortest
        per_rank: list[list[int]] = [[] for _ in range(world_size)]
        for m in range(grad_accum):
            row = batch_eps[m * world_size : (m + 1) * world_size]
            for r in range(world_size):
                per_rank[r].append(row[r])
        plan.append(per_rank)
    return plan


def lr_multiplier(step: int, warmup_steps: int, total_steps: int, min_lr_ratio: float) -> float:
    """1-based step linear warmup followed by cosine decay to min_lr_ratio."""
    if warmup_steps > 0 and step <= warmup_steps:
        return float(step) / float(warmup_steps)
    denom = max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, float(step - warmup_steps) / float(denom)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr_ratio + (1.0 - min_lr_ratio) * cosine


