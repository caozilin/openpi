"""SPAR V6 unmodified full policy, FP32 master weights, BF16 FSDP2 compute."""
from __future__ import annotations
import hashlib, json, math, gc, time, os, sys
from datetime import timedelta
from pathlib import Path
from contextlib import nullcontext
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
import torch.distributed as dist
from torch.distributed.fsdp import MixedPrecisionPolicy,fully_shard
from transformers import AutoProcessor,AutoModelForImageTextToText
from episode_format import encode_episode,verify_template_parity
class EpisodeLossModule(nn.Module):
    """Forward full episode and return summed unweighted CE loss over valid assistant tokens."""

    def __init__(self, policy: nn.Module, ce_chunk_size: int = 512, activation_offload: bool = False):
        super().__init__()
        self.policy = policy
        self.ce_chunk_size = int(ce_chunk_size)
        self.activation_offload = bool(activation_offload)

    def forward(
        self,
        *,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None,
        loss_mask: torch.Tensor,
        pixel_values: torch.Tensor,
        image_grid_thw: torch.Tensor,
        mm_token_type_ids: torch.Tensor,
        activation_offload: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        use_offload = self.activation_offload if activation_offload is None else bool(activation_offload)
        ctx = torch.autograd.graph.save_on_cpu(pin_memory=False) if use_offload else nullcontext()
        with ctx:
            hidden = self.policy.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
                mm_token_type_ids=mm_token_type_ids,
                use_cache=False,
            ).last_hidden_state

        # Causal shift: position t predicts token t+1 where loss_mask[:, t+1] is True
        shift_mask = loss_mask[:, 1:]
        b_idx, t_idx = torch.nonzero(shift_mask, as_tuple=True)
        targets = input_ids[b_idx, t_idx + 1]
        n_tokens = targets.numel()
        if n_tokens == 0:
            raise ValueError("Episode batch has 0 supervised assistant tokens")

        lm_head = self.policy.get_output_embeddings()
        total_loss = torch.zeros((), device=hidden.device, dtype=torch.float32)
        chunk = self.ce_chunk_size
        for start in range(0, n_tokens, chunk):
            stop = min(n_tokens, start + chunk)
            h_chunk = hidden[b_idx[start:stop], t_idx[start:stop]]
            y_chunk = targets[start:stop]

            def _chunk_ce(feat: torch.Tensor, lbl: torch.Tensor) -> torch.Tensor:
                logits = lm_head(feat).float()
                if hasattr(self,"collect_tokens"):
                    with torch.no_grad():
                        self.collect_tokens.append(dict(gold=lbl.tolist(),pred=logits.argmax(-1).tolist(),nll=F.cross_entropy(logits,lbl,reduction="none").tolist()))
                return F.cross_entropy(logits, lbl, reduction="sum")

            total_loss = total_loss + checkpoint(_chunk_ce, h_chunk, y_chunk, use_reentrant=False)

        return total_loss, torch.tensor(n_tokens, device=hidden.device, dtype=torch.int64)
def pack_single_episode(
    sample: dict[str, torch.Tensor],
    device: torch.device,
    *,
    omit_mask_on_mb1: bool = True,
) -> dict[str, Any]:
    ids = sample["input_ids"].unsqueeze(0)
    loss_mask = sample["loss_mask"].unsqueeze(0)
    mm_types = sample["mm_token_type_ids"].unsqueeze(0)
    seq_len = int(ids.shape[1])
    attn = None if omit_mask_on_mb1 else torch.ones((1, seq_len), dtype=torch.long, device=device)
    return {
        "input_ids": ids.to(device, non_blocking=True),
        "attention_mask": attn,
        "loss_mask": loss_mask.to(device, non_blocking=True),
        "mm_token_type_ids": mm_types.to(device, non_blocking=True),
        "pixel_values": sample["pixel_values"].to(device, non_blocking=True),
        "image_grid_thw": sample["image_grid_thw"].to(device, non_blocking=True),
        "_seq_len": seq_len,
    }


def write_token_audit(root, step, episode, rec, processor, chunks):
    from episode_format import format_think_assistant_segment
    gold = processor.tokenizer([format_think_assistant_segment(t["assistant"]["think"]) for t in rec["turns"]], add_special_tokens=False)["input_ids"]
    data = {k:sum([c[k] for c in chunks],[]) for k in ("gold","pred","nll")}
    assert data["gold"]==sum(gold,[])
    data.update(step=step,episode=episode,lens=list(map(len,gold)),vocab={str(i):processor.tokenizer.decode([i]) for i in sorted(set(data["gold"]+data["pred"]))})
    (root/f"native_{step}_{episode}.json").write_text(json.dumps(data))


def lr_multiplier(step: int, warmup_steps: int, total_steps: int, min_lr_ratio: float) -> float:
    """1-based step linear warmup followed by cosine decay to min_lr_ratio."""
    if warmup_steps > 0 and step <= warmup_steps:
        return float(step) / float(warmup_steps)
    denom = max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, float(step - warmup_steps) / float(denom)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr_ratio + (1.0 - min_lr_ratio) * cosine



def build(device,base):
    from grouping import enable
    enable()
    policy=AutoModelForImageTextToText.from_pretrained(base,dtype=torch.bfloat16,device_map={'':device},attn_implementation='sdpa',local_files_only=True)
    policy.config.use_cache=False
    policy.requires_grad_(True)
    policy.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    policy.train()
    assert all(t.requires_grad for t in policy.parameters())
    assert sum(t.numel() for t in policy.parameters())==9409813744
    loss=EpisodeLossModule(policy,ce_chunk_size=256,activation_offload=False)
    mp=MixedPrecisionPolicy(param_dtype=torch.bfloat16,reduce_dtype=torch.float32)
    for block in policy.model.language_model.layers:
        fully_shard(block.float(),mp_policy=mp)
    fully_shard(policy.model.language_model.embed_tokens.float(),mp_policy=mp)
    fully_shard(policy.model.visual.float(),mp_policy=mp)
    for p in policy.parameters():
        if p.dtype!=torch.float32:
            p.data=p.data.float()
    fully_shard(loss,mp_policy=mp)
    parts=list(policy.named_parameters())
    assert len(parts)==760 and all(t.dtype==torch.float32 and t.requires_grad for _,t in parts)
    opt=torch.optim.AdamW([dict(params=[v for k,v in parts if not k.startswith('model.visual.')],lr=2e-6),
                           dict(params=[v for k,v in parts if k.startswith('model.visual.')],lr=5e-7)],
                          betas=(.9,.999),eps=1e-8,weight_decay=0,foreach=False,fused=True)
    gc.collect()
    torch.cuda.empty_cache()
    return policy,loss,opt

def setup(root):
    rank=int(os.environ['LOCAL_RANK'])
    device=torch.device('cuda',rank)
    torch.cuda.set_device(device)
    dist.init_process_group('nccl',device_id=device,timeout=timedelta(minutes=45))
    assert dist.get_world_size()==8
    torch.manual_seed(2026)
    dataset=root/'state_view'
    raw=(dataset/'all_turns.jsonl').read_bytes()

    assert hashlib.sha256(raw).hexdigest()==json.loads((root/'training_request.json').read_bytes())['labels_sha256']
    rows=list(map(json.loads,raw.splitlines()))
    assert len(rows)==380 and all(e['episode']==i and e['observation_source'] in (0,1) for i,e in enumerate(rows)) and sum(e['observation_source'] for e in rows)==76
    proc=AutoProcessor.from_pretrained('/root/czl/SPAR-9B-CoSFT',local_files_only=True)
    proc.image_processor.do_resize=False
    verify_template_parity(proc)
    lengths=json.loads((root/'lengths.json').read_bytes())['episodes']
    policy,wrapped,opt=build(device,'/root/czl/SPAR-9B-CoSFT')
    return rank,device,proc,rows,lengths,policy,wrapped,opt


def group(k):
    if k.startswith('model.visual.merger.'):return 'merger'
    if k.startswith('model.visual.'):return 'vit'
    if k.startswith('lm_head.'):return 'head'
    if 'embed_tokens' in k:return 'embedding'
    return 'language'

def evidence(policy,device):
    sums={k:torch.zeros((),device=device) for k in ('vit','merger','language','embedding','head')}
    missing=[k for k,v in policy.named_parameters() if v.grad is None]
    assert not missing,missing[:10]
    for k,t in policy.named_parameters():
        sums[group(k)]+=t.grad.to_local().detach().norm().square()
    buf=torch.stack(list(sums.values()))
    dist.all_reduce(buf)
    result=dict(zip(sums,buf.sqrt().tolist()))
    assert all(math.isfinite(v) and v>0 for v in result.values()),result
    return result

def update(state,root,step,plan):
    rank,device,proc,rows,lengths,policy,wrapped,opt=state
    t0=time.monotonic()
    opt.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats(device)
    indices=sum(plan,[])
    assert len(set(indices))==16
    gsuper=sum(lengths[i]['assistant_tokens'] for i in indices)
    gtrue=sum(lengths[i]['total_tokens'] for i in indices)
    mult=lr_multiplier(step,67,800,.1)
    n_tol=sum(rows[i]['observation_source'] for i in indices)
    opt.param_groups[0]['lr']=2e-6*mult
    opt.param_groups[1]['lr']=5e-7*mult
    # Reduce-scatter each time. Delaying reduction would keep a complete 9.4B gradient on every GPU.
    wrapped.set_requires_gradient_sync(True)
    loss_total=torch.zeros((),device=device)
    ns=0;seq=0
    for ep in plan[rank]:
        sample=encode_episode(proc,root/'state_view',rows[ep])
        batch=pack_single_episode(sample,device)
        n=batch.pop('_seq_len')
        assert n==lengths[ep]['total_tokens']
        with torch.autocast('cuda',dtype=torch.bfloat16):
            loss_sum,cnt=wrapped(**batch,activation_offload=True)
        (loss_sum*(8/gsuper)).backward()
        loss_total+=loss_sum.detach()
        ns+=int(cnt);seq+=n
        del sample,batch,loss_sum
    norms=evidence(policy,device) if step in (1,2) or step%100==0 else None
    norm=nn.utils.clip_grad_norm_(policy.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    assert len(opt.state)==760
    if step<=2:assert all(st['exp_avg'].dtype==torch.float32 for st in opt.state.values())
    opt.zero_grad(set_to_none=True)
    dist.all_reduce(loss_total)
    sizes=torch.tensor([seq,ns],device=device)
    dist.all_reduce(sizes)
    assert sizes.tolist()==[gtrue,gsuper]
    peak=torch.tensor([torch.cuda.max_memory_allocated(device),torch.cuda.max_memory_reserved(device)],device=device)
    dist.all_reduce(peak,op=dist.ReduceOp.MAX)
    torch.cuda.synchronize()
    dt=time.monotonic()-t0
    row=dict(step=step,loss=loss_total.item()/gsuper,grad_norm=norm.item(),groups=norms,
          lr_language=opt.param_groups[0]['lr'],lr_vision=opt.param_groups[1]['lr'],step_seconds=round(dt,4),
          peak_alloc_MiB=peak[0].item()//2**20,peak_reserved_MiB=peak[1].item()//2**20,global_true_tokens=gtrue,
          global_supervised_tokens=gsuper,global_episodes=16,nominal_episodes=16-n_tol,tolerance_episodes=n_tol,offload_mbs=16,
          episodes_per_sec=16/dt,supervised_tok_per_sec=gsuper/dt,elapsed_seconds=time.monotonic()-T0,episode_ids=indices)
    if rank==0:print('UPDATE',json.dumps(row),flush=True)
    return row
T0=time.monotonic()
if __name__=='__main__':
    root=Path(__file__).resolve().parents[1]
    state=setup(root)
    longest=sorted(range(380),key=lambda i:state[4][i]['total_tokens'],reverse=True)[:16]
    ordinary=json.loads((root/'plan.json').read_bytes())[0]
    stress=[[longest[j+8],longest[j]] for j in range(8)]
    for i,p in enumerate([ordinary,stress,ordinary],1):update(state,root,i,p)
    dist.destroy_process_group()
