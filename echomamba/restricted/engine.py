from pathlib import Path
import math, os, subprocess
import torch
from torch.nn import functional as F
from ..data import EchoVideos
from ..metrics import accuracy
from .adapters import Target, DENSE, allocate, ada_importance, ortho, prepare, target_modules
from .settings import BATCH, WORKERS, SEED, EPOCHS, LR, CHECKPOINT_BLOCKS, OUT, LOCAL_WEIGHTS, PRIOR_RUNS
import contextlib, csv, gc, json, shutil, threading, time
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def amp():
    return torch.autocast("cuda",dtype=torch.float16)

def forward_optimized(model,x):
    # Checkpoint individual blocks for training, using non-reentrant recomputation with frozen inputs.
    h=model.patch_embed.proj(x).flatten(3).permute(0,2,3,1)
    h=h+model.pos_embed[:,None,1:]+model.temporal_pos_embedding[:,:,None]
    cls=(model.cls_token+model.pos_embed[:,:1]).expand(len(x),-1,-1)
    h=torch.cat((cls,h.flatten(1,2)),dim=1)
    for layer in model.layers:
        h=checkpoint(layer,h,use_reentrant=False,preserve_rng_state=False) if model.training and CHECKPOINT_BLOCKS else layer(h)
    return model.head(model.norm_f(h[:,0])).flatten()

def atomic_save(payload,path):
    tmp=path.with_suffix(".tmp")
    torch.save(payload,tmp)
    os.replace(tmp,path)

def parameters_cpu(model):
    return {n:p.detach().to("cpu",copy=True) for n,p in model.named_parameters() if p.requires_grad}

def buffers_cpu(model):
    return {n:b.detach().to("cpu",copy=True) for n,b in model.named_buffers()
            if n.rsplit(".",1)[-1]=="mask" or n.rsplit(".",1)[-1].startswith(("ema_","unc_"))}

@torch.no_grad()
def restore(model,snapshot):
    train={n:p for n,p in model.named_parameters() if p.requires_grad}
    if train.keys()!=snapshot[0].keys(): raise ValueError("Incompatible checkpoint targets")
    for n,p in train.items(): p.copy_(snapshot[0][n])
    for n,b in model.named_buffers():
        if n in snapshot[1]: b.copy_(snapshot[1][n])

class UtilSampler:
    def __init__(self):
        self.stop=threading.Event()
        self.values=[]
    def __enter__(self):
        def poll():
            nvml_ok=True
            while not self.stop.is_set():
                try:
                    if nvml_ok:
                        self.values.append(float(torch.cuda.utilization(0)))
                    else:
                        ident=str(getattr(torch.cuda.get_device_properties(0),"uuid","0"))
                        proc=subprocess.run(["nvidia-smi","-i",ident,"--query-gpu=utilization.gpu",
                                             "--format=csv,noheader,nounits"],capture_output=True,
                                            text=True,timeout=3,check=True)
                        self.values.append(float(proc.stdout.strip()))
                except Exception:
                    if not nvml_ok: return
                    nvml_ok=False
                    continue
                self.stop.wait(2)
        self.thread=threading.Thread(target=poll,daemon=True)
        self.thread.start()
        return self
    def __exit__(self,*args):
        self.stop.set()
        self.thread.join()

def loader(ds, shuffle, seed):
    return DataLoader(ds,batch_size=BATCH,num_workers=WORKERS,shuffle=shuffle,pin_memory=True,
                      generator=torch.Generator().manual_seed(seed))
@torch.inference_mode()
def evaluate(model,dl):
    model.eval()
    rows=[]
    for clips,y,names in dl:
        estimates=[]
        for x in clips.unbind(1):
            with amp():
                estimates.append(forward_optimized(model,x.to("cuda",non_blocking=True)).float())
        p=torch.stack(estimates).mean(0).cpu().tolist()
        rows.extend({"video":n,"ef":v,"prediction":w} for n,v,w in zip(names,y.tolist(),p))
    return pd.DataFrame(rows)

def save_ba(df,path):
    a=(df.prediction+df.ef)/2
    d=df.prediction-df.ef
    fig,ax=plt.subplots(figsize=(5.5,3.7))
    ax.scatter(a,d,s=5,alpha=.27)
    for val,style in [(d.mean(),"-"),(d.mean()-1.96*d.std(),"--"),(d.mean()+1.96*d.std(),"--")]:
        ax.axhline(val,color="#006b61",linestyle=style)
    ax.set(xlabel="Mean of predicted and reference EF (points)",ylabel="Prediction minus reference (points)")
    fig.tight_layout(); fig.savefig(path,dpi=150); plt.close(fig)

def finite_json(d):
    return {k:(None if isinstance(v,(float,np.floating)) and not np.isfinite(v) else v) for k,v in d.items()}

def fit(spec,ds,remaining,signature):
    name,kind,frac,r=spec
    folder=OUT/name
    # A saved version may be mounted read-only. Copy a run just once, then continue locally.
    if not folder.exists() and PRIOR_RUNS is not None and (Path(PRIOR_RUNS)/name).is_dir():
        shutil.copytree(Path(PRIOR_RUNS)/name,folder)
    folder.mkdir(parents=True,exist_ok=True)
    config=dict(signature,kind=kind,frac=frac,rank=r)
    cfgfile=folder/"config.json"
    if cfgfile.exists() and json.loads(cfgfile.read_text())!=config:
        raise RuntimeError(f"Study settings changed for {name}; use a new OUTPUT_NAME.")
    cfgfile.write_text(json.dumps(config,indent=2))
    if (folder/"result.json").exists(): return 0,True
    train=EchoVideos(ds["TRAIN"],True,SEED,frac)
    val=loader(EchoVideos(ds["VAL"],False,SEED),False,SEED)
    model=prepare(kind,r,LOCAL_WEIGHTS,SEED).cuda()
    mods=[m for m in target_modules(model) if kind=="adalora"]
    trainable=[p for p in model.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(trainable,lr=LR,weight_decay=0.)
    scaler=torch.amp.GradScaler("cuda")
    history=[]; best=float("inf"); best_state=None; best_epoch=0
    cont=folder/"continue.pt"
    if cont.exists():
        state=torch.load(cont,map_location="cpu",weights_only=True)
        restore(model,state["current"]); opt.load_state_dict(state["optimizer"]); scaler.load_state_dict(state["scaler"])
        best,best_epoch,best_state=state["best"],state["best_epoch"],state["best_state"]
        history=state["history"]; del state
    start=len(history)
    until=EPOCHS if remaining is None else min(EPOCHS,start+remaining)
    for epoch in range(start,until):
        train.epoch=epoch
        batches=loader(train,True,SEED+epoch)
        model.train(); torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        begin=time.perf_counter()
        with UtilSampler() as sampler:
            for j,(clips,y,_) in enumerate(batches):
                x=clips[:,0].to("cuda",non_blocking=True)
                y=y.to("cuda",non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with amp():
                    pred=forward_optimized(model,x).float()
                loss=F.mse_loss(pred,y)
                if mods: loss=loss+.01*ortho(mods)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                oldscale=scaler.get_scale() if mods else None
                scaler.step(opt); scaler.update()
                if mods and scaler.get_scale()>=oldscale:
                    ada_importance(mods)
                    progress=(epoch+(j+1)/len(batches))/EPOCHS
                    if progress<=.80 and ((j+1)%100==0 or j+1==len(batches)):
                        allocate(mods,progress)
                    # Ensure the final mask is fixed before selecting any validation checkpoint.
                    if (epoch+j/len(batches))/EPOCHS<.80<=progress: allocate(mods,.80)
            if mods and epoch+1==math.ceil(.80*EPOCHS) and sum(int(m.mask.sum()) for m in mods)!=len(mods)*r:
                allocate(mods,.80)
            torch.cuda.synchronize(); training_seconds=time.perf_counter()-begin
            allocated=torch.cuda.max_memory_allocated()/2**20; reserved=torch.cuda.max_memory_reserved()/2**20
            scores=evaluate(model,val)
            mae=float((scores.prediction-scores.ef).abs().mean())
            if not math.isfinite(mae): raise RuntimeError("Nonfinite validation predictions")
            torch.cuda.synchronize(); elapsed=time.perf_counter()-begin
        eligible=not mods or epoch+1>=math.ceil(.80*EPOCHS)
        current=(parameters_cpu(model),buffers_cpu(model))
        if eligible and mae<best: best,best_epoch,best_state=mae,epoch+1,current
        history.append(dict(epoch=epoch+1,val_mae=mae,train_seconds=training_seconds,epoch_seconds=elapsed,
                            peak_allocated_mib=allocated,peak_reserved_mib=reserved,
                            util_sum=sum(sampler.values),util_samples=len(sampler.values)))
        atomic_save(dict(current=current,optimizer=opt.state_dict(),scaler=scaler.state_dict(),best=best,best_epoch=best_epoch,
                         best_state=best_state,history=history),cont)
        pd.DataFrame(history).to_csv(folder/"epochs.csv",index=False)
        print(f"{name} {epoch+1}/{EPOCHS}  val MAE {mae:.3f}  {elapsed/60:.1f} min",flush=True)
    if until<EPOCHS:return until-start,False
    restore(model,best_state)
    pred=evaluate(model,loader(EchoVideos(ds["TEST"],False,SEED),False,SEED))
    result=accuracy(pred.ef,pred.prediction)
    pred.to_csv(folder/"test_predictions.csv",index=False)
    save_ba(pred,folder/"bland_altman.png")
    atomic_save({"trainable":best_state[0],"buffers":best_state[1],"config":config},folder/"best.pt")
    n=sum(p.numel() for p in trainable)
    active=n
    if mods:
        active=sum(int(m.mask.sum())*(m.rows+m.cols+1) for m in mods)
        pd.DataFrame([{"target":k,"active":int(m.mask.sum()),"capacity":len(m.mask)} for k,m in model.named_modules()
                      if isinstance(m,Target)]).to_csv(folder/"active_ranks.csv",index=False)
    samples=sum(h["util_samples"] for h in history)
    result.update(run=name,method=kind,rank=r or None,fraction=frac,train_videos=len(train),test_videos=len(pred),
                  trainable=n,pct_restricted_dense=100*n/DENSE,pct_all_model=100*n/6933121,active_trainables=active,
                  best_epoch=best_epoch,val_mae=best,peak_allocated_mib=max(h["peak_allocated_mib"] for h in history),
                  peak_reserved_mib=max(h["peak_reserved_mib"] for h in history),
                  device_busy_pct=sum(h["util_sum"] for h in history)/samples if samples else None,
                  utilization_samples=samples,device=torch.cuda.get_device_name(),gpu_count_used=1,
                  gpu_hours_train_val=sum(h["epoch_seconds"] for h in history)/3600,
                  gpu_hours_train=sum(h["train_seconds"] for h in history)/3600)
    if not all(np.isfinite(result[k]) for k in ("mae","rmse","bias","loa_lower","loa_upper")):
        raise RuntimeError("Nonfinite held-out results")
    tmp=folder/"result.tmp"; tmp.write_text(json.dumps(finite_json(result),indent=2,allow_nan=False)); tmp.replace(folder/"result.json")
    return until-start,True
