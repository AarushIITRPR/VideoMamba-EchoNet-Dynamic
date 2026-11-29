from pathlib import Path
import gc, hashlib, json
import cv2
import pandas as pd
import torch
from ..data import manifest
from ..model import DIGEST
from .adapters import count_budget
from .engine import fit
from .settings import (EPOCHS, BATCH, SEED, LR, CHECKPOINT_BLOCKS, OUT, PRIOR_RUNS,
                       FRACTIONS, RANKS, SELECTED_FRACTION, SELECTED_RANK)
def plan():
    designs=[]
    for q in FRACTIONS:
        designs.append((f"dense-p{round(100*q)}","dense",q,0))
        for r in RANKS:
            designs.append((f"lora-p{round(100*q)}-r{r}","lora",q,r))
    for kind in ("dora","convlora","adalora"):
        q,r=SELECTED_FRACTION,SELECTED_RANK
        designs.append((f"{kind}-p{round(q*100)}-r{r}",kind,q,r))
    return designs


def run_study(data_root, run_ids=None, epoch_budget=12):
    DATA_ROOT=Path(data_root)
    RUN_IDS=run_ids
    SESSION_EPOCH_BUDGET=epoch_budget
    designs=plan()
    if RUN_IDS is not None and set(RUN_IDS)-{s[0] for s in designs}: raise ValueError("Unrecognized run ID")
    print(pd.DataFrame(designs,columns=["run","method","train_fraction","rank"]).assign(
        trainable_at_fit=[count_budget(k,r) for _,k,_,r in designs]))
    splits=manifest(DATA_ROOT)
    cv2.setNumThreads(0)
    OUT.mkdir(exist_ok=True,parents=True)
    signature=dict(protocol="four-targets-v1",epochs=EPOCHS,batch=BATCH,seed=SEED,lr=LR,
                   readout_seed=2401,weights_sha=DIGEST,checkpoint_blocks=CHECKPOINT_BLOCKS,
                   gpu=torch.cuda.get_device_name(0),torch=str(torch.__version__),
                   cuda=str(torch.version.cuda),data_sha=hashlib.sha256((DATA_ROOT/"FileList.csv").read_bytes()).hexdigest())
    remaining=SESSION_EPOCH_BUDGET
    for spec in designs:
        if RUN_IDS is not None and spec[0] not in RUN_IDS: continue
        if remaining is not None and remaining<=0: break
        used,finished=fit(spec,splits,remaining,signature)
        if remaining is not None: remaining-=used
        gc.collect(); torch.cuda.empty_cache()
        if not finished: break

    results=[]
    for name,kind,q,r in designs:
        for base in [OUT]+([Path(PRIOR_RUNS)] if PRIOR_RUNS is not None else []):
            f=base/name/"result.json"
            if f.is_file():
                old=json.loads((f.parent/"config.json").read_text())
                if old!=dict(signature,kind=kind,frac=q,rank=r): raise ValueError(f"Incompatible saved run {name}")
                results.append(json.loads(f.read_text())); break
    if results:
        measured=pd.DataFrame(results)
        measured.to_csv(OUT/"measured_ablation.csv",index=False)
        print(measured[["run","mae","rmse","r2","pearson_r","bias","loa_lower","loa_upper","trainable",
                          "pct_restricted_dense","peak_allocated_mib","device_busy_pct","gpu_hours_train_val"]])
    print(f"{len(results)} / {len(designs)} completed. Outputs: {OUT}")


    return results
