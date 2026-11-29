"""Merge the best saved adaptation from the partial training run for research use."""
from pathlib import Path
import sys
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from echomamba.model import pretrained_model, adapt, merge
from echomamba.train import restore_parameters

if __name__=="__main__":
    folder=ROOT/"artifacts"
    state=torch.load(folder/"lora-r4-resume.pt",weights_only=True,map_location="cpu")
    cfg=state["config"]
    model=pretrained_model(folder/"videomamba_t16_k400_f32_res224.pth")
    adapt(model,cfg["method"],cfg["placement"],cfg["rank"])
    restore_parameters({n:p for n,p in model.named_parameters() if p.requires_grad},state["best_state"])
    merge(model)
    dest=folder/"lora-r4-partial-merged.pt"
    torch.save(model.eval().state_dict(),dest)
    print(f"Exported best validation epoch {state['best_epoch']} of {len(state['history'])} completed epochs to {dest}")
