import math
import torch
from torch import nn
from torch.nn import functional as F
from ..model import pretrained_model
# Adapter modules. All dimensions below are output rows by input columns.
class Target(nn.Module):
    def __init__(self, weight, bias, kind, rank, family, reverse=False):
        super().__init__()
        self.kind, self.family, self.reverse = kind, family, reverse
        self.is_patch = weight.ndim == 5
        self.base = nn.Parameter(weight.detach().clone(), requires_grad=kind == "dense")
        self.register_buffer("offset", None if bias is None else bias.detach().clone())
        self.rows, self.cols = weight.shape[0], weight.numel() // weight.shape[0]
        self.rank = 0 if kind == "dense" else rank
        if kind == "dense":
            return
        if not 1 <= rank <= min(self.rows, self.cols):
            raise ValueError("rank exceeds a target matrix dimension")
        k = rank + 2 if kind == "adalora" else rank
        if k > min(self.rows, self.cols):
            raise ValueError("AdaLoRA warm-start rank exceeds matrix capacity")
        self.down = nn.Parameter(torch.empty(k, self.cols))
        self.up = nn.Parameter(torch.zeros(self.rows, k))
        nn.init.kaiming_uniform_(self.down, a=math.sqrt(5))
        if kind == "dora":
            self.magnitude = nn.Parameter(weight.detach().flatten(1).norm(dim=1))
        if kind == "adalora":
            nn.init.orthogonal_(self.down)
            nn.init.orthogonal_(self.up)
            self.sigma = nn.Parameter(torch.zeros(k))
            self.register_buffer("mask", torch.ones(k))
            for label, p in (("a", self.down), ("b", self.up), ("e", self.sigma)):
                self.register_buffer("ema_"+label, torch.zeros_like(p))
                self.register_buffer("unc_"+label, torch.zeros_like(p))
        if kind == "convlora":
            self.router = nn.Linear(k, 3)
            self.experts = nn.ModuleList(nn.Conv2d(k,k,3,padding=1,groups=k,bias=False) for _ in (1,2,4))

    def apply_base(self, x, weight, bias):
        if self.is_patch:
            return F.conv3d(x, weight, bias, stride=(1,16,16))
        return F.linear(x, weight, bias)

    def spatial_update(self, x):
        k = self.rank
        if self.is_patch:
            h = F.conv3d(x, self.down.view(k,3,1,16,16), stride=(1,16,16))
            b, _, frames, height, width = h.shape
            grid = h.transpose(1,2).reshape(b*frames,k,height,width)
        else:
            z = F.linear(x, self.down)
            if self.reverse:
                z = z.flip([1])
            cls, patches = z[:, :1], z[:, 1:]
            b, frames, height, width = z.shape[0], 32, 7, 7
            grid = patches.reshape(b*frames,height,width,k).permute(0,3,1,2)
        probs = self.router(grid.mean(dim=(2,3))).softmax(dim=-1)
        mixed = torch.zeros_like(grid)
        for idx, (scale, conv) in enumerate(zip((1,2,4), self.experts)):
            large = grid if scale == 1 else F.interpolate(grid,scale_factor=scale,mode="bilinear",align_corners=False)
            y = conv(large)
            if scale != 1:
                y = F.adaptive_avg_pool2d(y, (height,width))
            mixed = mixed + y * probs[:,idx,None,None,None]
        tokens = mixed.permute(0,2,3,1).reshape(b,frames*height*width,k)
        if self.is_patch:
            return F.linear(tokens,self.up).view(b,frames,height,width,self.rows).permute(0,4,1,2,3)
        tokens = torch.cat((cls,tokens),dim=1)
        return F.linear(tokens.flip([1]) if self.reverse else tokens,self.up)

    def forward(self, x):
        if self.kind == "dense":
            return self.apply_base(x,self.base,self.offset)
        if self.kind == "convlora":
            return self.apply_base(x,self.base,self.offset) + self.spatial_update(x)
        with torch.autocast(device_type=x.device.type,enabled=False):
            w = self.base.flatten(1)
            left = self.up if self.kind != "adalora" else self.up * (self.sigma*self.mask)
            w = w + left @ self.down
            if self.kind == "dora":
                w = (self.magnitude / w.norm(dim=1).detach().clamp_min(1e-8))[:,None] * w
        return self.apply_base(x,w.reshape_as(self.base),self.offset)

class SelectiveProjection(nn.Module):
    def __init__(self, old, kind, rank, reverse):
        super().__init__()
        step, write, read = old.weight.detach().split((12,16,16))
        self.register_buffer("step",step.clone())
        self.write = Target(write,None,kind,rank,"write",reverse)
        self.read = Target(read,None,kind,rank,"read",reverse)

    def forward(self,x):
        return torch.cat((F.linear(x,self.step),self.write(x),self.read(x)),dim=-1)

def target_modules(model):
    return [m for m in model.modules() if isinstance(m,Target)]

def prepare(kind, rank, weights, seed):
    torch.manual_seed(seed)
    model = pretrained_model(weights)
    # A K400 action classifier has no EF output. Fix a scale-appropriate EF readout for every arm.
    g = torch.Generator().manual_seed(2401)
    with torch.no_grad():
        model.head.weight.copy_(12.2 * F.normalize(torch.randn(1,192,generator=g),dim=1))
        model.head.bias.fill_(55.)
    model.requires_grad_(False)
    old = model.patch_embed.proj
    model.patch_embed.proj = Target(old.weight,old.bias,kind,rank,"patch")
    for layer in model.layers:
        for suffix in ("","_b"):
            mixer = layer.mixer
            xname,dname = "x_proj"+suffix, "dt_proj"+suffix
            setattr(mixer,xname,SelectiveProjection(getattr(mixer,xname),kind,rank,bool(suffix)))
            old = getattr(mixer,dname)
            setattr(mixer,dname,Target(old.weight,old.bias,kind,rank,"delta",bool(suffix)))
    targets = target_modules(model)
    allowed = {id(p) for m in targets for p in m.parameters() if p.requires_grad}
    trained = {n:p for n,p in model.named_parameters() if p.requires_grad}
    assert len(targets)==145 and {id(p) for p in trained.values()} == allowed
    assert all(not p.requires_grad for p in model.head.parameters())
    assert sum(p.numel() for p in trained.values()) == count_budget(kind,rank)
    return model

DENSE = 192*768 + 48*(16*384 + 16*384 + 384*12)
WIDTH_SUM = 960 + 48*(400+400+396)
MODULES = 145
def count_budget(kind,r):
    if kind == "dense": return DENSE
    if kind == "dora": return WIDTH_SUM*r + 192+48*(16+16+384)
    if kind == "convlora": return WIDTH_SUM*r + MODULES*(30*r+3)
    if kind == "adalora": return (WIDTH_SUM+MODULES)*(r+2)
    return WIDTH_SUM*r

def ortho(modules):
    penalties=[]
    for m in modules:
        eye=torch.eye(len(m.sigma),device=m.sigma.device)
        penalties.append((m.down@m.down.T-eye).square().mean()+(m.up.T@m.up-eye).square().mean())
    return torch.stack(penalties).mean()

@torch.no_grad()
def ada_importance(modules):
    for m in modules:
        for label,p in (("a",m.down),("b",m.up),("e",m.sigma)):
            v=(p*p.grad).abs()
            avg,unc=getattr(m,"ema_"+label),getattr(m,"unc_"+label)
            avg.lerp_(v,.15)
            unc.lerp_((v-avg).abs(),.15)

@torch.no_grad()
def allocate(modules, progress):
    # Cosized targets compete across blocks/directions, maintaining an exact parameter budget per family.
    decay=max(0.,min(1.,(progress-.15)/.65))
    for family in ("patch","write","read","delta"):
        group=[m for m in modules if m.family==family]
        width=len(group[0].sigma)
        keep=round(len(group)*(group[0].rank+(width-group[0].rank)*(1-decay)**3))
        scores=torch.stack([m.ema_e*m.unc_e+(m.ema_a*m.unc_a).mean(1)+(m.ema_b*m.unc_b).mean(0) for m in group])
        order=scores.flatten().argsort(descending=True,stable=True)
        mask=torch.zeros_like(scores).flatten()
        mask[order[:keep]]=1.
        for m,new in zip(group,mask.view_as(scores)):
            m.mask.copy_(new)
