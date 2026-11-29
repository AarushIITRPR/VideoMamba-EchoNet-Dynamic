"""Figures for the restricted VideoMamba report. With --measured, read notebook output."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import LinearSegmentedColormap

METHODS = ("dense","lora","dora","convlora","adalora")
NAMES = ("Dense","LoRA","DoRA","Conv-LoRA","AdaLoRA")
RANK_GRID = (1,2,4,8,12)
Q_GRID = (.01,.10,.25,.50,1.)

def study_figures(df, output, measured):
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    status="Measured" if measured else "Course report:"
    plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False,
                         "pdf.fonttype":42,"axes.titlelocation":"left","axes.titleweight":"bold"})
    data=np.full((5,6),np.nan)
    for i,q in enumerate(Q_GRID):
        for j,r in enumerate((0,)+RANK_GRID):
            m="dense" if r==0 else "lora"
            subset=df[(df.method==m)&np.isclose(df.fraction,q)]
            if r: subset=subset[subset["rank"]==r]
            if len(subset)==1:data[i,j]=subset.iloc[0].mae
    if np.isfinite(data).any():
        cmap=LinearSegmentedColormap.from_list("ef",["#145950","#559689","#b9d8ce","#f4f4e7"])
        cmap.set_bad("#e9edf0")
        fig,ax=plt.subplots(figsize=(7.2,2.65),layout="constrained")
        im=ax.imshow(data,cmap=cmap,aspect="auto")
        ax.set_xticks(range(6),["Dense","r1","r2","r4","r8","r12"])
        ax.set_yticks(range(5),["1%","10%","25%","50%","100%"])
        ax.set_ylabel("Training labels")
        for (i,j),v in np.ndenumerate(data):
            if np.isfinite(v):
                ax.text(j,i,f"{v:.2f}",ha="center",va="center",color="white" if im.norm(v)<.46 else "#163532")
            else: ax.text(j,i,"–",ha="center",va="center",color="#667")
        ax.add_patch(Rectangle((2.52,2.52),.96,.96,linewidth=2.2,edgecolor="#a84617",facecolor="none"))
        ax.set_title(status+" test MAE by training fraction and rank")
        fig.colorbar(im,ax=ax,label="EF points",shrink=.9)
        fig.savefig(output/"rank-fraction.pdf",bbox_inches="tight"); plt.close(fig)
    selected=df[np.isclose(df.fraction,.5)&((df.method=="dense")|(df["rank"]==4))].copy()
    if len(selected):
        selected=selected.set_index("method").reindex(METHODS)
        fig,axes=plt.subplots(1,2,figsize=(7.2,2.75),layout="constrained",width_ratios=[1.15,1])
        y=np.arange(5)
        for ax,column,scale,title,fmt in ((axes[0],"trainable",1e3,"Allocated trainable weights (thousands)",".1f"),
                                        (axes[1],"gpu_hours_train_val",1,"GPU-hours" if measured else "Estimated GPU-hours",".2f")):
            vals=selected[column].to_numpy(dtype=float)/scale
            ax.barh(y,vals,color=["#526577","#14675f","#368578","#53a497","#75b6a6"],height=.61)
            for yi,v in zip(y,vals):
                if np.isfinite(v): ax.text(v,yi,"  "+format(v,fmt),va="center",fontsize=8)
            ax.set_yticks(y,NAMES if ax is axes[0] else [""]*5); ax.invert_yaxis()
            ax.set_xlim(0,max(1,np.nanmax(vals)*1.25)); ax.set_title(title,fontsize=9)
            ax.grid(axis="x",alpha=.16); ax.set_axisbelow(True)
        fig.suptitle(status+" resource comparison at 50% labels",x=.01,ha="left",weight="bold",fontsize=11)
        fig.savefig(output/"variant-costs.pdf",bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description="Plot completed four-target runs")
    parser.add_argument("summary",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--course-table", action="store_true", help="Plot the final report table with estimated GPU time")
    args=parser.parse_args()
    data=pd.read_csv(args.summary)
    if args.course_table:
        data=data.rename(columns={"estimated_gpu_hours":"gpu_hours_train_val"})
    study_figures(data,args.output,not args.course_table)
