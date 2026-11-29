from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"docs/figures"
def canvas():
    sns.set_theme(style="ticks",context="notebook",rc={"axes.spines.top":False,"axes.spines.right":False,"axes.titlelocation":"left","axes.titleweight":"bold","axes.labelcolor":"#23423f"})
    return plt.subplots(figsize=(7.4,4.2),layout="constrained")
def save(fig,name):
    OUT.mkdir(parents=True,exist_ok=True)
    fig.savefig(OUT/name,dpi=180,facecolor="white")
    plt.close(fig)
