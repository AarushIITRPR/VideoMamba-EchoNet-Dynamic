import json
import numpy as np
from common import ROOT,canvas,save
def main():
    values=json.loads((ROOT/"results/density.json").read_text())["agreement"]
    scores=json.loads((ROOT/"results/full/result.json").read_text())
    fig,ax=canvas()
    h=np.ma.masked_equal(np.array(values["count"]).T,0)
    mesh=ax.pcolormesh(values["x"],values["y"],h,cmap="GnBu")
    fig.colorbar(mesh,label="Videos per bin")
    for k,style in [("bias","-"),("loa_lower","--"),("loa_upper","--")]:
        ax.axhline(scores[k],color="#a64d25",lw=1.2,ls=style,label=f"{k.replace('_',' ')}  {scores[k]:+.2f}")
    ax.legend(frameon=True,fontsize=8)
    ax.set(title="Agreement on the held-out split",xlabel="Mean of reference and estimated EF (%)",ylabel="Estimated minus reference EF (points)")
    save(fig,"agreement.png")
if __name__=="__main__":main()
