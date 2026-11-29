import json
import numpy as np
from common import ROOT,canvas,save
def main():
    data=json.loads((ROOT/"results/density.json").read_text())["paired"]
    fig,ax=canvas()
    mesh=ax.pcolormesh(data["x"],data["y"],np.ma.masked_equal(np.array(data["count"]).T,0),cmap="GnBu")
    fig.colorbar(mesh,label="Videos per bin")
    ax.plot([0,85],[0,85],":",color="#aa5429",label="Perfect agreement")
    ax.set(title="Reference and model ejection fractions",xlabel="Reference EF (%)",ylabel="Estimated EF (%)")
    ax.legend(frameon=False)
    save(fig,"reference-vs-estimate.png")
if __name__=="__main__":main()
