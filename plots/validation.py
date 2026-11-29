import pandas as pd
from common import ROOT, canvas, save
def main():
    fig,ax=canvas()
    for name,color,label in [("full","#147568","Full fine-tuning"),("lora-r4","#ca7037","LoRA r4 (17 epochs)")]:
        rows=pd.read_csv(ROOT/f"results/{name}/epochs.csv")
        ax.plot(rows.epoch,rows.val_mae,marker="o",markersize=3,color=color,label=label)
    ax.legend(frameon=False)
    ax.set(title="Validation error through training",xlabel="Completed epoch",ylabel="Validation MAE (EF points)",xticks=[1,5,10,15,20])
    save(fig,"validation.png")
if __name__=="__main__": main()
