"""Rebuild the public binned analysis from the original private run archive."""
import argparse
import json
import zipfile
import numpy as np
import pandas as pd
from common import ROOT
if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("archive")
    args=parser.parse_args()
    with zipfile.ZipFile(args.archive) as z:
        pairs=pd.read_csv(z.open("runs/full/test_predictions.csv"))
        original=json.load(z.open("runs/full/result.json"))
    y=pairs.ef.to_numpy()
    p=pairs.prediction.to_numpy()
    err=p-y
    assert len(y)==original["test_videos"]
    np.testing.assert_allclose([np.abs(err).mean(),np.sqrt((err**2).mean()),err.mean(),np.corrcoef(y,p)[0,1]],
                               [original[k] for k in ["mae","rmse","bias","pearson_r"]],rtol=1e-7)
    def bins(x,y):
        h,a,b=np.histogram2d(x,y,bins=32)
        return dict(count=h.astype(int).tolist(),x=a.tolist(),y=b.tolist())
    data={"paired":bins(y,p),"agreement":bins((y+p)/2,err)}
    (ROOT/"results/density.json").write_text(json.dumps(data,separators=(",",":")))
