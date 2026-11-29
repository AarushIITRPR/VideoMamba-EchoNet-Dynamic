from pathlib import Path
import os
EPOCHS, BATCH, WORKERS, SEED, LR = 20, 2, 2, 42, 1e-4
CHECKPOINT_BLOCKS = True
FRACTIONS, RANKS = (.01,.10,.25,.50,1.), (1,2,4,8,12)
SELECTED_FRACTION, SELECTED_RANK = .50,4
OUT=Path(os.environ.get("ECHO_RUNS","runs/restricted"))
LOCAL_WEIGHTS=os.environ.get("ECHO_PRETRAINED")
PRIOR_RUNS=os.environ.get("ECHO_PRIOR_RUNS")
