"""Validated parameters shared by the historical data loaders and optimizer."""
import json,os
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
SPECS=ROOT/"data_specs"
config=json.loads((ROOT/"configs"/(os.environ["HUMANO_SUITE"]+".json")).read_text())
diagnostic=os.environ.get("HUMANO_DIAGNOSTIC")=="1"
RECIPE=config.get("input_recipe",dict(vision="groot",state_dropout=config["state_dropout"]))
def decay_start(cap):
    if cap!=config["max_train_steps"]:
        raise ValueError("The training budget is part of the learning rate schedule")
    return config["decay_start"] or cap

def verify_statistics(index):
    ref=json.loads((SPECS/(config["suite"]+".norm.json")).read_text())
    for name in ("qpos_mean","qpos_std","sonic_mean","sonic_std"):
        np.testing.assert_allclose(getattr(index,name),ref[name],atol=1e-7,rtol=1e-5)
