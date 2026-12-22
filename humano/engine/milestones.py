from pathlib import Path
from training_recipe import expected_lr
import json,math,statistics
def mark(out,step,cap):
    out=Path(out)
    from experiment import config as cfg
    rows=[json.loads(l)for l in (out/'train_metrics.jsonl').read_text().splitlines()if l.strip()]
    assert rows[-1]['step']==step
    v=[float(r['action_dit_loss'])for r in rows if step-2000<r['step']<=step]
    assert len(v)>=190 and all(math.isfinite(x)for x in v)
    for r in rows[-200:]:
        assert math.isclose(r['learning_rate/action_model'],expected_lr(r['step'],cap),rel_tol=1e-5)
    d=out/'convergence';d.mkdir(exist_ok=True)
    assert step<=cap==cfg['max_train_steps'] and step%2500==0
    tmp=d/f'{step}.tmp'
    tmp.write_text(json.dumps(dict(step=step,loss=statistics.mean(v),cap=cap,finished=step==cap)))
    tmp.replace(d/f'{step}.json')
