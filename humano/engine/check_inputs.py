"""Exercise the complete experiment index and independent source-frame comparisons."""
import json,os,hashlib
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import torch
from experiment import config
from tr_vla_data import load_index,ROOT_DEFAULT,MIX,TrVlaWindows,collate_ablation,state
from raw_humano import read_frame
import vision

def main():
    torch.manual_seed(42)
    index=load_index(ROOT_DEFAULT,MIX)
    ds=TrVlaWindows(index,epoch_size=config['max_train_steps']*512,seed=42)
    samples=[]
    for i in range(8):
        rec,start=ds._sample_train(i)
        path=rec.data_path()
        if config['masked']:
            from strict_view import coordinates
            _,start=coordinates(path,start)
        cols=['observation.state','observation.projected_gravity','action.motion_token','teleop.left_hand_joints','teleop.right_hand_joints']
        tab=pq.ParquetFile(path).read(columns=cols)
        a=[tab[c].combine_chunks().values.to_numpy().reshape(len(tab),-1).astype('f') for c in cols]
        x=ds[i]
        np.testing.assert_array_equal(x['qpos'],state(a[0][start],a[1][start]))
        np.testing.assert_array_equal(x['sonic'],np.hstack(a[2:])[np.minimum(start+np.arange(40),len(tab)-1)])
        if config['masked']:
            np.testing.assert_array_equal(vision.original(rec.video_path(),start),read_frame(rec.video_path(),start))
        samples.append(x)
    batch=collate_ablation(samples)
    assert batch['vlm_inputs']['image_grid_thw'].tolist()==[[1,12,20]]*8
    assert batch['sonic'].shape==(8,40,78) and batch['qpos'].shape==(8,1,46)
    fingerprint=hashlib.sha256()
    for x in (batch['qpos'],batch['sonic'],batch['vlm_inputs']['pixel_values']):
        assert torch.isfinite(x).all()
        fingerprint.update(x.contiguous().view(torch.uint8).numpy().tobytes())
    fingerprint.update(str(batch['prompts']).encode())
    print(MIX,len(index.train),index.n_train_windows,fingerprint.hexdigest(),flush=True)

if __name__=='__main__':
    main()
