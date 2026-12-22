"""Read the original HUMANO ID Parquets and video frames on demand."""
import av, json, os
from fov_rgb import full_rgb
from rgb_integrity import verify_cached_frames
from strict_view import verify_record
import numpy as np
import pyarrow.parquet as pq
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from e0core.data.pretrain_ablation import EpisodeRec

MIX=os.environ.get('HUMANO_MIX','humano_basic')
from experiment import config,diagnostic
assert MIX==config["mix"]
ROOT_DEFAULT=Path(os.environ["HUMANO_DATA"])
if config["suite"]!="joint":ROOT_DEFAULT=ROOT_DEFAULT/config["suite"]
COLS=['observation.state','observation.projected_gravity','action.motion_token','teleop.left_hand_joints','teleop.right_hand_joints']
def read_arrays(path, validate=False):
    tab=pq.ParquetFile(path).read(columns=COLS+(['task_index','frame_index','timestamp'] if validate else []),use_threads=False)
    n=len(tab)
    arrays=[tab[c].combine_chunks().values.to_numpy().reshape(n,-1).astype(np.float32) for c in COLS]
    if not validate:return arrays
    k,f,ts=[tab[c].to_numpy() for c in ['task_index','frame_index','timestamp']]
    assert n>=1 and np.array_equal(f,np.arange(n)) and np.allclose(ts,f/50,atol=1e-4) and np.all(k==k[0]),path
    return arrays,int(k[0])

def state(s,g):
    return np.concatenate([s[...,:22],s[...,29:36],s[...,22:29],s[...,36:43],g],axis=-1)

def read_frame(path,frame):
    with av.open(str(path)) as v:
        st=v.streams.video[0]
        st.thread_count=1
        start=st.start_time or 0
        tick=round(frame/(50*st.time_base))
        v.seek(start+tick,stream=st,backward=True,any_frame=False)
        for img in v.decode(video=0):
            pos=round((img.pts-start)*st.time_base*50)
            if pos<frame:continue
            if pos!=frame or (img.width,img.height)!=(640,360):raise ValueError((path,frame,pos))
            return full_rgb(img.to_ndarray(format='rgb24'))
    raise ValueError((path,frame))

def records():
    def lines(p): return [json.loads(s) for s in p.read_text().splitlines() if s]
    for info in sorted(ROOT_DEFAULT.glob('*/meta/info.json' if MIX!='humano_joint' else '*/*/meta/info.json')):
        p=info.parents[1]
        m=json.loads(info.read_text())
        assert m['fps']==50 and m['total_episodes']==50
        prompts={int(t['task_index']):t['task'] for t in lines(info.parent/'tasks.jsonl')}
        episodes = lines(info.parent/'episodes.jsonl')
        if not diagnostic and [r['episode_index'] for r in episodes] != list(range(50)):
            raise ValueError(f"Expected episodes 0 through 49 in source order: {p}")
        for ep in episodes:
            yield p,m,prompts,ep['episode_index'],ep['length']

def stats(job):
    p,m,prompts,i,n=job
    rec=EpisodeRec('/'.join(p.parts[-2:]),p,i,n,n,'','observation.images.ego_view',
                   m['data_path'],m['video_path'],m['chunks_size'],False)
    verify_record(rec, n)
    verify_cached_frames(rec.video_path(), n, config.get("input_recipe", {}).get("vision_policy_sha256"))
    (s,g,z,l,r),k=read_arrays(rec.data_path(),True)
    import dataclasses
    rec=dataclasses.replace(rec,task=prompts[k])
    x=np.hstack([state(s,g),z,l,r])
    assert x.shape==(n,124) and np.isfinite(x).all() and rec.task.strip() and rec.video_path().stat().st_size>0,rec
    return rec,x.sum(0,dtype=np.float64),np.square(x,dtype=np.float64).sum(0)

def build_index(index):
    su=np.zeros(124);ss=su.copy()
    with ThreadPoolExecutor(16) as pool:
        for rec,a,b in pool.map(stats,records()):
            index.train.append(rec)
            su+=a;ss+=b
    n=sum(r.length for r in index.train)
    assert len(index.train)>0 and (diagnostic or len(index.train)==config["episodes"])
    index.train_cum=np.cumsum([r.n_windows for r in index.train])
    assert diagnostic or index.n_train_windows==config["windows"]
    mu=su/n
    sd=np.sqrt(np.maximum(ss/n-mu**2,0)).clip(1e-3)
    index.qpos_mean,index.qpos_std=mu[:46].astype('f'),sd[:46].astype('f')
    index.sonic_mean,index.sonic_std=mu[46:].astype('f'),sd[46:].astype('f')
    from experiment import verify_statistics
    if not diagnostic:verify_statistics(index)
    return index

