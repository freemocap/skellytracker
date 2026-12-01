"""Deterministic confidence/jump mining plus appearance diversity; no label acceptance."""
import argparse
import json
import os
from pathlib import Path
os.environ.setdefault('DLClight','True');os.environ.setdefault('MPLBACKEND','Agg')
import numpy as np
from sklearn.cluster import KMeans
from project_store import atomic_json,file_digest


def diverse_selection(scores,appearance,frames,available,count,seed):
    available=np.asarray(available,int)
    ordered=available[np.argsort(scores[available],kind='stable')]
    halves=np.array_split(ordered,2);selected=[]
    for group,pool in zip(['reliable','failure'],halves):
        amount=min(count//2,len(pool))
        if not amount:continue
        values=appearance[pool].astype(np.float32)/255.
        clustering=KMeans(n_clusters=amount,random_state=seed,n_init=10).fit(values)
        for cluster in range(amount):
            members=np.flatnonzero(clustering.labels_==cluster)
            distances=np.sum((values[members]-clustering.cluster_centers_[cluster])**2,axis=1)
            index=int(pool[members[np.argmin(distances)]])
            selected.append({'frame_index':int(frames[index]),'pool_index':index,'candidate_group':group,'failure_score':float(scores[index])})
    return sorted(selected,key=lambda r:r['frame_index'])


def main(root,experiment,round_number,run,checkpoint):
    import torch
    from deeplabcut.pose_estimation_pytorch.apis.analyze_images import analyze_images
    from deeplabcut.pose_estimation_pytorch.apis.utils import get_model_snapshots
    from deeplabcut.pose_estimation_pytorch.config.pose import PoseConfig
    from deeplabcut.pose_estimation_pytorch.task import Task
    torch.set_num_threads(2)
    policy=json.loads((experiment/'experiment-policy.json').read_text());pool=experiment/'mining-pool'
    with np.load(pool/'pool-arrays.npz') as a:arrays={k:a[k] for k in a.files}
    output=experiment/f'round-{round_number:02d}'/'mining';output.mkdir(parents=True,exist_ok=False)
    plan=json.loads((run/'run-plan.json').read_text());posepath=next(run.glob('project/dlc-models-pytorch/**/train/pytorch_config.yaml'))
    config=PoseConfig.from_any(posepath);snapshots=get_model_snapshots('all',posepath.parent,Task(config['method']))
    wanted=file_digest(checkpoint);matches=[i for i,s in enumerate(snapshots) if file_digest(s.path)==wanted]
    if len(matches)!=1:raise ValueError('Explicit mining checkpoint not in run')
    frames=arrays['frame_indices'];cameras=arrays['camera_ids'];images=[pool/'images'/f'{c}-{f}.png' for c in cameras for f in frames]
    result=analyze_images(run/'project/config.yaml',images=images,output_dir=output/'predictions',device='cuda:0',
                          snapshot_index=matches[0],plotting=False,progress_bar=False)
    lookup={str(Path(k).resolve()):v for k,v in result.items()}
    values=np.stack([lookup[str(p.resolve())]['bodyparts'][0] for p in images]).reshape(len(cameras),len(frames),-1,3)
    initial_manifest=json.loads((root/'datasets/two-stage-inputs-v001/input-manifest.json').read_text())
    training_rows=[i for i,row in enumerate(initial_manifest['images']) if row['split']=='training']
    with np.load(root/'datasets/two-stage-inputs-v001/input-labels.npz') as a:
        trained=a['label_valid'][training_rows].any(0)
    confidence=(values[:,:,trained,2]>=policy['confidence_threshold']).mean((0,2))
    delta=np.linalg.norm(np.diff(values[:,:,trained,:2],axis=1),axis=-1)
    reliable=(values[:,1:,trained,2]>=.6)&(values[:,:-1,trained,2]>=.6)
    # Compare only nearby candidate times, never jump across the excluded interval.
    reliable&=(np.diff(frames)<=16)[None,:,None]
    jumps=np.zeros(len(frames));counts=reliable.sum((0,2))
    jumps[1:]=np.divide(((delta>20)&reliable).sum((0,2)),counts,out=np.zeros(len(frames)-1),where=counts>0)
    scores=1-confidence+.25*jumps
    attempted=set()
    for previous in experiment.glob('round-*/mining/selection.json'):
        attempted.update(r['frame_index'] for r in json.loads(previous.read_text())['selected'])
    available=[i for i,f in enumerate(frames) if int(f) not in attempted]
    chosen=diverse_selection(scores,arrays['appearance'],frames,available,policy['candidate_events_per_round'],policy['seed'])
    np.savez_compressed(output/'pool-predictions.npz',keypoint_values=values,camera_ids=cameras,frame_indices=frames,
                        image_transforms=arrays['image_transforms'],failure_scores=scores,confident_fraction=confidence,jump_fraction=jumps)
    atomic_json(output/'selection.json',{'round':round_number,'checkpoint':str(checkpoint),'checkpoint_sha256':wanted,'selected':chosen,
                'remaining_candidate_events':len(available),'criterion':'low/high confidence-jump score halves; seeded appearance kmeans representatives',
                'acceptance':'candidate selection only; geometry must independently qualify labels','reserved_frames_excluded':True})
    print(json.dumps({'selected_events':len(chosen),'reliable_events':sum(r['candidate_group']=='reliable' for r in chosen)}))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ['project','experiment','run','checkpoint']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--round',type=int,required=True,dest='round_number');a=p.parse_args();main(a.project,a.experiment,a.round_number,a.run,a.checkpoint)
