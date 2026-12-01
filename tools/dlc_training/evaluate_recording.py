"""Matched native-pixel agreement and videos for the rebuilt geometry schema."""
import argparse
import csv
import json
import os
from pathlib import Path
import shutil
os.environ.setdefault('DLClight','True');os.environ.setdefault('MPLBACKEND','Agg')
import cv2
import numpy as np
from project_store import atomic_json,file_digest


def error_summary(prediction,target,valid,scale,cutoff=.6):
    finite=np.isfinite(prediction).all(-1)
    mask=valid&finite
    errors=np.linalg.norm(prediction[...,:2]-target,axis=-1)/scale[:,None]
    retained=mask&(prediction[...,2]>=cutoff)
    def stats(m):
        values=errors[m]
        return {'count':int(m.sum()),'mean_pixels':float(values.mean()) if values.size else None,
                'median_pixels':float(np.median(values)) if values.size else None,
                'rmse_pixels':float(np.sqrt(np.mean(values**2))) if values.size else None}
    return {'unfiltered':stats(mask),'confidence_filtered':stats(retained),'confidence_cutoff':cutoff,
            'valid_reference_count':int(valid.sum()),'missing_predictions':int((valid&~finite).sum())},errors,retained


def main(project,run,sequence,output):
    import torch
    from deeplabcut.pose_estimation_pytorch.apis.analyze_images import analyze_images
    from deeplabcut.pose_estimation_pytorch.apis.utils import get_model_snapshots
    from deeplabcut.pose_estimation_pytorch.task import Task
    from deeplabcut.pose_estimation_pytorch.config.pose import PoseConfig
    torch.set_num_threads(2)
    output.mkdir(parents=True,exist_ok=False)
    plan=json.loads((run/'run-plan.json').read_text());inputs=Path(plan['inputs'])
    manifest=json.loads((inputs/'input-manifest.json').read_text())
    with np.load(inputs/'input-labels.npz') as a:labels={k:a[k] for k in a.files}
    selected=[i for i,row in enumerate(manifest['images']) if row['split']=='development']
    development=[inputs/'images'/(manifest['images'][i]['id']+'.png') for i in selected]
    seq=json.loads((sequence/'sequence.json').read_text())
    footage=[sequence/'images'/(r['id']+'.png') for r in seq['images']]
    folder=Path(plan['pose_path']).parent
    config=PoseConfig.from_any(plan['pose_path'])
    snapshots=get_model_snapshots('all',folder,Task(config['method']))
    metrics={};predictions={};errors={};retained={}
    for epoch in [0,60,120]:
        candidates=[]
        for index,snapshot in enumerate(snapshots):
            checkpoint=torch.load(snapshot.path,map_location='cpu',weights_only=True)
            if checkpoint['metadata']['epoch']==epoch:candidates.append((index,snapshot.path))
            del checkpoint
        if len(candidates)>1:
            candidates=[candidate for candidate in candidates if 'best' not in candidate[1].name]
        if len(candidates)!=1:raise ValueError(f'Expected exact epoch {epoch}: {candidates}')
        index,path=candidates[0]
        images=development+(footage if epoch else [])
        values=analyze_images(run/'project/config.yaml',images=images,output_dir=output/f'epoch-{epoch}',
                             device='cuda:0',plotting=False,progress_bar=False,snapshot_index=index,pcutoff=.6)
        normalized={str(Path(k).resolve()):v for k,v in values.items()}
        array=np.stack([normalized[str(p.resolve())]['bodyparts'] for p in images])
        if array.shape[1]!=1:raise ValueError('Expected single object predictions')
        array=array[:,0]
        np.savez_compressed(output/f'predictions-{epoch}.npz',keypoint_values=array,feature_names=labels['feature_names'],image_names=np.array([p.name for p in images]))
        development_predictions=array[:len(development)]
        result,error,mask=error_summary(development_predictions,labels['keypoint_xy'][selected],labels['label_valid'][selected],labels['image_transforms'][selected,0])
        metrics[str(epoch)]={**result,'checkpoint_sha256':file_digest(path)};errors[epoch]=error;retained[epoch]=mask
        predictions[epoch]=array
        print(json.dumps({'epoch':epoch,**result}),flush=True)
    common=retained[60]&retained[120]
    common_metrics={str(e):{'count':int(common.sum()),'mean_pixels':float(errors[e][common].mean()) if common.any() else None} for e in [60,120]}
    atomic_json(output/'matched-metrics.json',{'reference_semantics':'agreement with automatic fitted geometry, NOT ground-truth accuracy',
                'split':'development selected after exploratory geometry fitting, before model training',
                'coordinate_units':'native camera pixels','by_epoch':metrics,'common_confident_points_epochs_60_120':common_metrics,
                'challenge_accuracy':'unavailable; no qualified reference labels',
                'input_manifest_sha256':file_digest(inputs/'input-manifest.json')})
    for epoch in [60,120]:
        render_video(project,seq,predictions[epoch][len(development):],output/f'challenge-epoch-{epoch}.mp4',epoch)
    curve_files=sorted(folder.glob('*learning_stats*.csv'))
    if not curve_files:curve_files=sorted(folder.glob('*.csv'))
    rows=[]
    for path in curve_files:
        with path.open() as stream:rows.extend(csv.DictReader(stream))
        shutil.copyfile(path,output/path.name)
    # The runner may replace its CSV on resume; preserve phase-one copy explicitly.
    if (run/'phase-60-learning_stats.csv').exists():
        with (run/'phase-60-learning_stats.csv').open() as stream:rows.extend(csv.DictReader(stream))
    rows={int(r['step']):r for r in rows if r.get('step','').isdigit()}
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(16,4))
    for column,label in [('losses/train.total_loss','Training'),('losses/eval.total_loss','Development')]:
        points=[(e,float(r[column])) for e,r in sorted(rows.items()) if r.get(column)]
        axes[0].plot(*zip(*points),label=label)
    axes[0].set(xlabel='Epoch',ylabel='DLC loss',title='Training and development loss');axes[0].legend()
    epochs=[0,60,120]
    for key,label in [('unfiltered','All qualified references'),('confidence_filtered','Confidence ≥ 0.6')]:
        axes[1].plot(epochs,[metrics[str(e)][key]['mean_pixels'] for e in epochs],marker='o',label=label)
    axes[1].set(xlabel='Epoch',ylabel='Mean error (native pixels)',title='Agreement with automatic geometry labels');axes[1].legend()
    axes[1].set_yscale('log')
    for key,label in [('unfiltered','All qualified references'),('confidence_filtered','Confidence ≥ 0.6')]:
        axes[2].plot([60,120],[metrics[str(e)][key]['mean_pixels'] for e in [60,120]],marker='o',label=label)
    axes[2].plot([60,120],[common_metrics[str(e)]['mean_pixels'] for e in [60,120]],marker='o',label=f'Same {int(common.sum())} confident points')
    axes[2].set(xlabel='Epoch',ylabel='Mean error (native pixels)',title='Trained checkpoint comparison');axes[2].legend()
    fig.tight_layout();fig.savefig(output/'training-curves.png',dpi=160);plt.close(fig)


def render_video(project,sequence,values,path,epoch):
    rows=sequence['images'];cameras=sorted({r['camera_id'] for r in rows})
    frames=sorted({r['frame_index'] for r in rows});lookup={(r['camera_id'],r['frame_index']):(i,r) for i,r in enumerate(rows)}
    captures={c:cv2.VideoCapture(str(project/'assets/recovered-inputs-v001/videos'/f'{c}.mp4')) for c in cameras}
    sizes={c:lookup[c,frames[0]][1]['native_size'] for c in cameras}
    portrait=[c for c in cameras if sizes[c][1]>sizes[c][0]];landscape=[c for c in cameras if c not in portrait]
    if len(portrait)!=2 or len(landscape)!=2:raise ValueError('Expected two portrait and two landscape cameras for this recording')
    fps=rows[0]['video_fps']/sequence['frame_step']
    writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),fps,(1450,720))
    if not writer.isOpened():raise RuntimeError('Cannot create comparison video')
    try:
        for frame in frames:
            canvas=np.zeros((720,1450,3),np.uint8)
            for c in cameras:
                capture=captures[c];capture.set(cv2.CAP_PROP_POS_FRAMES,frame);ok,image=capture.read()
                if not ok:raise ValueError(f'Missing source frame {c}:{frame}')
                index,row=lookup[c,frame];scale,left,top=row['transform']
                points=(values[index,:,:2]-np.array([left,top]))/scale
                visible=np.isfinite(points).all(-1)&(values[index,:,2]>=.6)
                for point in np.rint(points[visible]).astype(int):cv2.circle(image,tuple(point),3,(0,255,0),-1)
                cv2.putText(image,f'{c} | epoch {epoch} | frame {frame} | {visible.sum()} points >= 0.6',(12,30),0,.6,(255,255,255),2,cv2.LINE_AA)
                if c in portrait:
                    x=portrait.index(c)*405;canvas[:,x:x+405]=cv2.resize(image,(405,720))
                else:
                    y=landscape.index(c)*360;canvas[y:y+360,810:]=cv2.resize(image,(640,360))
            writer.write(canvas)
    finally:
        writer.release()
        for capture in captures.values():capture.release()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ['project','run','sequence','output']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();main(a.project,a.run,a.sequence,a.output)
