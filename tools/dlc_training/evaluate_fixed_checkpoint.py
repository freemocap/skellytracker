"""Reusable fixed-reference evaluation for computational checkpoint selection."""
import argparse
import json
import os
from pathlib import Path
os.environ.setdefault('DLClight','True');os.environ.setdefault('MPLBACKEND','Agg')
import numpy as np
from evaluate_recording import error_summary
from project_store import atomic_json,file_digest


def evaluate(run,checkpoint,reference_inputs,output,sequence=None):
    import torch
    from deeplabcut.pose_estimation_pytorch.apis.analyze_images import analyze_images
    from deeplabcut.pose_estimation_pytorch.apis.utils import get_model_snapshots
    from deeplabcut.pose_estimation_pytorch.config.pose import PoseConfig
    from deeplabcut.pose_estimation_pytorch.task import Task
    torch.set_num_threads(2);output.mkdir(parents=True,exist_ok=False)
    posepath=next(run.glob('project/dlc-models-pytorch/**/train/pytorch_config.yaml'))
    snapshots=get_model_snapshots('all',posepath.parent,Task(PoseConfig.from_any(posepath)['method']))
    matches=[i for i,s in enumerate(snapshots) if s.path.resolve()==checkpoint.resolve()]
    if len(matches)!=1:raise ValueError('Checkpoint is not uniquely addressable in this run')
    manifest=json.loads((reference_inputs/'input-manifest.json').read_text())
    with np.load(reference_inputs/'input-labels.npz') as a:labels={k:a[k] for k in a.files}
    ids=[i for i,r in enumerate(manifest['images']) if r['split']=='development']
    images=[reference_inputs/'images'/f"{manifest['images'][i]['id']}.png" for i in ids]
    if sequence:
        seq=json.loads((sequence/'sequence.json').read_text())
        images.extend(sequence/'images'/f"{r['id']}.png" for r in seq['images'])
    results=analyze_images(run/'project/config.yaml',images=images,output_dir=output/'predictions',
                           device='cuda:0',snapshot_index=matches[0],plotting=False,progress_bar=False)
    lookup={str(Path(k).resolve()):v for k,v in results.items()}
    values=np.stack([lookup[str(p.resolve())]['bodyparts'][0] for p in images])
    if not np.isfinite(values).all():raise ValueError('Nonfinite evaluation predictions')
    result,errors,retained=error_summary(values[:len(ids)],labels['keypoint_xy'][ids],labels['label_valid'][ids],labels['image_transforms'][ids,0])
    if result['missing_predictions'] or result['unfiltered']['count']!=result['valid_reference_count']:raise ValueError('Incomplete reference evaluation')
    np.savez_compressed(output/'predictions.npz',keypoint_values=values,feature_names=labels['feature_names'],
                        image_names=np.array([p.name for p in images]),development_errors=errors,development_retained=retained)
    result.update(checkpoint_sha256=file_digest(checkpoint),reference_labels_sha256=file_digest(reference_inputs/'input-labels.npz'),
                  development_images=len(ids),challenge_images=len(images)-len(ids),
                  challenge_confident_fraction=float((values[len(ids):,:,2]>=.6).mean()) if sequence else None)
    atomic_json(output/'evaluation-report.json',result)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ['run','checkpoint','reference-inputs','output']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--sequence',type=Path);a=p.parse_args();evaluate(a.run,a.checkpoint,a.reference_inputs,a.output,a.sequence)
