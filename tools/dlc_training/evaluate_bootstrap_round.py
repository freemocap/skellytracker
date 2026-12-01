"""Evaluate the terminal checkpoint on fixed references and select without AI."""
import argparse
import json
import os
from pathlib import Path
os.environ.setdefault('DLClight','True');os.environ.setdefault('MPLBACKEND','Agg')
import numpy as np
from project_store import atomic_json,file_digest
from evaluate_recording import error_summary


def promote_model(result, previous_error, margin):
    if result['missing_predictions'] or result['unfiltered']['count']!=result['valid_reference_count']:
        raise ValueError('Incomplete evaluation predictions')
    error=result['unfiltered']['mean_pixels']
    if error is None or not np.isfinite(error):raise ValueError('Nonfinite evaluation')
    return previous_error-error>=margin


def main(root,experiment,round_number,previous_error):
    import torch
    from deeplabcut.pose_estimation_pytorch.apis.analyze_images import analyze_images
    from deeplabcut.pose_estimation_pytorch.apis.utils import get_model_snapshots
    from deeplabcut.pose_estimation_pytorch.config.pose import PoseConfig
    from deeplabcut.pose_estimation_pytorch.task import Task
    torch.set_num_threads(2)
    stage=experiment/f'round-{round_number:02d}';run=stage/'training';output=stage/'evaluation';output.mkdir(exist_ok=False)
    policy=json.loads((experiment/'experiment-policy.json').read_text());report=json.loads((run/'training-report.json').read_text())
    checkpoint=Path(report['checkpoint']);posepath=next(run.glob('project/dlc-models-pytorch/**/train/pytorch_config.yaml'))
    snapshots=get_model_snapshots('all',posepath.parent,Task(PoseConfig.from_any(posepath)['method']))
    matches=[i for i,s in enumerate(snapshots) if file_digest(s.path)==report['checkpoint_sha256']]
    if len(matches)!=1:raise ValueError('Terminal checkpoint must be explicit')
    inputs=root/'datasets'/policy['fixed_development_dataset']
    manifest=json.loads((inputs/'input-manifest.json').read_text())
    with np.load(inputs/'input-labels.npz') as a:labels={k:a[k] for k in a.files}
    selected=[i for i,r in enumerate(manifest['images']) if r['split']=='development']
    development=[inputs/'images'/f"{manifest['images'][i]['id']}.png" for i in selected]
    sequence=root/'working/challenge-inputs-v001';seq=json.loads((sequence/'sequence.json').read_text())
    footage=[sequence/'images'/f"{r['id']}.png" for r in seq['images']];images=development+footage
    values=analyze_images(run/'project/config.yaml',images=images,output_dir=output/'predictions',device='cuda:0',
                          plotting=False,progress_bar=False,snapshot_index=matches[0])
    lookup={str(Path(k).resolve()):v for k,v in values.items()}
    array=np.stack([lookup[str(p.resolve())]['bodyparts'][0] for p in images])
    if not np.isfinite(array).all():raise ValueError('Nonfinite predictions')
    result,error,retained=error_summary(array[:len(development)],labels['keypoint_xy'][selected],labels['label_valid'][selected],labels['image_transforms'][selected,0],policy['confidence_threshold'])
    promote=promote_model(result,previous_error,policy['minimum_model_improvement_pixels'])
    np.savez_compressed(output/'predictions.npz',keypoint_values=array,feature_names=labels['feature_names'],
                        image_names=np.array([p.name for p in images]),development_errors=error,development_retained=retained)
    atomic_json(output/'evaluation-report.json',{'status':'completed','round':round_number,'epoch':report['terminal_epoch'],
                **result,'checkpoint':str(checkpoint),'checkpoint_sha256':file_digest(checkpoint),
                'reference_labels_sha256':file_digest(inputs/'input-labels.npz'),'development_images':len(development),
                'challenge_images':len(footage),'challenge_confident_fraction':float((array[len(development):,:,2]>=.6).mean()),
                'promote':bool(promote),'previous_mean_pixels':previous_error,'selection_margin_pixels':policy['minimum_model_improvement_pixels'],
                'selection_reason':'improved_fixed_development_error' if promote else 'retain_previous_model',
                'reference_semantics':'agreement with automatic geometry; not ground truth; repeated selection uses development data'})


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ['project','experiment']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--round',type=int,required=True,dest='round_number');p.add_argument('--previous-error',type=float,required=True)
    a=p.parse_args();main(a.project,a.experiment,a.round_number,a.previous_error)
