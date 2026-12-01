"""Validate and publish independently generated per-image pose supervision."""
import argparse
import json
from pathlib import Path
import numpy as np
from project_store import TrainingProject


def validate(source):
    report=json.loads((source/'dataset-report.json').read_text())
    rows=[r for r in report['images'] if r['accepted']]
    with np.load(source/'pose-labels.npz',allow_pickle=False) as values:
        arrays={k:values[k] for k in values.files}
    if arrays['image_ids'].tolist()!=[r['id'] for r in rows]:
        raise ValueError('Image identities do not match tensor order')
    if len(set(arrays['image_ids']))!=len(rows):
        raise ValueError('Repeated image identity')
    poses=arrays['object_to_camera_mm']
    if poses.shape!=(len(rows),4,4) or not np.isfinite(poses).all():
        raise ValueError('Invalid pose tensor')
    np.testing.assert_allclose(poses[:,3],np.broadcast_to([0,0,0,1],(len(rows),4)),atol=1e-8)
    rotations=poses[:,:3,:3]
    np.testing.assert_allclose(rotations@rotations.transpose(0,2,1),np.broadcast_to(np.eye(3),rotations.shape),atol=1e-6)
    np.testing.assert_allclose(np.linalg.det(rotations),1,atol=1e-6)
    np.testing.assert_allclose(arrays['crop_intrinsics'],arrays['crop_transforms']@arrays['native_intrinsics'],atol=1e-8)
    for row in rows:
        frame=row['frame_index']
        if row['split']=='training' and (frame<=140 or 540<=frame<=900):
            raise ValueError('Reserved evaluation frame in training')
        if row['refined_iou']+1e-8<row['initial_iou']:
            raise ValueError('Refinement worsened image agreement')
        if not (source/row['image']).is_file():
            raise ValueError('Missing training image')
    return report


def main(root,source,version):
    report=validate(source)
    target=TrainingProject(root).publish('datasets',version,
        {p.relative_to(source).as_posix():p for p in source.rglob('*') if p.is_file() and p.name!='progress.json'},
        {'kind':'per-image-rigid-pose','training_images':report['training_images'],
         'development_images':report['development_images'],'automatic_estimates_not_ground_truth':True})
    print(target)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--project',type=Path,required=True)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--version',required=True)
    args=parser.parse_args()
    main(args.project,args.source,args.version)
