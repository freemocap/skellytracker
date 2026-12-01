"""Validate an external geometry proposal's tensor/file contract before publication."""
import argparse
import json
from pathlib import Path
import numpy as np
from project_store import TrainingProject, atomic_json, file_digest


def publish(project_root, proposals, version):
    project=TrainingProject(project_root)
    project.verify('assets','recovered-inputs-v001')
    project.verify('datasets','registered-baseline-v001')
    baseline=project.root/'datasets/registered-baseline-v001'
    original=np.load(baseline/'predictions.npz',allow_pickle=False)
    labels=np.load(proposals/'labels.npz',allow_pickle=False)
    geometry=np.load(proposals/'geometry.npz',allow_pickle=False)
    for key in ['camera_ids','frame_indices','evaluation_frames']:
        np.testing.assert_array_equal(labels[key],original[key])
    names=labels['feature_names'].tolist()
    assert len(set(names))==len(names)
    expected=(len(labels['camera_ids']),len(labels['frame_indices']),len(names))
    assert labels['keypoint_xy'].shape==(*expected,2)
    for key in ['label_valid','model_visible']:
        assert labels[key].shape==expected and labels[key].dtype==np.bool_
    assert np.all(~labels['label_valid']|labels['model_visible'])
    assert np.all(np.isfinite(labels['keypoint_xy'][labels['label_valid']]))
    np.testing.assert_array_equal(labels['feature_positions_mm'],geometry['feature_positions_mm'])
    np.testing.assert_array_equal(labels['feature_names'],geometry['feature_names'])
    source=json.loads((baseline/'image-manifest.json').read_text())
    lookup={(r['camera_id'],r['frame_index']):r for r in source['images']}
    split=json.loads((proposals/'split-policy.json').read_text())
    counts={'training':0,'development':0,'challenge':0,'excluded_guard':0}
    for ci,camera in enumerate(labels['camera_ids']):
        for fi,frame in enumerate(labels['frame_indices']):
            row=lookup[camera,int(frame)];points=labels['keypoint_xy'][ci,fi][labels['label_valid'][ci,fi]]
            assert np.all((points>=0)&(points<np.array([row['width'],row['height']])))
            group=next(name for name in counts if int(frame) in split[name+'_frames'])
            counts[group]+=len(points)
            if group=='training':
                assert not 540<=frame<=900
                assert frame>140
    if min(counts['training'],counts['development'])==0:
        raise ValueError('No supported labels in a required split; do not train')
    atomic_json(proposals/'contract-validation.json',{'status':'passed','shape':list(expected),'valid_points_by_split':counts,'source_manifest_sha256':file_digest(baseline/'manifest.json'),'asset_manifest_sha256':file_digest(project.root/'assets/recovered-inputs-v001/manifest.json'),'references':'automatically fitted STL projections; not empirical ground truth','manual_keypoint_labels':False})
    files={p.name:p for p in proposals.iterdir() if p.is_file()}
    path=project.publish('datasets',version,files,{'base_images':'registered-baseline-v001','label_schema':'geometry.npz explicitly defines feature identities and millimetre positions','valid_points_by_split':counts,'provenance':'automatic calibrated silhouette fitting','manual_labels':False})
    print(json.dumps({'dataset':str(path),'valid_points_by_split':counts},indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--project',type=Path,required=True);parser.add_argument('--proposals',type=Path,required=True);parser.add_argument('--version',required=True);args=parser.parse_args();publish(args.project,args.proposals,args.version)
