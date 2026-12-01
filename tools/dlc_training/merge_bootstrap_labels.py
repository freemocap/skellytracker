"""Publish cumulative geometry-qualified datasets without modifying prior versions."""
import argparse
import json
from pathlib import Path
import shutil
import numpy as np
from project_store import TrainingProject, atomic_json, file_digest


def select_images(candidates, maximum):
    """Alternate groups and times before selecting additional cameras at a time."""
    groups = []
    for group in ('reliable', 'failure'):
        events = {}
        for row in candidates:
            if row['candidate_group'] == group:
                events.setdefault(row['frame_index'], []).append(row)
        for rows in events.values():
            rows.sort(key=lambda r: (-r['view_iou'], r['camera_id']))
        ordered = []
        for camera_rank in range(max((len(v) for v in events.values()), default=0)):
            ordered.extend(events[f][camera_rank] for f in sorted(events) if len(events[f]) > camera_rank)
        groups.append(ordered)
    selected = []
    for rank in range(max(map(len, groups), default=0)):
        for group in groups:
            if rank < len(group) and len(selected) < maximum:
                selected.append(group[rank])
    return selected


def apply_audit(labels, audited, rows):
    if audited.shape != labels['label_valid'].shape:
        raise ValueError('Audit shape mismatch')
    if np.any(audited & ~labels['label_valid']):
        raise ValueError('Audit cannot invent labels')
    protected = np.array([r['split'] != 'training' for r in rows])
    np.testing.assert_array_equal(audited[protected], labels['label_valid'][protected])
    updated = {k: v.copy() for k, v in labels.items()}
    updated['label_valid'] = audited.copy()
    return updated


def main(root, experiment, round_number, inputs):
    stage = experiment / f'round-{round_number:02d}'
    output = stage / 'merged-inputs'; output.mkdir(exist_ok=False)
    policy = json.loads((experiment / 'experiment-policy.json').read_text())
    manifest = json.loads((inputs / 'input-manifest.json').read_text())
    with np.load(inputs / 'input-labels.npz') as a: labels = {k:a[k] for k in a.files}
    with np.load(stage / 'geometry/existing-label-audit.npz') as a: audited = a['label_valid']
    labels = apply_audit(labels, audited, manifest['images'])
    with np.load(stage / 'geometry/proposals.npz') as a: proposals = {k:a[k] for k in a.files}
    with np.load(experiment / 'mining-pool/pool-arrays.npz') as a: pool = {k:a[k] for k in a.files}
    np.testing.assert_array_equal(labels['feature_names'], proposals['feature_names'])
    np.testing.assert_array_equal(proposals['camera_ids'], pool['camera_ids'])
    pool_rows = {r['id']:r for r in json.loads((experiment / 'mining-pool/pool-manifest.json').read_text())['images']}
    events = {r['frame_index']:r for r in json.loads((stage / 'mining/selection.json').read_text())['selected']}
    geometry = json.loads((stage / 'geometry/geometry-report.json').read_text())
    reasons = {r['frame_index']:r['reasons'] for r in geometry['events']}
    existing = {r['id'] for r in manifest['images']}; candidates=[]; decisions=[]
    for fi, frame in enumerate(proposals['frame_indices']):
        if not any(lo <= frame <= hi for lo,hi in policy['mining_intervals_inclusive']):
            raise ValueError('Candidate outside training interval')
        for ci, camera in enumerate(proposals['camera_ids']):
            image_id = f'{camera}-{frame}'
            if image_id in existing: raise ValueError('Duplicate training image')
            count = int(proposals['label_valid'][ci,fi].sum())
            row = dict(id=image_id, camera_id=str(camera), frame_index=int(frame), camera_index=ci,
                       frame_position=fi, valid_points=count, view_iou=float(proposals['view_iou'][ci,fi]),
                       candidate_group=events[int(frame)]['candidate_group'])
            reason = reasons[int(frame)][ci]
            row['reason'] = reason if reason != 'accepted' else ('qualified' if count >= policy['minimum_valid_points_per_image'] else 'insufficient_supported_points')
            decisions.append(row)
            if row['reason'] == 'qualified': candidates.append(row)
    chosen = select_images(candidates, policy['maximum_new_images']); chosen_ids = {r['id'] for r in chosen}
    for row in decisions:
        if row['reason']=='qualified': row['reason']='accepted' if row['id'] in chosen_ids else 'round_image_budget'
    if len(chosen) < policy['minimum_new_images']:
        atomic_json(stage/'dataset-report.json', {'status':'stopped','reason':'insufficient_qualified_images',
                    'qualified_images':len(chosen),'minimum':policy['minimum_new_images'],'decisions':decisions})
        return
    shutil.copytree(inputs/'images', output/'images')
    xy=[]; valid=[]; transforms=[]
    for row in chosen:
        ci,fi=row['camera_index'],row['frame_position']; frame=row['frame_index']
        pi=int(np.flatnonzero(pool['frame_indices']==frame)[0]); transform=pool['image_transforms'][ci,pi]
        scale,left,top=transform
        xy.append(proposals['keypoint_xy'][ci,fi]*scale+np.array([left,top])); valid.append(proposals['label_valid'][ci,fi]); transforms.append(transform)
        source=experiment/'mining-pool/images'/f"{row['id']}.png"
        shutil.copyfile(source,output/'images'/source.name)
        manifest['images'].append({**pool_rows[row['id']], 'split':'training','valid_points':row['valid_points']})
    for key,extra in [('keypoint_xy',xy),('label_valid',valid),('image_transforms',transforms)]:
        labels[key]=np.concatenate([labels[key],np.asarray(extra)],axis=0)
    for row,mask in zip(manifest['images'],labels['label_valid']): row['valid_points']=int(mask.sum())
    training=np.array([r['split']=='training' for r in manifest['images']])
    manifest['bootstrap_provenance']={'parent':str(inputs),'parent_labels_sha256':file_digest(inputs/'input-labels.npz'),
                                   'geometry_sha256':file_digest(stage/'geometry/proposals.npz'),'round':round_number}
    np.savez_compressed(output/'input-labels.npz',**labels); atomic_json(output/'input-manifest.json',manifest)
    atomic_json(output/'label-decisions.json',{'decisions':decisions,'existing_label_audit':geometry['existing_label_audit']})
    version=f'bootstrap-round-{round_number:02d}-inputs-v001'
    published=TrainingProject(root).publish('datasets',version,{p.relative_to(output).as_posix():p for p in output.rglob('*') if p.is_file()},manifest['bootstrap_provenance'])
    atomic_json(stage/'dataset-report.json',{'status':'completed','dataset':str(published),'added_images':len(chosen),
                'added_points':int(np.asarray(valid).sum()),'qualified_images_before_cap':len(candidates),
                'training_images':int(labels['label_valid'][training].any(-1).sum()),'training_points':int(labels['label_valid'][training].sum()),
                'old_points_quarantined':geometry['old_points_quarantined'],'decisions':decisions})


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ['project','experiment','inputs']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--round',type=int,required=True,dest='round_number');a=p.parse_args();main(a.project,a.experiment,a.round_number,a.inputs)
