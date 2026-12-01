"""Use Tracker's runtime image transform for offline labeled recording images."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from project_store import TrainingProject, atomic_json, file_digest
from skellytracker.core.detectors.processing.image_preprocessing import fit_preprocess


def main(project_root, output):
    project = TrainingProject(project_root)
    project.verify('datasets', 'automatic-geometry-v001')
    project.verify('datasets', 'registered-baseline-v001')
    folder = project.root/'datasets/automatic-geometry-v001'
    with np.load(folder/'labels.npz', allow_pickle=False) as archive:
        labels={k:archive[k] for k in archive.files}
    split=json.loads((folder/'split-policy.json').read_text())
    review=project.root/'reviews/automatic-geometry-v001/decisions.json'
    decisions=json.loads(review.read_text()) if review.exists() else {'revision':0,'decisions':{}}
    output.mkdir(parents=True,exist_ok=False)
    images=output/'images';images.mkdir()
    rows=[];coordinates=[];validity=[];transforms=[]
    for ci,camera in enumerate(labels['camera_ids']):
        for fi,frame in enumerate(labels['frame_indices']):
            item=f'{camera}-{frame}'
            group=next(k.removesuffix('_frames') for k,v in split.items() if k.endswith('_frames') and int(frame) in v)
            raw=cv2.imread(str(project.root/'datasets/registered-baseline-v001'/f'{item}.png'))
            canvas,transform=fit_preprocess(raw,(480,640))
            scale,left,top=transform
            points=labels['keypoint_xy'][ci,fi]*scale+np.array([left,top])
            valid=labels['label_valid'][ci,fi].copy()
            if decisions['decisions'].get(item)=='reject':valid[:]=False
            assert cv2.imwrite(str(images/f'{item}.png'),canvas)
            rows.append({'id':item,'split':group,'native_width':raw.shape[1],'native_height':raw.shape[0],'valid_points':int(valid.sum())})
            coordinates.append(points);validity.append(valid);transforms.append(transform)
    np.savez_compressed(output/'input-labels.npz',keypoint_xy=np.stack(coordinates),label_valid=np.stack(validity),image_transforms=np.array(transforms),feature_names=labels['feature_names'])
    atomic_json(output/'input-manifest.json',{'images':rows,'image_size':[640,480],
                'geometry_manifest_sha256':file_digest(folder/'manifest.json'),'review':decisions,
                'coordinate_convention':'integer pixel centres; xy_model=xy_native*scale+[left,top]',
                'preprocessing':'skellytracker.core.detectors.processing.image_preprocessing.fit_preprocess'})
    print(json.dumps({g:sum(r['split']==g and r['valid_points']>0 for r in rows) for g in ['training','development','challenge']}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--project',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();main(a.project,a.output)
