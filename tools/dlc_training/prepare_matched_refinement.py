"""Change only eligible training coordinates in an otherwise identical dataset."""
import argparse
import json
from pathlib import Path
import shutil
import cv2
import numpy as np
from project_store import TrainingProject,atomic_json,file_digest


def main(root,proposals,output):
    project=TrainingProject(root)
    project.verify('datasets','training-inputs-v001')
    project.verify('datasets','automatic-geometry-v001')
    baseline=root/'datasets/training-inputs-v001'
    with np.load(baseline/'input-labels.npz') as a:original={k:a[k] for k in a.files}
    with np.load(proposals/'refined-labels.npz') as a:refined={k:a[k] for k in a.files}
    with np.load(root/'datasets/automatic-geometry-v001/labels.npz') as a:shared={k:a[k] for k in a.files}
    for key in ['camera_ids','frame_indices','feature_names','feature_positions_mm','label_valid']:
        np.testing.assert_array_equal(refined[key],shared[key])
    np.testing.assert_array_equal(refined['shared_object_to_world_mm'],shared['object_to_world_mm'])
    manifest=json.loads((baseline/'input-manifest.json').read_text())
    lookup={f'{camera}-{frame}':(ci,fi) for ci,camera in enumerate(refined['camera_ids']) for fi,frame in enumerate(refined['frame_indices'])}
    arrays={k:v.copy() for k,v in original.items()};shifts=[];changed_images=0
    for index,row in enumerate(manifest['images']):
        ci,fi=lookup[row['id']]
        if row['split']!='training':
            np.testing.assert_array_equal(refined['keypoint_xy'][ci,fi],shared['keypoint_xy'][ci,fi]);continue
        valid=original['label_valid'][index]
        if not valid.any():continue
        scale,left,top=original['image_transforms'][index]
        points=refined['keypoint_xy'][ci,fi]*scale+np.array([left,top])
        delta=np.linalg.norm(points[valid]-original['keypoint_xy'][index,valid],axis=-1)/scale
        shifts.extend(delta.tolist());changed_images+=int(np.any(delta>1e-8))
        arrays['keypoint_xy'][index,valid]=points[valid]
    assert np.isfinite(arrays['keypoint_xy'][arrays['label_valid']]).all()
    for key in original:
        if key!='keypoint_xy':np.testing.assert_array_equal(arrays[key],original[key])
    nontraining=np.array([r['split']!='training' for r in manifest['images']])
    np.testing.assert_array_equal(arrays['keypoint_xy'][nontraining],original['keypoint_xy'][nontraining])
    output.mkdir(parents=True,exist_ok=False);shutil.copytree(baseline/'images',output/'images')
    image_hashes={p.name:file_digest(p) for p in (baseline/'images').iterdir()}
    assert image_hashes=={p.name:file_digest(p) for p in (output/'images').iterdir()}
    np.savez_compressed(output/'input-labels.npz',**arrays)
    manifest['label_refinement']={'proposal_sha256':file_digest(proposals/'refined-labels.npz'),
                                  'base_dataset':'training-inputs-v001','changed':'eligible training coordinates only'}
    atomic_json(output/'input-manifest.json',manifest)
    report={'status':'passed','identical_image_hashes':image_hashes,'label_mask_unchanged':True,
            'evaluation_targets_unchanged':True,'transforms_and_feature_names_unchanged':True,
            'training_point_count':len(shifts),'changed_training_images':changed_images,
            'label_shift_native_pixels':{'mean':float(np.mean(shifts)),'median':float(np.median(shifts)),'max':float(np.max(shifts))}}
    atomic_json(output/'matched-validation.json',report)
    render_evidence(root,proposals,shared,refined,output)
    project.publish('datasets','camera-refinement-v001',{p.name:p for p in proposals.iterdir() if p.is_file()},
                    {'shared_geometry':'automatic-geometry-v001','method':'shared 3D fit followed by independent camera refinement'})
    project.publish('datasets','two-stage-inputs-v001',{p.relative_to(output).as_posix():p for p in output.rglob('*') if p.is_file()},
                    {'baseline':'training-inputs-v001','controlled_difference':'training coordinates only','matched_validation':report})
    print(json.dumps({k:v for k,v in report.items() if k!='identical_image_hashes'},indent=2))


def render_evidence(root,proposals,shared,refined,output):
    reports=json.loads((proposals/'refinement-report.json').read_text())['images']
    reports=sorted(reports,key=lambda r:r['after_iou']-r['before_iou'],reverse=True)[:12]
    canvas=np.zeros((4*260,3*400,3),np.uint8)
    for tile,row in enumerate(reports):
        ci=shared['camera_ids'].tolist().index(row['camera_id']);fi=shared['frame_indices'].tolist().index(row['frame_index'])
        image=cv2.imread(str(root/'datasets/registered-baseline-v001'/f"{row['camera_id']}-{row['frame_index']}.png"))
        valid=shared['label_valid'][ci,fi];old=shared['keypoint_xy'][ci,fi][valid];new=refined['keypoint_xy'][ci,fi][valid]
        points=np.concatenate([old,new]);low=np.maximum(np.floor(points.min(0)-25),0).astype(int);high=np.minimum(np.ceil(points.max(0)+25),image.shape[1::-1]).astype(int)
        for a,b in zip(old,new):
            cv2.line(image,tuple(np.rint(a).astype(int)),tuple(np.rint(b).astype(int)),(255,255,255),1)
            cv2.circle(image,tuple(np.rint(a).astype(int)),2,(255,0,255),-1)
            cv2.circle(image,tuple(np.rint(b).astype(int)),2,(0,255,0),-1)
        image=image[low[1]:high[1],low[0]:high[0]];scale=min(400/image.shape[1],225/image.shape[0]);image=cv2.resize(image,None,fx=scale,fy=scale)
        x=(tile%3)*400;y=(tile//3)*260;canvas[y:y+image.shape[0],x:x+image.shape[1]]=image
        cv2.putText(canvas,f"{row['camera_id']}:{row['frame_index']} IoU {row['before_iou']:.3f} -> {row['after_iou']:.3f}",(x+4,y+245),0,.47,(255,255,255),1,cv2.LINE_AA)
    cv2.imwrite(str(output/'label-refinement-evidence.jpg'),canvas)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ['project','proposals','output']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();main(a.project,a.proposals,a.output)
