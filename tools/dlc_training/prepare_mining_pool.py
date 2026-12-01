"""Extract synchronized training-only candidates using runtime preprocessing."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from project_store import TrainingProject,atomic_json
from skellytracker.core.detectors.processing.image_preprocessing import fit_preprocess


def candidate_frames(policy,existing):
    frames=sorted({f for low,high in policy['mining_intervals_inclusive'] for f in range(low,high+1,policy['candidate_stride_frames'])}-set(existing))
    if any(f<=140 or 540<=f<=900 for f in frames):raise ValueError('Evaluation leakage')
    return frames


def main(root,experiment):
    project=TrainingProject(root);project.verify('datasets','training-inputs-v001')
    policy=json.loads((experiment/'experiment-policy.json').read_text())
    source=root/'datasets/registered-baseline-v001'
    with np.load(source/'predictions.npz') as a:cameras=a['camera_ids'];existing=a['frame_indices'].tolist()
    frames=candidate_frames(policy,existing)
    output=experiment/'mining-pool';output.mkdir(exist_ok=False)
    (output/'native-images').mkdir();(output/'images').mkdir()
    transforms=np.zeros((len(cameras),len(frames),3));appearance=[];rows=[]
    for ci,camera in enumerate(cameras):
        cap=cv2.VideoCapture(str(root/'assets/recovered-inputs-v001/videos'/f'{camera}.mp4'))
        cam_appearance=[]
        try:
            for fi,frame in enumerate(frames):
                cap.set(cv2.CAP_PROP_POS_FRAMES,frame);ok,image=cap.read()
                if not ok:raise ValueError('Missing synchronized source frame')
                canvas,transform=fit_preprocess(image,(480,640));transforms[ci,fi]=transform
                name=f'{camera}-{frame}'
                if not cv2.imwrite(str(output/'native-images'/f'{name}.png'),image):raise OSError(name)
                if not cv2.imwrite(str(output/'images'/f'{name}.png'),canvas):raise OSError(name)
                cam_appearance.append(cv2.resize(canvas,(24,18)).reshape(-1))
                rows.append({'id':name,'camera_id':str(camera),'frame_index':int(frame),'native_width':image.shape[1],'native_height':image.shape[0]})
        finally:cap.release()
        appearance.append(cam_appearance)
    np.savez_compressed(output/'pool-arrays.npz',camera_ids=cameras,frame_indices=frames,image_transforms=transforms,
                        appearance=np.asarray(appearance).transpose(1,0,2).reshape(len(frames),-1))
    atomic_json(output/'pool-manifest.json',{'images':rows,'excluded_existing_frames':existing,'candidate_frames':frames,
                'policy':policy,'preprocessing':'Tracker public fit_preprocess','reserved_frames_excluded':True})
    print(json.dumps({'candidate_events':len(frames),'candidate_images':len(rows)}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--project',type=Path,required=True);p.add_argument('--experiment',type=Path,required=True);a=p.parse_args();main(a.project,a.experiment)
