"""Run an explicit saved pose checkpoint on prepared independent images."""
import argparse
from pathlib import Path
import time
import cv2
import numpy as np
import torch
from direct_pose_model import DirectPoseModel
from project_store import atomic_json,file_digest


def main(inputs,checkpoint,output):
    torch.set_num_threads(4);cv2.setNumThreads(1);output.mkdir(parents=True,exist_ok=False)
    saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
    model=DirectPoseModel(saved['object_extent_mm']).cuda().eval();model.load_state_dict(saved['state_dict'])
    with np.load(inputs/'comparison-inputs.npz') as a:names=a['image_ids'].copy();matrices=a['crop_intrinsics'].copy()
    images=np.stack([cv2.cvtColor(cv2.imread(str(inputs/'images'/f'{n}.png')),cv2.COLOR_BGR2RGB) for n in names])
    image_values=torch.tensor(images.transpose(0,3,1,2),device='cuda',dtype=torch.float32)/255
    camera_values=torch.tensor(matrices,device='cuda',dtype=torch.float32)
    with torch.inference_mode():
        for _ in range(10):model(image_values[:1],camera_values[:1])
        torch.cuda.synchronize();durations=[]
        for _ in range(50):
            started=time.perf_counter();model(image_values[:1],camera_values[:1]);torch.cuda.synchronize();durations.append(time.perf_counter()-started)
        started=time.perf_counter()
        poses=torch.cat([model(image_values[i:i+32],camera_values[i:i+32]) for i in range(0,len(names),32)])
        torch.cuda.synchronize();elapsed=time.perf_counter()-started
    np.savez_compressed(output/'predictions.npz',image_ids=names,object_to_camera_mm=poses.cpu().numpy())
    atomic_json(output/'inference-report.json',{'images':len(names),'checkpoint':str(checkpoint),'checkpoint_sha256':file_digest(checkpoint),
        'epoch':saved['epoch'],'batch32_seconds':elapsed,'batch32_ms_per_image':elapsed/len(names)*1000,
        'single_image_median_ms':float(np.median(durations)*1000),'single_image_p95_ms':float(np.percentile(durations,95)*1000),
        'timing_scope':'warm GPU inference only, synchronized; excludes localization, image decode, undistortion and transfers'})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--inputs',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();main(a.inputs,a.checkpoint,a.output)
