"""Matched full-image keypoint evaluation and warmed single-image API timing."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time
import cv2
import numpy as np
from evaluate_recording import error_summary, render_video
from project_store import atomic_json, file_digest


def evaluate(root, checkpoint, output, method, pose_config=None):
    os.environ.setdefault('DLClight','True')
    os.environ.setdefault('YOLO_CONFIG_DIR',str(output.parent/'ultralytics-settings'))
    import torch
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    output.mkdir(parents=True,exist_ok=False)
    inputs=root/'working/bootstrap-v001/round-03/merged-inputs'
    manifest=json.loads((inputs/'input-manifest.json').read_text())
    with np.load(inputs/'input-labels.npz') as archive:labels={k:archive[k] for k in archive.files}
    dev=[i for i,r in enumerate(manifest['images']) if r['split']=='development']
    sequence_folder=root/'working/challenge-inputs-v001'
    sequence=json.loads((sequence_folder/'sequence.json').read_text())
    paths=[inputs/'images'/(manifest['images'][i]['id']+'.png') for i in dev]
    paths += [sequence_folder/'images'/(r['id']+'.png') for r in sequence['images']]
    images=[cv2.imread(str(p)) for p in paths]
    if any(image is None for image in images):raise ValueError('Missing comparison image')
    started=time.perf_counter()
    if method=='yolo':
        from ultralytics import YOLO
        model=YOLO(str(checkpoint))
        def predict(image):
            result=model.predict(image,imgsz=640,device=0,conf=.001,max_det=1,verbose=False,save=False)[0]
            return result.keypoints.data[0].cpu().numpy() if result.keypoints is not None and len(result.keypoints) else np.full((len(labels['feature_names']),3),np.nan)
    else:
        from deeplabcut.pose_estimation_pytorch.apis.utils import get_pose_inference_runner
        model=get_pose_inference_runner(model_config=pose_config,snapshot_path=checkpoint,batch_size=1,device='cuda:0',max_individuals=1)
        def predict(image):
            result=model.inference([cv2.cvtColor(image,cv2.COLOR_BGR2RGB)])[0]
            return result['bodyparts'][0]
    load_seconds=time.perf_counter()-started
    for image in images[:5]:predict(image)
    torch.cuda.synchronize()
    timings=[]
    for index in range(36):
        torch.cuda.synchronize();started=time.perf_counter()
        predict(images[index%len(dev)])
        torch.cuda.synchronize();timings.append((time.perf_counter()-started)*1000)
    values=[]
    for index,image in enumerate(images):
        values.append(predict(image))
        if index%40==0:atomic_json(output/'progress.json',{'status':'evaluating','completed':index,'total':len(images)})
    values=np.stack(values)
    result,errors,retained=error_summary(values[:len(dev)],labels['keypoint_xy'][dev],labels['label_valid'][dev],labels['image_transforms'][dev,0])
    result.update(method=method,checkpoint=str(checkpoint),checkpoint_sha256=file_digest(checkpoint),
        load_seconds=load_seconds,inference_median_ms=float(np.median(timings)),inference_p95_ms=float(np.percentile(timings,95)),
        timing_scope='Warm single-image public prediction API on same predecoded640x480 BGR images, includes model preprocessing and postprocessing; excludes disk decode and drawing',
        timing_samples=36,development_images=len(dev),challenge_images=len(sequence['images']),
        challenge_confident_fraction=float(np.mean(values[len(dev):,:,2]>=.6)),
        reference_semantics='Same automatic geometry development references; not independent ground truth')
    np.savez_compressed(output/'predictions.npz',keypoint_values=values,feature_names=labels['feature_names'],
        image_names=np.array([p.name for p in paths]),development_errors=errors,development_retained=retained)
    atomic_json(output/'evaluation-report.json',result)
    render_video(root,sequence,values[len(dev):],output/'overlay-source.mp4',method)
    subprocess.run(['C:/ProgramData/chocolatey/bin/ffmpeg.exe','-y','-loglevel','error','-i',str(output/'overlay-source.mp4'),
        '-c:v','libx264','-crf','18','-pix_fmt','yuv420p',str(output/'overlay.mp4')],check=True)
    atomic_json(output/'progress.json',{'status':'completed','completed':len(images),'total':len(images)})
    print(json.dumps(result))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for name in ('root','checkpoint','output'):parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--method',choices=['dlc','yolo'],required=True)
    parser.add_argument('--pose-config',type=Path)
    args=parser.parse_args();evaluate(args.root,args.checkpoint,args.output,args.method,args.pose_config)
