"""Prepare the fixed unseen footage with the runtime image transform."""
import argparse
from pathlib import Path
import cv2
from project_store import atomic_json
from skellytracker.core.detectors.processing.image_preprocessing import fit_preprocess


def main(project,output):
    output.mkdir(parents=True,exist_ok=False)
    images=output/'images';images.mkdir()
    rows=[]
    for video in sorted((project/'assets/recovered-inputs-v001/videos').glob('*.mp4')):
        capture=cv2.VideoCapture(str(video));fps=capture.get(cv2.CAP_PROP_FPS)
        try:
            for frame in range(600,841,2):
                capture.set(cv2.CAP_PROP_POS_FRAMES,frame);ok,raw=capture.read()
                if not ok:raise ValueError(f'Missing frame {video.name}:{frame}')
                canvas,transform=fit_preprocess(raw,(480,640))
                name=f'{video.stem}-{frame}'
                assert cv2.imwrite(str(images/f'{name}.png'),canvas)
                rows.append({'id':name,'camera_id':video.stem,'frame_index':frame,'transform':list(transform),'native_size':list(raw.shape[1::-1]),'video_fps':fps})
        finally:capture.release()
    atomic_json(output/'sequence.json',{'images':rows,'frame_step':2,'start':600,'end':840,'label_usage':'challenge only, no training labels'})
    print(f'Prepared {len(rows)} challenge images')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--project',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();main(a.project,a.output)
