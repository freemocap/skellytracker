"""Register preserved Benchy inputs and run the public Tracker DLC detector."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import time
import tomllib

import cv2
import numpy as np

from project_store import TrainingProject, atomic_json, file_digest
from skellytracker.core.detectors.keypoint_detectors.dlc import DlcDetector, DlcDetectorConfig
from skellytracker.core.sessions.onnx_model_spec import OnnxSessionConfig
from skellytracker.core.sessions.onnx_session import OnnxSession


def register(project, recovery, recording, calibration):
    files = {'geometry/3DBenchy.stl': recovery / '3DBenchy.stl', 'calibration/cameras.toml': calibration}
    cameras = []
    for video in sorted((recording / 'synchronized_videos').glob('*.mp4')):
        camera = re.search(r'\.id-([^.]+)\.', video.name).group(1)
        cameras.append(camera)
        files[f'videos/{camera}.mp4'] = video
    if len(cameras) != len(set(cameras)) or not cameras:
        raise ValueError('Camera identities must be unique')
    stamp = next((recording / 'synchronized_videos/timestamps').glob('*_timestamps.csv'))
    files['timing/frame_timestamps.csv'] = stamp
    models = []
    for folder in sorted(recovery.iterdir()):
        if (folder / 'conversion_manifest.json').exists():
            meta = json.loads((folder / 'conversion_manifest.json').read_text())
            assert file_digest(folder / 'pose_model.onnx') == meta['onnx_sha256']
            for name in ['pose_model.onnx', 'dlc_resnet50_gn.yaml', 'conversion_manifest.json']:
                files[f'models/{folder.name}/{name}'] = folder / name
            models.append({'model_id': folder.name, 'keypoint_names': meta['keypoint_names'], 'source_checkpoint_sha256': meta['checkpoint_sha256']})
    assert len(models) == 2 and models[0]['keypoint_names'] == models[1]['keypoint_names']
    return project.publish('assets', 'recovered-inputs-v001', files, {'source_recording': str(recording), 'camera_ids': cameras, 'models': models, 'geometry_coordinates_for_old_keypoints': 'unavailable; do not infer from names', 'source_files': {k: str(v) for k, v in files.items()}})


def infer(project, assets, provider):
    metadata = project.verify('assets', 'recovered-inputs-v001')['metadata']
    cameras = metadata['camera_ids']
    calibration = tomllib.loads((assets / 'calibration/cameras.toml').read_text())
    if set(cameras) != {k for k, v in calibration.items() if isinstance(v, dict) and 'matrix' in v}:
        raise ValueError('Recording and calibration camera identities differ')
    with (assets / 'timing/frame_timestamps.csv').open(newline='') as stream:
        stamps = list(csv.DictReader(stream))
    total = len(stamps)
    training_frames = [f for f in range(20, min(total, 1280), 40) if not 540 <= f <= 900]
    evaluation_frames = [600, 660, 720, 780, 840]
    assert max(evaluation_frames) < total
    frames = sorted(training_frames + evaluation_frames)
    work = project.root / 'working' / 'registered-baseline-v001'
    work.mkdir(parents=True, exist_ok=False)
    images = []
    input_rows = []
    for camera in cameras:
        cap = cv2.VideoCapture(str(assets / f'videos/{camera}.mp4'))
        assert cap.isOpened() and int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == total
        try:
            for frame in frames:
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
                ok, image = cap.read()
                assert ok
                if list(image.shape[1::-1]) != calibration[camera]['size']:
                    raise ValueError('Calibration and decoded image dimensions differ')
                path = work / f'{camera}-{frame}.png'
                assert cv2.imwrite(str(path), image)
                assert np.array_equal(image, cv2.imread(str(path)))
                input_rows.append({'camera_id': camera, 'frame_index': frame, 'image_name': path.name, 'decoded_sha256': hashlib.sha256(image.tobytes()).hexdigest(), 'width': image.shape[1], 'height': image.shape[0], 'timestamp_seconds': float(stamps[frame]['timestamp.from_recording_start.sec']), 'split': 'evaluation' if frame in evaluation_frames else 'training'})
                images.append(path)
        finally:
            cap.release()
    values, reports = [], []
    for model in metadata['models']:
        sidecar = assets / 'models' / model['model_id'] / 'dlc_resnet50_gn.yaml'
        config = DlcDetectorConfig(model_name=str(sidecar), confidence_threshold=0.)
        session = OnnxSession.create(OnnxSessionConfig(models=[DlcDetector.model_spec(config.model_name)], batch_size=4, execution_provider=provider, fp16=False, intra_op_num_threads=2))
        outputs = []
        try:
            detector = DlcDetector.create(config, session)
            sample = cv2.imread(str(images[0]))
            first = detector.detect(sample)
            repeat = detector.detect(sample)
            np.testing.assert_allclose(first.xyz, repeat.xyz, atol=1e-5, rtol=0)
            np.testing.assert_allclose(first.visibility, repeat.visibility, atol=1e-6, rtol=0)
            started = time.perf_counter()
            for index, path in enumerate(images):
                observation = detector.detect(cv2.imread(str(path)))
                outputs.append(np.column_stack((observation.xyz[:, :2], observation.visibility)))
                if index % 24 == 0:
                    print(model['model_id'], index, '/', len(images), flush=True)
            values.append(np.asarray(outputs).reshape(len(cameras), len(frames), -1, 3))
            reports.append({'model_id': model['model_id'], 'images': len(images), 'seconds': time.perf_counter() - started, 'repeat_inference_passed': True, 'provider': session.execution_provider, 'coordinate_units': 'native source pixels'})
        finally:
            session.close()
    values = np.stack(values)
    assert np.isfinite(values).all()
    np.savez_compressed(work / 'predictions.npz', keypoint_values=values, camera_ids=cameras, frame_indices=frames, keypoint_names=metadata['models'][0]['keypoint_names'], model_ids=[m['model_id'] for m in metadata['models']], evaluation_frames=evaluation_frames)
    atomic_json(work / 'image-manifest.json', {'images': input_rows, 'heldout_exclusion': [540, 900], 'baseline': 'Recovered inference exports; historical training iteration unknown; no ground truth labels'})
    atomic_json(work / 'inference-report.json', reports)
    sources = {p.name: p for p in work.iterdir() if p.is_file()}
    result = project.publish('datasets', 'registered-baseline-v001', sources, {'input_asset_version': 'recovered-inputs-v001', 'image_count': len(images), 'training_frames': training_frames, 'evaluation_frames': evaluation_frames, 'schema': ['model', 'camera', 'frame', 'keypoint', 'x/y/confidence']})
    print(result, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--recovery', type=Path, required=True)
    parser.add_argument('--recording', type=Path, required=True)
    parser.add_argument('--calibration', type=Path, required=True)
    parser.add_argument('--provider', choices=['cpu', 'cuda'], default='cuda')
    args = parser.parse_args()
    project = TrainingProject(args.project)
    assets = project.root / 'assets/recovered-inputs-v001'
    if not assets.exists():
        assets = register(project, args.recovery, args.recording, args.calibration)
    infer(project, assets, args.provider)
