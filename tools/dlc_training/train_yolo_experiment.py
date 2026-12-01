"""Official YOLO training with matched native-pixel validation [@ultralyticsPose2026]."""
import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np
from project_store import atomic_json, file_digest
from evaluate_recording import error_summary


def scalar_loss(losses):
    """Ultralytics 8.4 reports named scalar losses; retain tensor API support."""
    if isinstance(losses, dict):
        return sum(scalar_loss(value) for value in losses.values())
    return float(losses.sum().item()) if hasattr(losses, 'sum') else float(losses)


def main(dataset, output, weights):
    os.environ.setdefault('YOLO_CONFIG_DIR', str(output.parent / 'ultralytics-settings'))
    import torch
    import ultralytics
    from ultralytics import YOLO
    torch.set_num_threads(2)
    output.mkdir(parents=True, exist_ok=False)
    export = json.loads((dataset / 'export-report.json').read_text())
    inputs = Path(export['source_inputs'])
    manifest = json.loads((inputs / 'input-manifest.json').read_text())
    with np.load(inputs / 'input-labels.npz') as archive:
        labels = {key: archive[key] for key in archive.files}
    selected = [i for i, row in enumerate(manifest['images']) if row['split'] == 'development']
    images = [str(inputs / 'images' / (manifest['images'][i]['id'] + '.png')) for i in selected]
    policy = {'model': weights, 'ultralytics': ultralytics.__version__, 'maximum_epochs': 600,
              'minimum_epochs': 200, 'patience_epochs': 100, 'evaluation_interval': 10,
              'minimum_improvement_pixels': .05, 'maximum_seconds': 1800, 'batch_size': 8,
              'dataset': str(dataset), 'dataset_sha256': file_digest(dataset / 'export-report.json'),
              'selection': 'Mean native pixel error plus image-diagonal penalty for missing predictions',
              'reference_semantics': 'Same automatic DLC labels, not independently verified ground truth'}
    atomic_json(output / 'policy.json', policy)
    started = time.monotonic()
    history = []
    best = float('inf')
    best_epoch = 0
    reason = None
    model = YOLO(weights)
    evaluator = YOLO(weights)
    def publish(status, epoch, trainer=None, error=None):
        gpu = {'allocated_mb': torch.cuda.memory_allocated() / 2**20,
               'reserved_mb': torch.cuda.memory_reserved() / 2**20}
        try:
            import pynvml
            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            gpu.update(utilization_percent=pynvml.nvmlDeviceGetUtilizationRates(handle).gpu,
                       power_watts=pynvml.nvmlDeviceGetPowerUsage(handle) / 1000)
        except Exception:
            pass
        atomic_json(output / 'progress.json', {'status': status, 'epoch': epoch,
            'updated_unix': time.time(), 'elapsed_seconds': time.monotonic() - started,
            'best_epoch': best_epoch, 'best_score_pixels': best if np.isfinite(best) else None,
            'history': history, 'gpu': gpu, 'policy': policy, 'stop_reason': reason, 'error': error})
    def completed_epoch(trainer):
        nonlocal best, best_epoch, reason
        epoch = trainer.epoch + 1
        # Ultralytics invokes this callback again in final evaluation; don't duplicate it.
        if history and history[-1]['epoch'] >= epoch:
            return
        entry = {'epoch': epoch, 'training_loss': scalar_loss(trainer.tloss),
                 'elapsed_seconds': time.monotonic() - started,
                 'validation_metrics': {k: float(v) for k, v in trainer.metrics.items()}}
        if epoch == 1 or epoch % policy['evaluation_interval'] == 0:
            evaluator.model = deepcopy(trainer.ema.ema).float()
            evaluator.predictor = None
            predictions = evaluator.predict(images, imgsz=640, device=0, conf=.001,
                                             max_det=1, batch=12, verbose=False, save=False)
            values = np.full((len(selected), len(labels['feature_names']), 3), np.nan)
            for index, result in enumerate(predictions):
                if result.keypoints is not None and len(result.keypoints):
                    values[index] = result.keypoints.data[0].cpu().numpy()
            metrics, errors, retained = error_summary(values, labels['keypoint_xy'][selected],
                labels['label_valid'][selected], labels['image_transforms'][selected, 0])
            valid = labels['label_valid'][selected]
            diagonal = np.array([np.hypot(manifest['images'][i]['native_width'],
                                         manifest['images'][i]['native_height']) for i in selected])
            penalized = np.where(np.isfinite(errors), errors, diagonal[:, None])
            score = float(penalized[valid].mean())
            entry.update(metrics=metrics, score_pixels=score)
            if score < best - policy['minimum_improvement_pixels']:
                best, best_epoch = score, epoch
                shutil.copyfile(trainer.last, output / 'best-pixel.pt')
                np.savez_compressed(output / 'best-development.npz', keypoint_values=values,
                    feature_names=labels['feature_names'], image_names=np.array([Path(p).name for p in images]))
            if epoch >= policy['minimum_epochs'] and epoch - best_epoch >= policy['patience_epochs']:
                reason = 'Native-pixel validation plateau after minimum training budget'
                trainer.stop = True
        if time.monotonic() - started >= policy['maximum_seconds']:
            reason = 'Wall-clock safety limit; convergence not established'
            trainer.stop = True
        history.append(entry)
        publish('training', epoch, trainer)
    model.add_callback('on_fit_epoch_end', completed_epoch)
    publish('starting', 0)
    try:
        model.train(data=str(dataset / 'dataset.yaml'), project=str(output), name='official',
                    epochs=policy['maximum_epochs'], patience=0, imgsz=640, batch=8, device=0,
                    workers=0, seed=20261104, deterministic=True, cache=False, plots=True,
                    fliplr=0, flipud=0, mosaic=0, mixup=0, degrees=0, perspective=0,
                    save=True, val=True, verbose=False, amp=True)
        reason = reason or 'Maximum epoch budget reached'
        publish('completed', history[-1]['epoch'])
    except Exception as error:
        publish('failed', history[-1]['epoch'] if history else 0, error=str(error))
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--weights', default='yolo26n-pose.pt')
    args = parser.parse_args()
    main(args.dataset, args.output, args.weights)
