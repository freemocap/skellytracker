"""Fresh DLC training with a measured wall-clock budget and disk progress."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

from project_store import atomic_json
from train_recording import prepare


class BudgetReached(Exception):
    pass


def managed_checkpoint(folder, epoch):
    candidates = [folder/f'snapshot-{epoch:03d}.pt', folder/f'snapshot-best-{epoch:03d}.pt']
    saved = [path for path in candidates if path.is_file()]
    if len(saved) != 1:
        raise ValueError(f'Expected one managed checkpoint at epoch {epoch}: {saved}')
    return saved[0]


def main(inputs, run, maximum_seconds=1800):
    import torch
    import deeplabcut.pose_estimation_pytorch.apis.training as api
    from deeplabcut.core.config.utils import read_config_as_dict, write_config
    torch.set_num_threads(2)
    prepare(inputs, run)
    plan = json.loads((run/'run-plan.json').read_text())
    pose_path = Path(plan['pose_path'])
    pose = read_config_as_dict(pose_path)
    pose['train_settings'].update(seed=20261104, epochs=10000)
    pose['runner']['eval_interval'] = 20
    write_config(pose_path, pose)
    plan.update(total_epochs=10000, seed=20261104, maximum_seconds=maximum_seconds,
                initialization='Standard pretrained backbone; fresh keypoint head; no Benchy checkpoint')
    atomic_json(run/'run-plan.json', plan)
    history = []
    best = None
    best_epoch = 0
    started = time.monotonic()
    original = api.build_training_runner
    policy = {'maximum_epochs':10000, 'maximum_seconds':maximum_seconds,
              'model':'DLC ResNet50', 'dataset':str(inputs)}

    def publish(status, epoch, reason=None):
        atomic_json(run/'progress.json', {'status':status,'epoch':epoch,
            'updated_unix':time.time(),'elapsed_seconds':time.monotonic()-started,
            'best_epoch':best_epoch,'best_score_pixels':best,'history':history,
            'policy':policy,'gpu':{},'stop_reason':reason})

    def instrumented(**kwargs):
        runner = original(**kwargs)
        assert runner.starting_epoch == 0
        torch.save(runner.state_dict(), pose_path.parent/'snapshot-000.pt')
        update = runner.snapshot_manager.update
        epoch_step = runner._epoch
        losses = {}
        def measured_epoch(*args, **kwargs):
            value = epoch_step(*args, **kwargs)
            losses[kwargs.get('mode','train')] = float(value)
            return value
        runner._epoch = measured_epoch

        def bounded_update(epoch, state_dict, last=False):
            nonlocal best, best_epoch
            elapsed = time.monotonic()-started
            stopping = elapsed >= maximum_seconds
            update(epoch, state_dict, last=last or stopping)
            record = {'epoch':epoch,'elapsed_seconds':elapsed,'training_loss':losses.get('train')}
            if epoch % 20 == 0 and not stopping:
                checkpoint = managed_checkpoint(pose_path.parent, epoch)
                evaluation = run/'validation'/f'epoch-{epoch:04d}'
                command = [sys.executable,'-B',str(Path(__file__).with_name('evaluate_fixed_checkpoint.py')),
                    '--run',str(run),'--checkpoint',str(checkpoint),'--reference-inputs',str(inputs),
                    '--output',str(evaluation)]
                with (run/f'validation-{epoch:04d}.log').open('w') as log:
                    subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=300)
                metrics = json.loads((evaluation/'evaluation-report.json').read_text())
                record['metrics'] = metrics
                score = metrics['unfiltered']['mean_pixels']
                if best is None or score < best:
                    best, best_epoch = score, epoch
                    torch.save(state_dict, run/'best-pixel.pt')
            history.append(record)
            publish('training', epoch)
            if time.monotonic()-started >= maximum_seconds:
                torch.save(state_dict, run/'last.pt')
                raise BudgetReached()
        runner.snapshot_manager.update = bounded_update
        return runner

    api.build_training_runner = instrumented
    publish('starting', 0)
    try:
        api.train_network(run/'project/config.yaml',device='cuda:0',epochs=10000,
                          save_epochs=20,max_snapshots_to_keep=5)
    except BudgetReached:
        publish('completed',history[-1]['epoch'],'Wall-clock screening budget; convergence not established')
    except Exception:
        publish('failed',history[-1]['epoch'] if history else 0,'See training stderr')
        raise
    finally:
        api.build_training_runner = original


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--inputs',type=Path,required=True)
    parser.add_argument('--run',type=Path,required=True)
    args=parser.parse_args()
    main(args.inputs,args.run)
