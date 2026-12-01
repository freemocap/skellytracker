"""Continuous DLC training with native-pixel validation and explicit plateau rules."""
import argparse
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
os.environ.setdefault('DLClight','True');os.environ.setdefault('MPLBACKEND','Agg')
from project_store import atomic_json,file_digest
from train_recording import prepare


class PlateauMonitor:
    def __init__(self,epoch,error,margin=.05,patience=60,establish_training_anchor=False):
        self.anchor_epoch=epoch;self.anchor_error=error;self.best_epoch=epoch;self.best_error=error
        self.margin=margin;self.patience=patience
        self.establish_training_anchor=establish_training_anchor
    def update(self,epoch,error):
        if not math.isfinite(error):raise ValueError('Nonfinite validation error')
        if error<self.best_error:self.best_epoch=epoch;self.best_error=error
        if self.establish_training_anchor:
            # A new dataset can initially worsen validation. Measure subsequent
            # learning against its own first check, separately from parent promotion.
            self.anchor_epoch=epoch;self.anchor_error=error;self.establish_training_anchor=False
            return {'meaningful_improvement':False,'training_anchor_established':True,
                    'best_epoch':self.best_epoch,'best_mean_pixels':self.best_error,
                    'patience_anchor_epoch':epoch,'patience_anchor_error':error,
                    'epochs_without_meaningful_improvement':0,'stop':False}
        improved=self.anchor_error-error>=self.margin
        if improved:self.anchor_epoch=epoch;self.anchor_error=error
        return {'meaningful_improvement':improved,'best_epoch':self.best_epoch,'best_mean_pixels':self.best_error,
                'patience_anchor_epoch':self.anchor_epoch,'patience_anchor_error':self.anchor_error,
                'epochs_without_meaningful_improvement':epoch-self.anchor_epoch,'stop':epoch-self.anchor_epoch>=self.patience}


class PlateauReached(Exception):pass


def main(inputs,run,checkpoint,reference_inputs,previous_error,policy_path):
    import torch
    import deeplabcut.pose_estimation_pytorch.apis.training as api
    torch.set_num_threads(2);policy=json.loads(policy_path.read_text())
    saved=torch.load(checkpoint,map_location='cpu',weights_only=True);start=saved['metadata']['epoch']
    maximum=policy['maximum_additional_epochs'];interval=policy['evaluation_interval_epochs']
    if maximum>300 or interval!=20:raise ValueError('Outside approved adaptive policy')
    parent_plan=next((p/'run-plan.json' for p in checkpoint.parents if (p/'run-plan.json').is_file()),None)
    if parent_plan is None:raise ValueError('Parent dataset provenance is required to distinguish a new dataset from continuation')
    changed=json.loads(parent_plan.read_text())['input_labels_sha256']!=file_digest(inputs/'input-labels.npz')
    policy={**policy,'dataset_labels_changed':changed,
            'establish_training_anchor_at_first_validation':policy.get('establish_training_anchor_at_first_validation',changed)}
    monitor=PlateauMonitor(start,previous_error,policy['minimum_improvement_pixels'],policy['patience_epochs'],
                           establish_training_anchor=policy.get('establish_training_anchor_at_first_validation',False))
    prepare(inputs,run);plan=json.loads((run/'run-plan.json').read_text());folder=Path(plan['pose_path']).parent
    # Preserve the initial candidate inside this run, even if no new checkpoint improves it.
    shutil.copyfile(checkpoint,folder/f'snapshot-{start:03d}.pt')
    plan.update(starting_epoch=start,terminal_epoch=start+maximum,total_epochs=maximum,
                parent_checkpoint=str(checkpoint),parent_checkpoint_sha256=file_digest(checkpoint),adaptive_policy=policy)
    atomic_json(run/'run-plan.json',plan)
    evidence={};history=[];last_epoch=start;original=api.build_training_runner
    def assert_equal(left,right):
        if isinstance(left,torch.Tensor):torch.testing.assert_close(left.cpu(),right.cpu(),rtol=0,atol=0)
        elif isinstance(left,dict):
            assert left.keys()==right.keys()
            for key in left:assert_equal(left[key],right[key])
        elif isinstance(left,(tuple,list)):
            assert len(left)==len(right)
            for a,b in zip(left,right):assert_equal(a,b)
        else:assert left==right
    def snapshot_path(epoch):
        choices=[folder/f'snapshot-{epoch:03d}.pt',folder/f'snapshot-best-{epoch:03d}.pt']
        found=[p for p in choices if p.exists()]
        if len(found)!=1:raise ValueError(f'Expected one epoch-{epoch} checkpoint: {found}')
        return found[0]
    def instrumented(**kwargs):
        runner=original(**kwargs);state=runner.state_dict()
        assert runner.starting_epoch==start
        for key in ['model','optimizer','scheduler']:assert_equal(state[key],saved[key])
        evidence.update(resume_weights_exact=True,resume_optimizer_exact=True,resume_scheduler_exact=True,
                        starting_learning_rates=[float(g['lr']) for g in state['optimizer']['param_groups']])
        update=runner.snapshot_manager.update
        def monitored_update(epoch,state_dict,last=False):
            nonlocal last_epoch
            update(epoch,state_dict,last=last);last_epoch=epoch
            if (epoch-start)%interval:return
            path=snapshot_path(epoch);evaluation=run/'validation'/f'epoch-{epoch:03d}'
            command=[sys.executable,'-B',str(Path(__file__).with_name('evaluate_fixed_checkpoint.py')),
                     '--run',str(run),'--checkpoint',str(path),'--reference-inputs',str(reference_inputs),'--output',str(evaluation)]
            with (run/f'validation-{epoch:03d}.log').open('w',encoding='utf8') as log:
                subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=300)
            measured=json.loads((evaluation/'evaluation-report.json').read_text())
            decision=monitor.update(epoch,measured['unfiltered']['mean_pixels'])
            record={'epoch':epoch,'mean_pixels':measured['unfiltered']['mean_pixels'],
                    'checkpoint_sha256':measured['checkpoint_sha256'],'evaluation':str(evaluation),**decision}
            history.append(record);atomic_json(run/'adaptive-progress.json',{'status':'running','policy':policy,'history':history})
            print(json.dumps(record),flush=True)
            if decision['stop']:raise PlateauReached()
        runner.snapshot_manager.update=monitored_update
        return runner
    started=time.perf_counter();api.build_training_runner=instrumented;reason='maximum_epoch_budget'
    try:
        api.train_network(run/'project/config.yaml',device='cuda:0',snapshot_path=checkpoint,
                          epochs=maximum,save_epochs=interval,max_snapshots_to_keep=20)
    except PlateauReached:reason='validation_plateau'
    finally:api.build_training_runner=original
    last_path=snapshot_path(last_epoch);best_path=snapshot_path(monitor.best_epoch)
    final=torch.load(last_path,map_location='cpu',weights_only=True)
    steps=lambda state:max(int(v['step']) for v in state['optimizer']['state'].values() if 'step' in v)
    updates=steps(final)-steps(saved);epochs=last_epoch-start
    assert updates==math.ceil(len(plan['training_rows'])/plan['batch_size'])*epochs
    if not all(torch.isfinite(v).all() for v in final['model'].values()):raise ValueError('Nonfinite trained model')
    report={'status':'completed','stop_reason':reason,'starting_epoch':start,'terminal_epoch':last_epoch,
            'selected_epoch':monitor.best_epoch,'best_mean_pixels':monitor.best_error,'additional_epochs':epochs,
            'optimizer_updates':updates,'starting_optimizer_steps':steps(saved),'ending_optimizer_steps':steps(final),
            'training_images':len(plan['training_rows']),'elapsed_seconds':time.perf_counter()-started,
            'checkpoint':str(best_path),'checkpoint_sha256':file_digest(best_path),'last_checkpoint':str(last_path),
            'policy':policy,'history':history,**evidence}
    atomic_json(run/'adaptive-progress.json',report);atomic_json(run/'training-report.json',report)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ['inputs','run','checkpoint','reference-inputs','policy']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--previous-error',type=float,required=True);a=p.parse_args()
    main(a.inputs,a.run,a.checkpoint,a.reference_inputs,a.previous_error,a.policy)
