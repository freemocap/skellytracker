"""Continue complete DLC training state for one explicitly bounded dataset round."""
import argparse
import json
import math
import os
from pathlib import Path
import time
os.environ.setdefault('DLClight','True'); os.environ.setdefault('MPLBACKEND','Agg')
from project_store import atomic_json, file_digest
from train_recording import prepare


def main(inputs, run, checkpoint, epochs):
    import torch
    import deeplabcut.pose_estimation_pytorch.apis.training as api
    torch.set_num_threads(2)
    if not 0 < epochs <= 120: raise ValueError('Round exceeds approved epoch bound')
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    starting_epoch = saved['metadata']['epoch']; terminal_epoch=starting_epoch+epochs
    prepare(inputs,run)
    plan=json.loads((run/'run-plan.json').read_text())
    plan.update(starting_epoch=starting_epoch,terminal_epoch=terminal_epoch,total_epochs=epochs,
                parent_checkpoint=str(checkpoint),parent_checkpoint_sha256=file_digest(checkpoint))
    atomic_json(run/'run-plan.json',plan)
    original=api.build_training_runner; evidence={}
    def assert_equal(left,right):
        if isinstance(left,torch.Tensor):torch.testing.assert_close(left.cpu(),right.cpu(),rtol=0,atol=0)
        elif isinstance(left,dict):
            assert left.keys()==right.keys()
            for k in left: assert_equal(left[k],right[k])
        elif isinstance(left,(tuple,list)):
            assert len(left)==len(right)
            for a,b in zip(left,right):assert_equal(a,b)
        else:assert left==right
    def instrumented(**kwargs):
        runner=original(**kwargs); state=runner.state_dict()
        assert runner.starting_epoch==starting_epoch
        for key in ['model','optimizer','scheduler']:assert_equal(state[key],saved[key])
        evidence.update(resume_weights_exact=True,resume_optimizer_exact=True,resume_scheduler_exact=True,
                        starting_learning_rates=[float(g['lr']) for g in state['optimizer']['param_groups']])
        return runner
    def steps(state):return max(int(v['step']) for v in state['optimizer']['state'].values() if 'step' in v)
    initial_steps=steps(saved);api.build_training_runner=instrumented;started=time.perf_counter()
    try:
        api.train_network(run/'project/config.yaml',device='cuda:0',snapshot_path=checkpoint,
                          epochs=epochs,save_epochs=60,max_snapshots_to_keep=5)
    finally:api.build_training_runner=original
    folder=Path(plan['pose_path']).parent; final=[]
    for path in folder.glob('snapshot*.pt'):
        state=torch.load(path,map_location='cpu',weights_only=True)
        if state['metadata']['epoch']==terminal_epoch:final.append(path)
    regular=[p for p in final if 'best' not in p.name];final=regular or final
    if len(final)!=1:raise ValueError(f'Expected terminal checkpoint: {final}')
    state=torch.load(final[0],map_location='cpu',weights_only=True)
    if not all(torch.isfinite(v).all() for v in state['model'].values()):raise ValueError('Nonfinite trained weights')
    updates=steps(state)-initial_steps;expected=math.ceil(len(plan['training_rows'])/plan['batch_size'])*epochs
    if updates!=expected:raise ValueError(f'Unexpected optimizer updates: {updates} != {expected}')
    atomic_json(run/'training-report.json',{'status':'completed','starting_epoch':starting_epoch,
                'terminal_epoch':terminal_epoch,'additional_epochs':epochs,'optimizer_updates':updates,
                'starting_optimizer_steps':initial_steps,'ending_optimizer_steps':steps(state),
                'checkpoint':str(final[0]),'checkpoint_sha256':file_digest(final[0]),
                'elapsed_seconds':time.perf_counter()-started,'training_images':len(plan['training_rows']),
                'ending_learning_rates':[float(g['lr']) for g in state['optimizer']['param_groups']],**evidence})


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ['inputs','run','checkpoint']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--epochs',type=int,required=True);a=p.parse_args();main(a.inputs,a.run,a.checkpoint,a.epochs)
