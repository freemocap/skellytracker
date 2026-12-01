"""Bounded official DLC training on immutable automatically fitted recording labels."""
import argparse
import json
import os
from pathlib import Path
import shutil
import time
os.environ.setdefault('DLClight','True')
os.environ.setdefault('MPLBACKEND','Agg')
import numpy as np
from project_store import atomic_json, file_digest


def prepare(inputs,run):
    import deeplabcut
    import pandas as pd  # Required by DLC's HDF label adapter only.
    from deeplabcut.utils import auxiliaryfunctions as af
    from deeplabcut.core.engine import Engine
    from deeplabcut.core.config.utils import read_config_as_dict,write_config
    from deeplabcut.pose_estimation_pytorch.data.dlcloader import DLCLoader
    from training_policy import configure_training_policy
    manifest=json.loads((inputs/'input-manifest.json').read_text())
    with np.load(inputs/'input-labels.npz') as archive: labels={k:archive[k] for k in archive.files}
    selected=[i for i,r in enumerate(manifest['images']) if r['split'] in ('training','development') and labels['label_valid'][i].any()]
    # DLC sorts its merged annotation table by image path before applying split indices.
    selected.sort(key=lambda i: manifest['images'][i]['id'] + '.png')
    train=[i for i,index in enumerate(selected) if manifest['images'][index]['split']=='training']
    test=[i for i,index in enumerate(selected) if manifest['images'][index]['split']=='development']
    if not train or not test:raise ValueError('Both training and development labels required')
    run.mkdir(parents=True,exist_ok=False)
    project=run/'project';folder=project/'labeled-data/geometry';folder.mkdir(parents=True)
    names=[manifest['images'][i]['id']+'.png' for i in selected]
    for name in names:shutil.copyfile(inputs/'images'/name,folder/name)
    xy=labels['keypoint_xy'][selected].copy();xy[~labels['label_valid'][selected]]=np.nan
    scorer='automatic_geometry'
    columns=pd.MultiIndex.from_product([[scorer],labels['feature_names'].tolist(),['x','y']],names=['scorer','bodyparts','coords'])
    index=pd.MultiIndex.from_tuples([('labeled-data','geometry',n) for n in names])
    table=pd.DataFrame(xy.reshape(len(names),-1),index=index,columns=columns)
    hdf=folder/f'CollectedData_{scorer}.h5';table.to_hdf(hdf,key='df_with_missing',mode='w')
    np.testing.assert_array_equal(pd.read_hdf(hdf).to_numpy(),xy.reshape(len(names),-1))
    config,_=af.create_config_template();fraction=round(len(train)/len(selected),2)
    config.update(Task='rebuilt_benchy',scorer=scorer,date='Nov03',project_path=str(project.resolve()),
                  video_sets={str(project/'videos/geometry.mp4'):{'crop':'0, 640, 0, 480'}},
                  bodyparts=labels['feature_names'].tolist(),skeleton=[],multianimalproject=False,
                  default_net_type='resnet_50',default_augmenter='default',TrainingFraction=[fraction],
                  iteration=0,snapshotindex=-1,cropping=False,start=0,stop=1,numframes2pick=len(selected),
                  x1=0,x2=640,y1=0,y2=480,batch_size=4,engine='pytorch')
    af.write_config(project/'config.yaml',config)
    deeplabcut.create_training_dataset(project/'config.yaml',Shuffles=[1],trainIndices=[train],testIndices=[test],net_type='resnet_50',engine=Engine.PYTORCH,userfeedback=False)
    posepath=next(project.glob('dlc-models-pytorch/**/train/pytorch_config.yaml'))
    pose=read_config_as_dict(posepath)
    configure_training_policy(pose,'dlc-default')
    pose['train_settings'].update(batch_size=4,dataloader_workers=0,seed=20261103,epochs=120)
    pose['runner']['snapshots'].update(save_epochs=60,max_snapshots=5,save_optimizer_state=True)
    pose['runner']['eval_interval']=20
    write_config(posepath,pose)
    saved_split = DLCLoader.load_split(af.read_config(project/'config.yaml'), shuffle=1)
    merged_path, = (project/'training-datasets').rglob(f'CollectedData_{scorer}.h5')
    merged_index = pd.read_hdf(merged_path).index
    if len(set(names)) != len(names) or len(merged_index) != len(names):
        raise ValueError('Duplicate or missing image identities in DLC annotation tables')
    for split_name, intended_indices in [('train', train), ('test', test)]:
        actual_names = [merged_index[i][-1] for i in saved_split[split_name]]
        if sorted(actual_names) != sorted(names[i] for i in intended_indices):
            raise ValueError(f'DLC {split_name} filenames differ from requested split')

    shutil.copyfile(posepath,run/'prepared-pose.yaml')
    atomic_json(run/'run-plan.json',{'inputs':str(inputs.resolve()),'input_manifest_sha256':file_digest(inputs/'input-manifest.json'),
        'input_labels_sha256':file_digest(inputs/'input-labels.npz'),'pose_path':str(posepath.resolve()),
        'training_rows':train,'development_rows':test,'selected_input_indices':selected,
        'total_epochs':120,'restart_epoch':60,'batch_size':4,'seed':20261103,
        'references':'automatically fitted projections; not empirical ground truth',
        'old_onnx_comparison':'not numerically comparable: old feature coordinates were lost',
        'max_seconds_per_phase':900})
    print(json.dumps({'training_images':len(train),'development_images':len(test),'run':str(run)}))


def train_phase(run,terminal_epoch,resume,initial_checkpoint=None):
    import torch
    import deeplabcut.pose_estimation_pytorch.apis.training as api
    torch.set_num_threads(2)
    plan=json.loads((run/'run-plan.json').read_text())
    if resume and initial_checkpoint:raise ValueError('Choose epoch-zero initialization or continuation, not both')
    if terminal_epoch not in (plan['restart_epoch'],plan['total_epochs']):raise ValueError('Outside bounded plan')
    inputs=Path(plan['inputs'])
    assert file_digest(inputs/'input-labels.npz')==plan['input_labels_sha256']
    assert file_digest(inputs/'input-manifest.json')==plan['input_manifest_sha256']
    report=run/f'phase-{terminal_epoch}.json'
    if report.exists():raise FileExistsError(report)
    original=api.build_training_runner
    evidence={}
    def instrumented(**kwargs):
        runner=original(**kwargs)
        state=runner.state_dict()
        if resume:
            saved=torch.load(resume,map_location=runner.device,weights_only=True)
            assert runner.starting_epoch==plan['restart_epoch']
            for name,value in state['model'].items():torch.testing.assert_close(value,saved['model'][name],rtol=0,atol=0)
            for key,values in saved['optimizer']['state'].items():
                for name,value in values.items():
                    actual=state['optimizer']['state'][key][name]
                    if isinstance(value,torch.Tensor):torch.testing.assert_close(actual,value,rtol=0,atol=0)
                    else:assert actual==value
            assert state.get('scheduler')==saved.get('scheduler')
            evidence.update(resume_weights_exact=True,resume_optimizer_exact=True,resume_scheduler_exact=True,
                            resumed_epoch=runner.starting_epoch,resume_sha256=file_digest(resume))
        else:
            if initial_checkpoint:
                initial=torch.load(initial_checkpoint,map_location=runner.device,weights_only=True)
                if initial['metadata']['epoch']!=0 or initial['optimizer']['state']:
                    raise ValueError('Matched initialization must be an untrained epoch-zero checkpoint')
                runner.model.load_state_dict(initial['model'],strict=True)
                state=runner.state_dict()
                assert not state['optimizer']['state']
                for name,value in state['model'].items():torch.testing.assert_close(value,initial['model'][name],rtol=0,atol=0)
                evidence.update(initial_weights_exact=True,initial_checkpoint_sha256=file_digest(initial_checkpoint),fresh_optimizer=True)
            torch.save(state,Path(plan['pose_path']).parent/'snapshot-000.pt')
            evidence['initial_checkpoint']='snapshot-000.pt'
        return runner
    api.build_training_runner=instrumented
    started=time.perf_counter()
    # DLC interprets epochs as ADDITIONAL epochs when resuming.
    epochs_to_run=terminal_epoch-(plan['restart_epoch'] if resume else 0)
    api.train_network(run/'project/config.yaml',device='cuda:0',snapshot_path=resume,
                      epochs=epochs_to_run,save_epochs=60,max_snapshots_to_keep=5)
    atomic_json(report,{'status':'completed','terminal_epoch':terminal_epoch,
                      'elapsed_seconds':time.perf_counter()-started,**evidence})


if __name__=='__main__':
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='command',required=True)
    s=sub.add_parser('prepare');s.add_argument('--inputs',type=Path,required=True);s.add_argument('--run',type=Path,required=True)
    s=sub.add_parser('train');s.add_argument('--run',type=Path,required=True);s.add_argument('--terminal-epoch',type=int,required=True);s.add_argument('--resume',type=Path);s.add_argument('--initial-checkpoint',type=Path)
    a=p.parse_args()
    if a.command=='prepare':prepare(a.inputs,a.run)
    else:train_phase(a.run,a.terminal_epoch,a.resume,a.initial_checkpoint)
