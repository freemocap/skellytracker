"""Bounded direct-pose experiment, independent images and disk-backed progress."""
import argparse
import json
from pathlib import Path
import time
import cv2
import numpy as np
import torch
from project_store import atomic_json,file_digest
from direct_pose_model import DirectPoseModel,pose_loss,project_features


def main(project,output,max_epochs=300):
    torch.set_num_threads(4);cv2.setNumThreads(1)
    torch.manual_seed(20261104);np.random.seed(20261104)
    if not torch.cuda.is_available():raise RuntimeError('CUDA required for this recorded experiment')
    if any((p/'.git').exists() for p in (output.resolve(),*output.resolve().parents)):
        raise ValueError('Training artifacts must be outside Git')
    output.mkdir(parents=True,exist_ok=False)
    dataset=project/'datasets/per-image-pose-v001'
    torch.hub.set_dir(str(project/'assets/torch-encoder-cache'))
    with np.load(dataset/'pose-labels.npz') as archive:values={k:archive[k] for k in archive.files}
    with np.load(project/'datasets/automatic-geometry-v001/geometry.npz') as archive:
        points=archive['feature_positions_mm'].astype(np.float32)
    extent=float(np.ptp(points,axis=0).max())
    images=np.stack([cv2.cvtColor(cv2.imread(str(dataset/'images'/f'{name}.png')),cv2.COLOR_BGR2RGB) for name in values['image_ids']])
    image_tensor=torch.tensor(images.transpose(0,3,1,2),device='cuda',dtype=torch.float32)/255
    camera_tensor=torch.tensor(values['crop_intrinsics'],device='cuda',dtype=torch.float32)
    pose_tensor=torch.tensor(values['object_to_camera_mm'],device='cuda',dtype=torch.float32)
    point_tensor=torch.tensor(points,device='cuda')
    scale_tensor=torch.tensor(values['crop_transforms'][:,0,0],device='cuda',dtype=torch.float32)
    train_ids=torch.tensor(np.flatnonzero(values['split_names']=='training'),device='cuda')
    dev_ids=torch.tensor(np.flatnonzero(values['split_names']=='development'),device='cuda')
    policy={'maximum_epochs':max_epochs,'evaluation_interval':10,'patience_epochs':60,'minimum_improvement_pixels':.05,
        'batch_size':16,'seed':20261104,'training_images':len(train_ids),'development_images':len(dev_ids),
        'dataset':str(dataset),'dataset_sha256':file_digest(dataset/'pose-labels.npz'),
        'encoder':'ResNet18 ImageNet1K V1','loss':'smooth L1 surface displacement / object extent + projection displacement / 224',
        'object_extent_mm':extent,'learning_rates':{'encoder':.00002,'head':.0002},
        'label_semantics':'per-image automatic estimates, not ground truth',
        'selection_metric':'all fixed surface features reprojected into native undistorted image; not DLC visible-keypoint metric'}
    atomic_json(output/'policy.json',policy)
    model=DirectPoseModel(extent,pretrained=True).cuda()
    optimizer=torch.optim.AdamW([{'params':model.encoder.parameters(),'lr':.00002},
        {'params':model.pose_head.parameters(),'lr':.0002}],weight_decay=.0001)
    history=[];best_error=float('inf');anchor_error=float('inf');anchor_epoch=0;best_epoch=0;started=time.perf_counter()
    for epoch in range(1,max_epochs+1):
        model.train()
        # Preserve ImageNet batch statistics with this small correlated dataset.
        for module in model.modules():
            if isinstance(module,torch.nn.BatchNorm2d):module.eval()
        order=train_ids[torch.randperm(len(train_ids),device='cuda')];loss_sum=0.
        for ids in order.split(16):
            brightness=torch.rand((len(ids),1,1,1),device='cuda')*.3+.85
            image_batch=(image_tensor[ids]*brightness).clamp(0,1)
            optimizer.zero_grad(set_to_none=True)
            predicted=model(image_batch,camera_tensor[ids])
            loss=pose_loss(predicted,pose_tensor[ids],camera_tensor[ids],point_tensor,extent)
            if not torch.isfinite(loss):raise ValueError('Nonfinite training loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);optimizer.step()
            loss_sum+=float(loss.detach())*len(ids)
        row={'epoch':epoch,'training_loss':loss_sum/len(train_ids),'elapsed_seconds':time.perf_counter()-started}
        if epoch%10==0 or epoch==1:
            model.eval()
            with torch.inference_mode():
                predicted=model(image_tensor[dev_ids],camera_tensor[dev_ids])
                residual=project_features(predicted,camera_tensor[dev_ids],point_tensor)-project_features(pose_tensor[dev_ids],camera_tensor[dev_ids],point_tensor)
                error=float((residual.norm(dim=-1)/scale_tensor[dev_ids,None]).mean())
                validation=float(pose_loss(predicted,pose_tensor[dev_ids],camera_tensor[dev_ids],point_tensor,extent))
            if not np.isfinite(error):raise ValueError('Nonfinite evaluation error')
            row.update(validation_loss=validation,mean_pixels=error)
            if error<best_error:
                best_error,best_epoch=error,epoch
                torch.save({'state_dict':model.state_dict(),'epoch':epoch,'mean_pixels':error,'object_extent_mm':extent},output/'best-model.pt')
            if anchor_error-error>=.05:anchor_error,anchor_epoch=error,epoch
            row['epochs_without_improvement']=epoch-anchor_epoch
        history.append(row)
        state={'status':'running','epoch':epoch,'best_epoch':best_epoch,'best_mean_pixels':best_error,
               'history':history,'policy':policy}
        atomic_json(output/'progress.json',state)
        print(json.dumps(row),flush=True)
        if epoch%10==0 and epoch-anchor_epoch>=60:break
    selected=torch.load(output/'best-model.pt',map_location='cuda',weights_only=True)
    model.load_state_dict(selected['state_dict']);model.eval()
    with torch.inference_mode():
        predictions=torch.cat([model(image_tensor[ids],camera_tensor[ids]) for ids in torch.arange(len(images),device='cuda').split(32)])
    np.savez_compressed(output/'predictions.npz',image_ids=values['image_ids'],object_to_camera_mm=predictions.cpu().numpy())
    state.update(status='completed',stop_reason='validation_plateau' if epoch<max_epochs else 'epoch_cap',
                 elapsed_seconds=time.perf_counter()-started,checkpoint_sha256=file_digest(output/'best-model.pt'))
    atomic_json(output/'progress.json',state);atomic_json(output/'training-report.json',state)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--project',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--max-epochs',type=int,default=300)
    args=parser.parse_args();main(args.project,args.output,args.max_epochs)
