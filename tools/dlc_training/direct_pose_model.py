"""Per-image rigid pose prediction with a reusable image encoder.

Object-to-camera matrices use centered STL millimetres and OpenCV camera axes.
Rotation columns use the continuous representation in [@zhou2019Rotation].
Encoder initialization and normalization follow [@torchvisionResnet18].
"""
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18, ResNet18_Weights


def rotation_matrix(rotation_values):
    first = F.normalize(rotation_values[..., :3], dim=-1, eps=1e-8)
    second = rotation_values[..., 3:]
    second = F.normalize(second-(first*second).sum(-1,keepdim=True)*first,dim=-1,eps=1e-8)
    return torch.stack((first,second,torch.linalg.cross(first,second,dim=-1)),dim=-1)


def project_features(pose_matrices, camera_matrices, surface_points):
    camera_points = surface_points.unsqueeze(0) @ pose_matrices[:,:3,:3].transpose(1,2) + pose_matrices[:,None,:3,3]
    homogeneous = camera_points @ camera_matrices.transpose(1,2)
    return homogeneous[...,:2]/homogeneous[...,2:].clamp_min(1.)


class DirectPoseModel(nn.Module):
    def __init__(self, object_extent_mm, pretrained=False):
        super().__init__()
        self.encoder = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        self.encoder.fc = nn.Identity()
        self.pose_head = nn.Sequential(nn.Linear(516,256),nn.ReLU(),nn.Dropout(.1),nn.Linear(256,9))
        nn.init.normal_(self.pose_head[-1].weight,std=.001)
        with torch.no_grad():
            self.pose_head[-1].bias.copy_(torch.tensor([1.,0,0,0,1,0,0,0,0]))
        self.register_buffer('object_extent_mm',torch.tensor(float(object_extent_mm)))
        self.register_buffer('image_mean',torch.tensor([.485,.456,.406])[None,:,None,None])
        self.register_buffer('image_std',torch.tensor([.229,.224,.225])[None,:,None,None])

    def forward(self, image_values, camera_matrices):
        size=image_values.shape[-1]
        camera_features=torch.stack((torch.log(camera_matrices[:,0,0]/size),
            torch.log(camera_matrices[:,1,1]/size),camera_matrices[:,0,2]/size,camera_matrices[:,1,2]/size),dim=-1)
        features=self.encoder((image_values-self.image_mean)/self.image_std)
        values=self.pose_head(torch.cat((features,camera_features),dim=-1))
        rotation=rotation_matrix(values[:,:6])
        center=(size-1)/2+values[:,6:8]*size
        depth=camera_matrices[:,0,0]*self.object_extent_mm/size*values[:,8].clamp(-3,3).exp()
        translation=torch.stack(((center[:,0]-camera_matrices[:,0,2])/camera_matrices[:,0,0]*depth,
            (center[:,1]-camera_matrices[:,1,2])/camera_matrices[:,1,1]*depth,depth),dim=-1)
        pose=torch.eye(4,device=values.device,dtype=values.dtype).expand(len(values),4,4).clone()
        pose[:,:3,:3]=rotation;pose[:,:3,3]=translation
        return pose


def pose_loss(predicted,reference,camera_matrices,surface_points,object_extent_mm):
    predicted_points=surface_points[None]@predicted[:,:3,:3].transpose(1,2)+predicted[:,None,:3,3]
    reference_points=surface_points[None]@reference[:,:3,:3].transpose(1,2)+reference[:,None,:3,3]
    spatial_loss=F.smooth_l1_loss(predicted_points/object_extent_mm,reference_points/object_extent_mm)
    projection_loss=F.smooth_l1_loss(project_features(predicted,camera_matrices,surface_points)/224,
        project_features(reference,camera_matrices,surface_points)/224)
    return spatial_loss+projection_loss
