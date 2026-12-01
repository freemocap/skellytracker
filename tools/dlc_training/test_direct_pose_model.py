import torch
from direct_pose_model import rotation_matrix,project_features,pose_loss,DirectPoseModel


def test_rotations_are_rigid_and_gradients_finite():
    values=torch.randn(40,6,requires_grad=True)
    rotations=rotation_matrix(values)
    torch.testing.assert_close(rotations@rotations.transpose(1,2),torch.eye(3).expand(40,3,3),atol=2e-6,rtol=1e-5)
    torch.testing.assert_close(torch.linalg.det(rotations),torch.ones(40))
    rotations.square().sum().backward();assert torch.isfinite(values.grad).all()


def test_projection_and_identity_loss():
    pose=torch.eye(4)[None];pose[:,2,3]=1000
    camera=torch.tensor([[[1000.,0,100],[0,1000,100],[0,0,1]]])
    points=torch.tensor([[0.,0,0],[10,20,0]])
    torch.testing.assert_close(project_features(pose,camera,points),torch.tensor([[[100.,100],[110,120]]]))
    assert pose_loss(pose,pose,camera,points,60)==0


def test_model_output_camera_depth_and_shape():
    torch.set_num_threads(2)
    model=DirectPoseModel(60).eval()
    image=torch.zeros(2,3,224,224)
    camera=torch.tensor([[[2000.,0,100],[0,2000,100],[0,0,1]]]).expand(2,3,3)
    with torch.inference_mode():pose=model(image,camera)
    assert pose.shape==(2,4,4) and torch.isfinite(pose).all() and (pose[:,2,3]>0).all()
    torch.testing.assert_close(torch.linalg.det(pose[:,:3,:3]),torch.ones(2),atol=1e-5,rtol=1e-5)
