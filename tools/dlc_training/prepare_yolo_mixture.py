"""Add verified synthetic training examples without altering real validation."""
import argparse
import json
from pathlib import Path
import shutil
import numpy as np
from PIL import Image
from prepare_yolo_dataset import encode_label
from project_store import atomic_json, file_digest


def prepare(real, synthetic, output):
    original=json.loads((real/'export-report.json').read_text())
    manifest=json.loads((synthetic/'input-manifest.json').read_text())
    with np.load(synthetic/'input-labels.npz') as data:labels={key:data[key] for key in data.files}
    np.testing.assert_array_equal(original['feature_names'],labels['feature_names'])
    validation=json.loads((synthetic/'validation-report.json').read_text())
    if validation['maximum_distorted_prepared_coordinate_error']>.001:
        raise ValueError('Synthetic projection validation failed')
    output.mkdir(parents=True,exist_ok=False)
    for category in ('images','labels'):
        for group in ('train','val'):
            target=output/category/group;target.mkdir(parents=True)
            for source in (real/category/group).iterdir():
                if not source.is_file():continue
                shutil.copyfile(source,target/source.name)
                if file_digest(source)!=file_digest(target/source.name):raise ValueError('Real data changed')
    count=0
    for index,row in enumerate(manifest['images']):
        if not labels['label_valid'][index].any():continue
        source=synthetic/(row['id']+'.png')
        target=output/'images/train'/source.name
        if target.exists():raise ValueError('Synthetic identity collides with real image')
        with Image.open(source) as image:size=image.size
        encoded=encode_label(labels['keypoint_xy'][index],labels['label_valid'][index],size)
        label_path=output/'labels/train'/(row['id']+'.txt')
        np.savetxt(label_path,encoded[None],fmt='%.12g')
        parsed=np.loadtxt(label_path)[5:].reshape(-1,3)
        valid=labels['label_valid'][index]
        np.testing.assert_array_equal(parsed[:,2]>0,valid)
        np.testing.assert_allclose(parsed[valid,:2]*size,labels['keypoint_xy'][index][valid],atol=1e-6)
        shutil.copyfile(source,target);count+=1
    config=json.loads((real/'dataset.yaml').read_text());config['path']=output.resolve().as_posix()
    atomic_json(output/'dataset.yaml',config)
    report={**original,'counts':{'train':original['counts']['train']+count,'val':original['counts']['val']},
        'synthetic_images':count,'real_dataset_sha256':file_digest(real/'export-report.json'),
        'synthetic_labels_sha256':file_digest(synthetic/'input-labels.npz'),
        'synthetic_manifest_sha256':file_digest(synthetic/'input-manifest.json'),
        'validation_policy':'All real validation images and labels byte-identical; synthetic images train only'}
    atomic_json(output/'export-report.json',report)
    print(json.dumps(report['counts']))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for name in ('real','synthetic','output'):parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args();prepare(args.real,args.synthetic,args.output)
