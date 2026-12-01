"""Compare fixed-epoch models against identical references; publish both evidence and limits."""
import argparse
import csv
import json
from pathlib import Path
import shutil
import subprocess
import cv2
import numpy as np
from evaluate_recording import error_summary
from project_store import TrainingProject,atomic_json,file_digest


def arrays(path):
    with np.load(path,allow_pickle=False) as archive:return {k:archive[k] for k in archive.files}


def compare(root,ffmpeg):
    project=TrainingProject(root)
    baseline=root/'evaluations/baseline-v001';new=root/'working/two-stage-evaluation-v001'
    run=root/'working/two-stage-training-v001';output=root/'working/two-stage-comparison-v001'
    for collection,version in [('runs','baseline-v001'),('datasets','training-inputs-v001'),('datasets','two-stage-inputs-v001'),('evaluations','baseline-v001')]:project.verify(collection,version)
    original_inputs=root/'datasets/training-inputs-v001';new_inputs=root/'datasets/two-stage-inputs-v001'
    labels=arrays(original_inputs/'input-labels.npz');other_labels=arrays(new_inputs/'input-labels.npz')
    manifest=json.loads((original_inputs/'input-manifest.json').read_text())
    development=[i for i,r in enumerate(manifest['images']) if r['split']=='development']
    target=labels['keypoint_xy'][development];valid=labels['label_valid'][development];scale=labels['image_transforms'][development,0]
    np.testing.assert_array_equal(target,other_labels['keypoint_xy'][development])
    np.testing.assert_array_equal(labels['label_valid'],other_labels['label_valid'])
    initial_old=arrays(baseline/'predictions-0.npz');initial_new=arrays(new/'predictions-0.npz')
    np.testing.assert_array_equal(initial_old['image_names'],initial_new['image_names'])
    np.testing.assert_allclose(initial_old['keypoint_values'],initial_new['keypoint_values'],rtol=0,atol=1e-6)
    results={};curve_errors={}
    old_training=json.loads((baseline/'training-verification.json').read_text())['stages']
    new_training=json.loads((run/'matched-training-verification.json').read_text())['epochs']
    for epoch in [60,120]:
        a=arrays(baseline/f'predictions-{epoch}.npz');b=arrays(new/f'predictions-{epoch}.npz')
        for key in ['image_names','feature_names']:np.testing.assert_array_equal(a[key],b[key])
        old_pred=a['keypoint_values'][:len(development)];new_pred=b['keypoint_values'][:len(development)]
        old_stats,old_error,old_conf=error_summary(old_pred,target,valid,scale)
        new_stats,new_error,new_conf=error_summary(new_pred,target,valid,scale)
        common=old_conf&new_conf
        common_stats={name:{'count':int(common.sum()),'mean_pixels':float(error[common].mean()) if common.any() else None} for name,error in [('shared_only',old_error),('two_stage',new_error)]}
        per_camera={}
        for camera in sorted({r['id'].split('-')[0] for r in manifest['images']}):
            select=np.array([manifest['images'][i]['id'].startswith(camera+'-') for i in development])
            per_camera[camera]={'reference_count':int(valid[select].sum()),
                'shared_only_mean_pixels':float(old_error[select][valid[select]].mean()),
                'two_stage_mean_pixels':float(new_error[select][valid[select]].mean())}
        footage_coverage={name:float((value['keypoint_values'][len(development):,:,2]>=.6).mean()) for name,value in [('shared_only',a),('two_stage',b)]}
        results[str(epoch)]={'shared_only':old_stats,'two_stage':new_stats,'same_confident_points':common_stats,
                'per_camera':per_camera,'challenge_confident_fraction':footage_coverage,
                'shared_only_development_loss':old_training[str(epoch)]['development_loss'],
                'two_stage_development_loss':new_training[str(epoch)]['losses']['eval.total_loss']}
        curve_errors[epoch]=(old_error,new_error)
    refinements=json.loads((root/'datasets/camera-refinement-v001/refinement-report.json').read_text())
    before=np.array([r['before_iou'] for r in refinements['images']]);after=np.array([r['after_iou'] for r in refinements['images']])
    report={'comparison':'one matched seed, fresh initialization; only training coordinates changed',
            'initial_predictions_match':True,'fixed_reference_count':int(valid.sum()),'by_epoch':results,
            'refinement':{'attempted_images':len(before),'improved_images':refinements['improved_images'],'mean_iou_before':float(before.mean()),'mean_iou_after':float(after.mean())},
            'limits':['References are automatic shared-fit projections, not independent ground truth; this reference convention can favor the shared-only model.',
                      'Development interval was selected after exploratory geometry fitting, before training.',
                      'One seed and a small dataset do not establish generalization; identical augmentation policy does not imply identical crops because DLC crop sampling uses labels.',
                      'Four geometry features have no accepted training labels in either run.'],
            'run_identity':{'baseline_manifest_sha256':file_digest(root/'runs/baseline-v001/manifest.json'),'refined_input_manifest_sha256':file_digest(new_inputs/'manifest.json')}}
    atomic_json(output/'comparison-metrics.json',report)
    render_curves(root,run,results,output)
    for epoch in [60,120]:
        destination=output/f'two-stage-epoch-{epoch}.mp4'
        subprocess.run([str(ffmpeg),'-hide_banner','-loglevel','error','-n','-i',str(new/f'challenge-epoch-{epoch}.mp4'),'-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(destination)],check=True)
        shutil.copyfile(baseline/f'challenge-epoch-{epoch}-browser.mp4',output/f'shared-only-epoch-{epoch}.mp4')
        for method in ['two-stage','shared-only']:
            capture=cv2.VideoCapture(str(output/f'{method}-epoch-{epoch}.mp4'));count=0
            while True:
                ok,image=capture.read()
                if not ok:break
                assert image.shape[:2]==(720,1450)
                if epoch==120 and count==60:cv2.imwrite(str(output/f'{method}-preview.jpg'),image)
                count+=1
            capture.release();assert count==121
    shutil.copyfile(new_inputs/'label-refinement-evidence.jpg',output/'label-refinement-evidence.jpg')
    rows=''
    for epoch in [60,120]:
        r=results[str(epoch)]
        for key,name in [('shared_only','Shared fit only'),('two_stage','Shared fit + per-camera refinement')]:
            m=r[key];f=m['confidence_filtered'];common=r['same_confident_points'][key]
            rows+=f"<tr><td>{epoch}</td><td>{name}</td><td>{m['unfiltered']['mean_pixels']:.2f}</td><td>{m['unfiltered']['median_pixels']:.2f}</td><td>{f['mean_pixels']:.2f} / {f['count']}</td><td>{common['mean_pixels']:.2f} / {common['count']}</td><td>{r[key+'_development_loss']:.6f}</td></tr>"
    html=f'''<!doctype html><meta charset="utf-8"><title>Shared fit versus two-stage labels</title>
<style>body{{background:#181a20;color:#eee;font:16px system-ui;max-width:1500px;margin:24px auto}}table{{border-collapse:collapse;width:100%}}td,th{{padding:10px;border:1px solid #626976}}img{{width:100%}}.videos{{display:grid;grid-template-columns:1fr 1fr;gap:12px}}video{{width:100%}}button{{padding:12px;margin:10px;background:#334356;color:white;border:1px solid #abc}}p{{max-width:1200px}}</style>
<h1>Matched label-method comparison</h1><p>Same 42 training images, 784 labeled points, 12 development images, 227 fixed references, 50 keypoint identities, original epoch-zero weights, fresh optimizer, seed, batch size, augmentation policy and 120-epoch budget. Only training coordinates changed. Both runs restart at epoch 60. Initial predictions match.</p>
<p>The second stage starts from each shared 3D pose and adjusts the pose for each camera independently. It improved silhouette overlap in {len(before)} attempted images as follows: {refinements['improved_images']} accepted refinements; mean IoU {before.mean():.3f} to {after.mean():.3f}. Other images retain original labels. No labels were manually placed.</p>
<table><tr><th>Epoch</th><th>Labels</th><th>Mean error px (227 points)</th><th>Median px</th><th>Filtered mean px / count</th><th>Same confident points: mean px / count</th><th>Development loss</th></tr>{rows}</table>
<p>Confidence threshold: 0.6. Errors are in native camera pixels. References are the SAME automatic shared-fit projections for both models, not independent ground truth; they can favor the shared-only convention. Training loss uses different targets and is not directly comparable. This is one matched seed on a small dataset.</p>
<img src="comparison-curves.png" alt="Matched loss and error comparisons">
<h2>Epoch 120 — identical challenge footage</h2><button onclick="for(const v of document.querySelectorAll('video')){{v.currentTime=0;v.play()}}">Play both from start</button><button onclick="for(const v of document.querySelectorAll('video'))v.pause()">Pause both</button>
<div class="videos"><div><h3>Shared fit only</h3><video controls preload="metadata" src="shared-only-epoch-120.mp4"></video></div><div><h3>Shared fit + per-camera refinement</h3><video controls preload="metadata" src="two-stage-epoch-120.mp4"></video></div></div>
<p>Both videos contain the same 121 source frames, with the same layout and confidence cutoff. No smoothing was added. Challenge footage has no qualified reference labels, so confidence coverage is not accuracy.</p>
<h2>Training-label changes</h2><p>Magenta: original projection. Green: refined projection. Examples with the largest overlap improvements.</p><img src="label-refinement-evidence.jpg">
<p>Four keypoints lack training examples in both runs. Independent per-camera corrections do not constitute one physically consistent 3D trajectory. All data and reports are saved on disk outside the worktree.</p>'''
    (output/'index.html').write_text(html,encoding='utf8')
    print(json.dumps(report,indent=2))


def render_curves(root,run,results,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(16,4))
    for method,folder in [('Shared fit only',root/'runs/baseline-v001'),('Two-stage labels',run)]:
        plan=json.loads((folder/'run-plan.json').read_text())
        # Published run configs retain their original work path; read the published CSV instead.
        csv_paths=list(folder.glob('project/dlc-models-pytorch/**/learning_stats.csv'))+[folder/'phase-60-learning_stats.csv']
        rows={}
        for path in csv_paths:
            with path.open() as stream:
                for r in csv.DictReader(stream):rows[int(r['step'])]=r
        for index,column in [(0,'losses/train.total_loss'),(1,'losses/eval.total_loss')]:
            points=[(epoch,float(r[column])) for epoch,r in sorted(rows.items()) if r.get(column)]
            axes[index].plot(*zip(*points),label=method)
    axes[0].set(title='Training loss (different label targets)',xlabel='Epoch',ylabel='DLC loss')
    axes[1].set(title='Development loss (identical targets)',xlabel='Epoch',ylabel='DLC loss')
    for key,label in [('shared_only','Shared fit only'),('two_stage','Two-stage labels')]:
        axes[2].plot([60,120],[results[str(e)][key]['unfiltered']['mean_pixels'] for e in [60,120]],marker='o',label=label)
    axes[2].set(title='Same 227 reference points',xlabel='Epoch',ylabel='Mean native-pixel error')
    for axis in axes:axis.legend()
    fig.tight_layout();fig.savefig(output/'comparison-curves.png',dpi=160);plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--project',type=Path,required=True);p.add_argument('--ffmpeg',type=Path,required=True);a=p.parse_args();compare(a.project,a.ffmpeg)
