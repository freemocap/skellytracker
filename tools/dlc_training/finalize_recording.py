"""Verify and publish the bounded rebuild's run, evaluation and reproducibility files."""
import csv
import importlib.metadata
import json
from pathlib import Path
import cv2
import numpy as np
from project_store import TrainingProject,atomic_json,file_digest


def main(root):
    import torch
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    project=TrainingProject(root)
    run=root/'working/baseline-training-v001';evaluation=root/'working/baseline-evaluation-v001'
    plan=json.loads((run/'run-plan.json').read_text());inputs=Path(plan['inputs'])
    folder=Path(plan['pose_path']).parent
    metrics=json.loads((evaluation/'matched-metrics.json').read_text())
    stages={};rows=[]
    for epoch in [60,120]:
        phase=json.loads((run/f'phase-{epoch}.json').read_text())
        assert phase['status']=='completed'
        if epoch==120:
            assert phase['resume_weights_exact'] and phase['resume_optimizer_exact'] and phase['resume_scheduler_exact']
        path=folder/f'snapshot-{epoch:03d}.pt'
        checkpoint=torch.load(path,map_location='cpu',weights_only=True)
        assert checkpoint['metadata']['epoch']==epoch
        steps=sorted({int(v['step']) for v in checkpoint['optimizer']['state'].values()})
        assert steps==[epoch*11]
        stages[str(epoch)]={'optimizer_updates':steps[0],'elapsed_seconds':phase['elapsed_seconds'],
                           'train_loss':checkpoint['metadata']['losses']['train.total_loss'],
                           'development_loss':checkpoint['metadata']['losses']['eval.total_loss'],
                           'checkpoint_sha256':file_digest(path)}
        capture=cv2.VideoCapture(str(evaluation/f'challenge-epoch-{epoch}-browser.mp4'))
        count=0
        while True:
            ok,image=capture.read()
            if not ok:break
            assert image.shape[:2]==(720,1450)
            if count==60:cv2.imwrite(str(evaluation/f'challenge-epoch-{epoch}-preview.jpg'),image)
            count+=1
        capture.release();assert count==121
    with np.load(inputs/'input-labels.npz') as a:labels={k:a[k] for k in a.files}
    input_manifest=json.loads((inputs/'input-manifest.json').read_text())
    training=np.array([r['split']=='training' for r in input_manifest['images']])
    counts=labels['label_valid'][training].sum(0)
    coverage={'feature_names':labels['feature_names'].tolist(),'training_counts':counts.tolist(),
              'untrained_features':labels['feature_names'][counts==0].tolist()}
    atomic_json(evaluation/'feature-coverage.json',coverage)
    atomic_json(evaluation/'training-verification.json',{'status':'passed','stages':stages,
                'resume':'exact model, optimizer, scheduler state verified before epoch61',
                'video_frames_each':121,'video_dimensions':[1450,720]})
    for path in [run/'phase-60-learning_stats.csv',folder/'learning_stats.csv']:
        with path.open() as stream:rows.extend(csv.DictReader(stream))
    loss_rows={int(r['step']):r for r in rows}
    fig,axes=plt.subplots(1,3,figsize=(16,4))
    for col,label in [('losses/train.total_loss','Training'),('losses/eval.total_loss','Development')]:
        points=[(e,float(r[col])) for e,r in sorted(loss_rows.items()) if r.get(col)]
        axes[0].plot(*zip(*points),label=label)
    axes[0].set(xlabel='Epoch',ylabel='DLC loss',title='Training and development loss');axes[0].legend()
    for key,label in [('unfiltered','All qualified references'),('confidence_filtered','Confidence ≥ 0.6')]:
        axes[1].plot([0,60,120],[metrics['by_epoch'][str(e)][key]['mean_pixels'] for e in [0,60,120]],marker='o',label=label)
        axes[2].plot([60,120],[metrics['by_epoch'][str(e)][key]['mean_pixels'] for e in [60,120]],marker='o',label=label)
    axes[1].set(xlabel='Epoch',ylabel='Mean native-pixel error (log scale)',title='Agreement with automatic labels');axes[1].set_yscale('log');axes[1].legend()
    common=metrics['common_confident_points_epochs_60_120']
    axes[2].plot([60,120],[common[str(e)]['mean_pixels'] for e in [60,120]],marker='o',label=f"Same {common['60']['count']} confident points")
    axes[2].set(xlabel='Epoch',ylabel='Mean native-pixel error',title='Trained checkpoint comparison');axes[2].legend()
    fig.tight_layout();fig.savefig(evaluation/'training-curves.png',dpi=160);plt.close(fig)
    table=''
    for epoch in [0,60,120]:
        result=metrics['by_epoch'][str(epoch)];filtered=result['confidence_filtered'];stage=stages.get(str(epoch))
        loss=f"{stage['train_loss']:.6f} / {stage['development_loss']:.6f}" if stage else 'Not trained'
        error=f"{filtered['mean_pixels']:.2f}" if filtered['count'] else 'No points above threshold'
        table+=f"<tr><td>{epoch}</td><td>{loss}</td><td>{result['unfiltered']['mean_pixels']:.2f} / 227</td><td>{error} / {filtered['count']}</td></tr>"
    page=f'''<!doctype html><meta charset="utf-8"><title>Rebuilt Benchy baseline</title>
<style>body{{max-width:1500px;margin:24px auto;background:#191b22;color:#eee;font:17px system-ui}}table{{border-collapse:collapse}}td,th{{padding:12px;border:1px solid #68707b}}video,img{{width:100%}}p{{max-width:1100px}}</style>
<h1>Rebuilt Benchy baseline</h1><p>42 training images, 12 development images, 50 explicit geometry features. No manual keypoint labels. Training: 120 epochs, 1,320 optimizer updates, {sum(s['elapsed_seconds'] for s in stages.values()):.1f} seconds. Resume verified at epoch 60.</p>
<p>Errors measure agreement with automatically fitted geometry, not ground-truth tracking accuracy. Development was reserved before training but selected after exploratory fitting. The videos use the same difficult interval, frames 600–840; that interval has no qualified reference labels.</p>
<table><tr><th>Epoch</th><th>Training / development loss</th><th>Mean native-pixel error / point count</th><th>Confidence ≥ 0.6 error / count</th></tr>{table}</table>
<p>On the same 98 confident points: epoch 60 = {common['60']['mean_pixels']:.2f}px, epoch 120 = {common['120']['mean_pixels']:.2f}px. Development loss did not improve from epoch 60 to 120. Four features have no accepted training examples: {', '.join(coverage['untrained_features'])}.</p>
<img src="training-curves.png" alt="Training curves and matched errors"><h2>Epoch 60 — same held-out footage</h2><video controls src="challenge-epoch-60-browser.mp4"></video><h2>Epoch 120 — same held-out footage</h2><video controls src="challenge-epoch-120-browser.mp4"></video>
<p>Green points have confidence ≥ 0.6. Confidence is a detector score, not proof of geometric correctness. Portrait cameras are together on the left; landscape cameras are stacked on the right. This page is read-only; datasets, decisions and checkpoints are files on disk.</p>'''
    (evaluation/'index.html').write_text(page,encoding='utf8')
    atomic_json(run/'environment-packages.json',{d.metadata['Name']:d.version for d in importlib.metadata.distributions()})
    sources={}
    for owner,directory in [('skellytracker',Path(__file__).parent),('skellyforge',Path('C:/Users/jonma/code-stuff/github/freemocap/project/repos/skellyforge/tools/stl_training'))]:
        for path in directory.iterdir():
            if path.is_file() and path.suffix in ('.py','.md','.lock','.toml'):
                sources[owner+'/'+path.name]=path
    project.publish('assets','rebuild-source-v002',sources,{'purpose':'Completed rebuild code and locked dependency specification'})
    def publish_tree(collection,version,directory,metadata):
        return project.publish(collection,version,{p.relative_to(directory).as_posix():p for p in directory.rglob('*') if p.is_file()},metadata)
    publish_tree('datasets','training-inputs-v001',inputs,{'geometry':'automatic-geometry-v001','preprocessing':'public runtime fit_preprocess','manual_labels':False})
    publish_tree('runs','baseline-v001',run,{'terminal_epoch':120,'optimizer_updates':1320,'training_dataset':'training-inputs-v001','checkpoint_resume_verified':True})
    publish_tree('evaluations','baseline-v001',evaluation,{'run':'baseline-v001','references':'automatic geometry; not empirical ground truth','feature_coverage':coverage})
    project.backup(root.parent.parent.parent/'training_backups/benchy/completed-rebuild-v001')
    print(json.dumps({'status':'verified, published and backed up','report':str(root/'evaluations/baseline-v001/index.html'),'stages':stages},indent=2))


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--project',type=Path,required=True);a=p.parse_args();main(a.project)
