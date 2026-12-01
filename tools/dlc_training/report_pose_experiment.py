"""Summarize externally computed geometry comparisons and learned-model runs."""
import argparse
import html
import json
from pathlib import Path
import shutil
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from project_store import TrainingProject,atomic_json


def main(root):
    experiment=root/'working/pose-experiment-v001'
    run=experiment/'direct-pose-run01'
    comparison=experiment/'comparison-report-v002'
    report=json.loads((comparison/'comparison.json').read_text())
    training=json.loads((run/'training-report.json').read_text())
    inference=json.loads((experiment/'direct-pose-evaluation/inference-report.json').read_text())
    if any(m['development_solved_images']!=12 for m in report['methods'].values()):
        raise ValueError('This matched development comparison requires exactly the fixed 12 images for each method')
    rows=training['history'];evaluations=[r for r in rows if 'mean_pixels' in r]
    figure,axes=plt.subplots(1,2,figsize=(12,4))
    axes[0].semilogy([r['epoch'] for r in rows],[r['training_loss'] for r in rows],label='Training')
    axes[0].semilogy([r['epoch'] for r in evaluations],[r['validation_loss'] for r in evaluations],label='Development')
    axes[0].set(title='Direct-pose loss',xlabel='Epoch',ylabel='Combined pose/projection loss');axes[0].legend()
    axes[1].plot([r['epoch'] for r in evaluations],[r['mean_pixels'] for r in evaluations])
    axes[1].axvline(training['best_epoch'],color='green',linestyle='--',label='Selected checkpoint')
    axes[1].set(title='Development projected-feature error',xlabel='Epoch',ylabel='Native pixels');axes[1].legend()
    figure.tight_layout();figure.savefig(comparison/'training-curves.png',dpi=160);plt.close(figure)
    table=''.join(f"<tr><td>{html.escape(name)}</td><td>{m['challenge_solved_images']}/484</td><td>{100*m['common_challenge_mean_iou']:.1f}%</td><td>{m['development_mean_projected_error_pixels']:.2f} px</td></tr>" for name,m in report['methods'].items())
    page=f'''<!doctype html><meta charset="utf-8"><title>Benchy pose comparison</title>
<style>body{{background:#10161e;color:#eef3f8;font:16px system-ui;max-width:1400px;margin:30px auto;padding:20px}}p{{line-height:1.5}}table{{border-collapse:collapse}}td,th{{padding:14px;border:1px solid #456}}img,video{{width:100%}}.videos{{display:grid;grid-template-columns:1fr 1fr;gap:20px}}a{{color:#f3c763}}</style>
<h1>Per-image Benchy pose comparison</h1><p>Direct pose: pretrained ResNet18 plus a newly trained pose head. DLC: strongest epoch720 keypoint checkpoint followed by per-image PnP RANSAC and rigid refinement. No multi-view fusion or temporal smoothing in either pose output.</p>
<table><tr><th>Method</th><th>Returned challenge poses</th><th>Silhouette overlap on 363 common images</th><th>Projected error on fixed 12 development images</th></tr>{table}</table>
<p>Automatic geometry references are not independent ground truth. The direct model always returns a pose when a crop exists; its greater output coverage does not establish reliability. Both use the same moving-yellow localization, which may select a distractor. Silhouette agreement can hide orientation or depth ambiguity.</p>
<p>The metrics show different strengths: DLC plus fitting agrees better with the development pose references; the direct model achieves better silhouette overlap on common challenge frames. Neither result establishes a universal winner. DLC remains the retained tracking baseline.</p>
<h2>Training</h2><p>174 training images, 12 development images; stopped at epoch {training['epoch']}, selected epoch {training['best_epoch']}. Training duration {training['elapsed_seconds']:.1f} seconds. Evaluation every10epochs; stop after60epochs without .05pixel improvement; cap300epochs.</p><img src="training-curves.png" alt="Direct pose learning curves">
<p>Warm single-image GPU inference: median {inference['single_image_median_ms']:.2f}ms, p95 {inference['single_image_p95_ms']:.2f}ms. Batch32: {inference['batch32_ms_per_image']:.2f}ms/image. These exclude localization, decoding, undistortion and transfers; no matched DLC inference-speed claim is made.</p>
<h2>Identical held-out footage · green predicted STL outlines</h2><button onclick="document.querySelectorAll('video').forEach(v=>{{v.currentTime=0;v.play()}})">Restart both</button><div class="videos"><section><h3>Direct pose</h3><video controls preload="metadata" src="direct-pose.mp4"></video></section><section><h3>DLC + STL fitting</h3><video controls preload="metadata" src="dlc-pose.mp4"></video></section></div>
<p>121 frames per camera; 484 camera images. MegaPose deferred with user approval because pretrained weights could not be retrieved. No MegaPose results are presented.</p>'''
    (comparison/'index.html').write_text(page,encoding='utf8')
    atomic_json(comparison/'training-summary.json',{k:v for k,v in training.items() if k!='history'})
    shutil.copyfile(experiment/'direct-pose-evaluation/inference-report.json',comparison/'inference-report.json')
    project=TrainingProject(root)
    project.publish('runs','direct-pose-v001',{p.name:p for p in run.iterdir() if p.is_file()},
                    {'selected_epoch':training['best_epoch'],'dataset':'per-image-pose-v001'})
    target=project.publish('evaluations','pose-comparison-v001',
        {p.name:p for p in comparison.iterdir() if p.is_file() and not p.name.endswith('-raw.mp4')},
        {'methods':['direct-pose','dlc-pose'],'megapose':'deferred','no_independent_ground_truth':True})
    print(target)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--project',type=Path,required=True);a=p.parse_args();main(a.project)
