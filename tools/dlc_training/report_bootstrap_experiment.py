"""Disk-backed numerical comparison, curves and identical-footage videos."""
import argparse
from collections import Counter
import csv
import html
import json
from pathlib import Path
import subprocess
import numpy as np
from evaluate_recording import error_summary, render_video
from project_store import atomic_json, file_digest


def loss_rows(run):
    files=list(run.glob('project/dlc-models-pytorch/**/train/learning_stats.csv'))
    if len(files)!=1:raise ValueError(f'Expected one loss log in {run}')
    with files[0].open() as stream:return list(csv.DictReader(stream))


def main(root,experiment,output,ffmpeg=None):
    import cv2
    cv2.setNumThreads(1)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    output.mkdir(parents=True,exist_ok=False)
    config=json.loads((experiment/'controller-config.json').read_text())
    baseline=json.loads(Path(config['starting_evaluation']).read_text())['by_epoch']['120']
    initial_run=Path(config['starting_run']);initial_inputs=root/'datasets/two-stage-inputs-v001'
    manifest=json.loads((initial_inputs/'input-manifest.json').read_text())
    with np.load(initial_inputs/'input-labels.npz') as a:labels={k:a[k] for k in a.files}
    dev=[i for i,r in enumerate(manifest['images']) if r['split']=='development']
    training=[i for i,r in enumerate(manifest['images']) if r['split']=='training']
    references=labels['label_valid'][dev];target=labels['keypoint_xy'][dev];scales=labels['image_transforms'][dev,0]
    baseline_predictions=root/'evaluations/two-stage-v001/predictions-120.npz'
    with np.load(baseline_predictions) as a:base_values=a['keypoint_values'];image_names=a['image_names']
    rows=[{'label':'Starting model','stage_id':'starting-model','round':0,'epoch':120,'training_images':int(labels['label_valid'][training].any(-1).sum()),
           'training_points':int(labels['label_valid'][training].sum()),'added_images':0,'added_points':0,'old_points_quarantined':0,
           'optimizer_updates':1320,'promoted':True,'metrics':baseline,'run':str(initial_run),
           'challenge_confident_fraction':float((base_values[len(dev):,:,2]>=.6).mean())}]
    values=[base_values];curves=[('Starting model',loss_rows(initial_run))]
    for stage in sorted(experiment.glob('round-*')):
        if not stage.is_dir():continue
        run=stage/'training'
        if (run/'run-plan.json').exists():curves.append((stage.name,loss_rows(run)))
        if not (stage/'evaluation/evaluation-report.json').exists():continue
        evaluation=stage/'candidate-evaluation' if (stage/'candidate-evaluation/evaluation-report.json').exists() else stage/'evaluation'
        metrics=json.loads((evaluation/'evaluation-report.json').read_text())
        dataset=json.loads((stage/'dataset-report.json').read_text());trained=json.loads((run/'training-report.json').read_text())
        with np.load(evaluation/'predictions.npz') as a:
            np.testing.assert_array_equal(a['image_names'],image_names);values.append(a['keypoint_values'])
        label=f"Round {metrics['round']}"+(' extended' if stage.name.endswith('-extension') else '')+(' candidate' if evaluation.name=='candidate-evaluation' else '')
        if stage.name.endswith('continuation'):label+=' continued'
        rows.append({'label':label,'stage_id':stage.name,'round':metrics['round'],'epoch':metrics['epoch'],
                     **{k:dataset[k] for k in ['training_images','training_points','added_images','added_points','old_points_quarantined']},
                     'optimizer_updates':trained['optimizer_updates'],'training_seconds':trained['elapsed_seconds'],
                     'promoted':metrics['promote'],'metrics':metrics,'run':str(run),
                     'challenge_confident_fraction':metrics['challenge_confident_fraction'],
                     'candidate_decisions':dict(Counter(r['reason'] for r in dataset['decisions'])),
                     'added_groups':dict(Counter(r['candidate_group'] for r in dataset['decisions'] if r['reason']=='accepted'))})
    masks=[];errors=[]
    for row,predictions in zip(rows,values):
        result,error,mask=error_summary(predictions[:len(dev)],target,references,scales)
        if not np.isclose(result['unfiltered']['mean_pixels'],row['metrics']['unfiltered']['mean_pixels'],rtol=0,atol=1e-10):
            raise ValueError('Stored metrics do not reproduce from predictions')
        errors.append(error);masks.append(mask)
    common=np.logical_and.reduce(masks)
    for row,error in zip(rows,errors):
        row['common_confident_count']=int(common.sum())
        row['common_confident_mean_pixels']=float(error[common].mean()) if common.any() else None
        row['per_camera_errors']={}
        for camera in sorted({manifest['images'][i]['id'].split('-')[0] for i in dev}):
            selector=np.array([manifest['images'][i]['id'].startswith(camera+'-') for i in dev])
            row['per_camera_errors'][camera]=float(error[selector][references[selector]].mean())
        row['final_training_loss']=None;row['final_development_loss']=None
        for record in loss_rows(Path(row['run'])):
            if record.get('losses/train.total_loss'):row['final_training_loss']=float(record['losses/train.total_loss'])
            if record.get('losses/eval.total_loss'):row['final_development_loss']=float(record['losses/eval.total_loss'])
        run_plan=json.loads((Path(row['run'])/'run-plan.json').read_text());dataset=Path(run_plan['inputs'])
        data_manifest=json.loads((dataset/'input-manifest.json').read_text())
        training_ids=[i for i,r in enumerate(data_manifest['images']) if r['split']=='training']
        with np.load(dataset/'input-labels.npz') as a:
            counts=a['label_valid'][training_ids].sum(0)
            row['feature_label_counts']={str(name):int(count) for name,count in zip(a['feature_names'],counts)}
            row['untrained_keypoints']=[str(name) for name,count in zip(a['feature_names'],counts) if count==0]
            row['trained_keypoint_count']=int((counts>0).sum())
    fig,axes=plt.subplots(2,2,figsize=(14,9))
    for label,records in curves:
        for ax,column in [(axes[0,0],'losses/train.total_loss'),(axes[0,1],'losses/eval.total_loss')]:
            pts=[(int(r['step']),float(r[column])) for r in records if r.get(column)]
            if pts:ax.plot(*zip(*pts),label=label)
    for ax,title in [(axes[0,0],'Training loss'),(axes[0,1],'Development loss')]:
        ax.set(xlabel='Checkpoint epoch (continued state)',ylabel='DLC loss',title=title,yscale='log');ax.legend();ax.grid(alpha=.2)
    x=np.arange(len(rows));names=[r['label'] for r in rows]
    axes[1,0].plot(x,[r['metrics']['unfiltered']['mean_pixels'] for r in rows],'-o',label='All 227 fixed reference points')
    axes[1,0].plot(x,[r['metrics']['confidence_filtered']['mean_pixels'] for r in rows],'-o',label='Confidence >= 0.6 (changing subset)')
    if common.any():axes[1,0].plot(x,[r['common_confident_mean_pixels'] for r in rows],'-o',label=f'Same {int(common.sum())} confident points')
    axes[1,0].set(xticks=x,xticklabels=names,ylabel='Mean error (native pixels)',title='Agreement with automatic geometry');axes[1,0].legend();axes[1,0].grid(alpha=.2)
    axes[1,1].bar(x-.2,[r['training_images'] for r in rows],.4,label='Training images')
    axes[1,1].bar(x+.2,[r['metrics']['confidence_filtered']['count'] for r in rows],.4,label='Confident reference predictions / 227')
    axes[1,1].set(xticks=x,xticklabels=names,title='Dataset growth and evaluated coverage',ylabel='Count');axes[1,1].legend()
    fig.suptitle('Yellow Benchy: automatic bootstrapping | identical evaluation references',fontsize=14)
    fig.tight_layout();fig.savefig(output/'training-curves.png',dpi=160);plt.close(fig)
    adaptive=[]
    for stage in sorted(experiment.glob('round-*')):
        progress=stage/'training/adaptive-progress.json'
        if progress.exists():
            data=json.loads(progress.read_text());plan=json.loads((stage/'training/run-plan.json').read_text())
            parents=[r for r in rows if r['metrics']['checkpoint_sha256']==plan['parent_checkpoint_sha256']]
            if parents:
                data['history']=[{'epoch':plan['starting_epoch'],'mean_pixels':parents[-1]['metrics']['unfiltered']['mean_pixels'],
                                  'epochs_without_meaningful_improvement':0},*data['history']]
            adaptive.append((stage.name,data))
    if adaptive:
        fig,axes=plt.subplots(1,2,figsize=(14,4))
        for label,data in adaptive:
            h=data['history']
            if not h:continue
            axes[0].plot([r['epoch'] for r in h],[r['mean_pixels'] for r in h],'-o',label=label)
            axes[1].plot([r['epoch'] for r in h],[r['epochs_without_meaningful_improvement'] for r in h],'-o',label=label)
        axes[0].set(title='Adaptive validation: same 227 reference points',xlabel='Checkpoint epoch',ylabel='Mean error (native pixels)')
        axes[1].axhline(60,color='red',linestyle='--',label='Stop threshold: 60 epochs')
        axes[1].set(title='Plateau patience (0.05-pixel improvement threshold)',xlabel='Checkpoint epoch',ylabel='Epochs since meaningful improvement')
        for ax in axes:ax.legend();ax.grid(alpha=.2)
        fig.tight_layout();fig.savefig(output/'adaptive-progress.png',dpi=160);plt.close(fig)
    if ffmpeg:
        seq=json.loads((root/'working/challenge-inputs-v001/sequence.json').read_text())
        for row,predictions in zip(rows,values):
            stem=row['stage_id'];raw=output/f'{stem}-raw.mp4';final=output/f'{stem}.mp4'
            render_video(root,seq,predictions[len(dev):],raw,row['epoch'])
            subprocess.run([str(ffmpeg),'-hide_banner','-loglevel','error','-i',str(raw),'-c:v','libx264','-threads','2','-preset','fast','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(final)],check=True)
            row['video']=final.name
    result_path=experiment/'experiment-result.json';state=json.loads(result_path.read_text()) if result_path.exists() else {'status':'running'}
    selected_row=next((r for r in rows if state.get('best_run') and Path(r['run'])==Path(state['best_run'])),
                      next(r for r in reversed(rows) if r['promoted']))
    report={'status':state['status'],'rows':rows,'common_confident_count':int(common.sum()),'experiment_result':state,
            'selected_model':selected_row['label'],'selected_epoch':selected_row['epoch'],
            'reference_semantics':'Automatic geometry references, not independent ground truth. Repeated selection makes these development data.',
            'causal_limit':'More labels and more training change together; gains do not isolate their individual effects.',
            'automation':'No AI-agent orchestration or manual keypoint-labeling decisions in the round controller; DLC remains the trained predictor.'}
    atomic_json(output/'comparison.json',report)
    with (output/'comparison.csv').open('w',newline='',encoding='utf8') as stream:
        writer=csv.writer(stream);writer.writerow(['model','epoch','training_images','training_points','added_images','mean_px','median_px','rmse_px','filtered_mean_px','filtered_count','common_mean_px','common_count','train_loss','dev_loss','challenge_confident_fraction','promoted'])
        for r in rows:
            m=r['metrics'];writer.writerow([r['label'],r['epoch'],r['training_images'],r['training_points'],r['added_images'],m['unfiltered']['mean_pixels'],m['unfiltered']['median_pixels'],m['unfiltered']['rmse_pixels'],m['confidence_filtered']['mean_pixels'],m['confidence_filtered']['count'],r['common_confident_mean_pixels'],r['common_confident_count'],r['final_training_loss'],r['final_development_loss'],r['challenge_confident_fraction'],r['promoted']])
    table=''.join(f"<tr><td>{r['label']}</td><td>{r['epoch']}</td><td>{r['training_images']} / {r['training_points']}</td><td>{r['metrics']['unfiltered']['mean_pixels']:.2f}</td><td>{r['metrics']['unfiltered']['median_pixels']:.2f}</td><td>{r['metrics']['confidence_filtered']['mean_pixels']:.2f} / {r['metrics']['confidence_filtered']['count']}</td><td>{r['final_development_loss']:.6f}</td><td>{'Starting reference' if r['round']==0 else ('Improved' if r['promoted'] else 'Previous model kept')}</td></tr>" for r in rows)
    videos=''.join(f"<section><h2>{r['label']} · epoch {r['epoch']}</h2><video controls preload='metadata' src='{r['video']}'></video></section>" for r in rows if 'video' in r)
    page=f"""<!doctype html><meta charset='utf-8'><title>Yellow Benchy bootstrapping</title>
<style>body{{font:16px system-ui;background:#111820;color:#e9eff6;margin:32px auto;max-width:1500px;padding:0 20px}}h1{{margin-bottom:8px}}p{{max-width:1100px;line-height:1.5}}table{{border-collapse:collapse;width:100%;margin:24px 0}}th,td{{padding:12px;border-bottom:1px solid #40505e;text-align:left}}img{{width:100%;background:white}}.videos{{display:grid;grid-template-columns:1fr 1fr;gap:16px}}video{{width:100%}}button,a{{color:#8ed4ff}}button{{background:#22384b;border:1px solid #527590;padding:10px;cursor:pointer}}h2{{font-size:18px}}</style>
<h1>Yellow Benchy: automatic bootstrapping</h1><p>Status: {html.escape(state['status'])}. Two-stage geometry labels; identical reference images and footage across models. No manual labeling or AI-agent acceptance decisions.</p>
<p><strong>Selected completed model: {selected_row['label']}, epoch {selected_row['epoch']}.</strong> Loss columns describe the end of each training run; the selected checkpoint can precede its final epoch when adaptive stopping retains an earlier result.</p>
<p><strong>Interpretation:</strong> Errors measure agreement with 227 automatically generated geometry references, not independent ground truth. Confidence-filtered errors use different point subsets; the plot also compares the same confident points. More training and additional labels change together, so this experiment does not separate their effects.</p>
<table><thead><tr><th>Model</th><th>Epoch</th><th>Training images / points</th><th>Mean px</th><th>Median px</th><th>Filtered px / count</th><th>Dev loss</th><th>Decision</th></tr></thead><tbody>{table}</tbody></table>
<p><a href='comparison.csv'>Download numerical comparison</a> · <a href='comparison.json'>Full evidence and per-camera errors</a></p><img src='training-curves.png' alt='Training curves, matched errors, and coverage'>
{'<img src="adaptive-progress.png" alt="Native pixel validation and adaptive stopping patience">' if adaptive else ''}
<p>Videos use identical reserved frames 600–840, in the original recording's timing, with confidence ≥ 0.6 predictions. No display smoothing. Two portrait cameras sit beside two stacked landscape cameras.</p>
<button onclick="for(const v of document.querySelectorAll('video')){{v.currentTime=0;v.play();}}">Restart and play all</button>
<button onclick="for(const v of document.querySelectorAll('video'))v.pause();">Pause all</button><div class='videos'>{videos}</div>"""
    (output/'index.html').write_text(page,encoding='utf8')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ['project','experiment','output']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--ffmpeg',type=Path);a=p.parse_args();main(a.project,a.experiment,a.output,a.ffmpeg)
