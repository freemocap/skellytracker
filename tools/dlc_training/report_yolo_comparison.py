"""Publish reproducible metrics and plots without conflating model loss scales."""
import argparse
import html
import json
from pathlib import Path
import numpy as np
from project_store import atomic_json


def report(experiment):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    evaluations=[];arrays=[]
    for name,label in [('dlc-evaluation','DLC baseline'),('real-evaluation','YOLO real only'),
                       ('mixed-evaluation','YOLO real + synthetic')]:
        folder=experiment/name
        if not (folder/'evaluation-report.json').is_file():continue
        metrics=json.loads((folder/'evaluation-report.json').read_text())
        if name!='dlc-evaluation':
            run_name='real-run02' if name=='real-evaluation' else 'mixed-run01'
            progress=json.loads((experiment/run_name/'progress.json').read_text())
            export=json.loads((Path(progress['policy']['dataset'])/'export-report.json').read_text())
            metrics['training_budget']={'images':export['counts']['train'],'epochs':progress['epoch'],
                'best_epoch':progress['best_epoch'],'elapsed_seconds':progress['elapsed_seconds'],
                'image_presentations':export['counts']['train']*progress['epoch'],
                'stop_reason':progress['stop_reason']}
        with np.load(folder/'predictions.npz') as data:
            arrays.append({'names':data['image_names'].copy(),'mask':data['development_retained'].copy(),
                           'errors':data['development_errors'].copy()})
        geometry_name={'real-evaluation':'real-geometry','mixed-evaluation':'mixed-geometry','dlc-evaluation':'real-geometry'}[name]
        geometry=experiment/geometry_name/'comparison.json'
        if geometry.exists():
            metrics['geometry']=json.loads(geometry.read_text())['methods']['dlc' if name=='dlc-evaluation' else 'yolo']
        evaluations.append({'label':label,'directory':name,**metrics})
    if len(evaluations)<2:raise ValueError('Need at least two measured methods')
    for data in arrays:np.testing.assert_array_equal(data['names'],arrays[0]['names'])
    common=np.logical_and.reduce([data['mask'] for data in arrays])
    for row,data in zip(evaluations,arrays):
        row['common_confident_count']=int(common.sum())
        row['common_confident_mean_pixels']=float(data['errors'][common].mean()) if common.any() else None
    curves=[]
    for run in ('real-run02','mixed-run01'):
        path=experiment/run/'progress.json'
        if path.exists():curves.append((run,json.loads(path.read_text())))
    fig,axes=plt.subplots(1,3,figsize=(17,4.5))
    for name,progress in curves:
        history=progress['history']
        axes[0].plot([r['epoch'] for r in history],[r['training_loss'] for r in history],label=name)
        measured=[r for r in history if 'metrics' in r]
        axes[1].plot([r['epoch'] for r in measured],[r['metrics']['unfiltered']['mean_pixels'] for r in measured],label=name)
        axes[2].plot([r['elapsed_seconds']/60 for r in measured],[r['metrics']['unfiltered']['mean_pixels'] for r in measured],label=name)
    axes[0].set(title='YOLO training loss',xlabel='Epoch',ylabel='YOLO summed loss',yscale='log')
    axes[1].set(title='Fixed real-image development error',xlabel='Epoch',ylabel='Native pixels',yscale='log')
    axes[2].set(title='Error versus training time',xlabel='Elapsed minutes',ylabel='Native pixels',yscale='log')
    for axis in axes:axis.legend();axis.grid(alpha=.2)
    fig.tight_layout();fig.savefig(experiment/'comparison-curves.png',dpi=150);plt.close(fig)
    result={'schema_version':1,'methods':evaluations,'training_runs':{name:progress for name,progress in curves},
        'reference_note':'Automatic development labels, not independent ground truth; threshold0.6 is not equally calibrated across architectures',
        'comparison_note':'Same images and labels; DLC has prior curriculum/continued training; YOLO initialized from pretrained pose weights. Training histories differ.'}
    atomic_json(experiment/'comparison.json',result)
    def number(value):return f'{value:.2f}' if value is not None else '—'
    rows=''.join(f'<tr><td>{html.escape(r["label"])}</td><td>{number(r["unfiltered"]["mean_pixels"])}</td><td>{number(r["confidence_filtered"]["mean_pixels"])}</td><td>{r["confidence_filtered"]["count"]}/{r["valid_reference_count"]}</td><td>{r["missing_predictions"]}</td><td>{number(r["inference_median_ms"])}</td><td>{number(r["inference_p95_ms"])}</td></tr>' for r in evaluations)
    videos=''.join(f'<section><h2>{html.escape(r["label"])}</h2><video controls preload="metadata" src="{r["directory"]}/overlay.mp4"></video></section>' for r in evaluations)
    page=f'<!doctype html><meta charset="utf-8"><title>Benchy model comparison</title><style>body{{font:16px system-ui;background:#10161e;color:#eee;margin:30px}}td,th{{padding:12px;border-bottom:1px solid #567}}video,img{{width:100%;max-width:1100px}}section{{margin-top:30px}}</style><h1>YOLO and DLC · matched Benchy evaluation</h1><p>{result["reference_note"]}</p><p>{result["comparison_note"]}</p><table><tr><th>Method</th><th>Error px</th><th>Filtered px</th><th>Retained</th><th>Missing</th><th>Median ms</th><th>P95 ms</th></tr>{rows}</table><p>Timing: warm single-image prediction APIs, same predecoded640×480 images, preprocessing and postprocessing included; disk decoding and drawing excluded.</p><img src="comparison-curves.png">{videos}'
    budgets=''.join(f'<li>{html.escape(r["label"])}: {r["training_budget"]["images"]} images, {r["training_budget"]["epochs"]} epochs, {r["training_budget"]["image_presentations"]:,} image presentations, {r["training_budget"]["elapsed_seconds"]/60:.1f} minutes; selected epoch {r["training_budget"]["best_epoch"]}; {html.escape(r["training_budget"]["stop_reason"])}</li>' for r in evaluations if 'training_budget' in r)
    geometry_rows=''.join(f'<tr><td>{html.escape(r["label"])}</td><td>{r["geometry"]["challenge_solved"]}/{r["geometry"]["challenge_total"]}</td><td>{number(r["geometry"]["silhouette_iou"])}</td><td>{r["geometry"]["development_solved"]}/12</td><td>{number(r["geometry"]["development_projected_error"])}</td></tr>' for r in evaluations if 'geometry' in r)
    extras=f'<h2>Training cost</h2><ul>{budgets}</ul><p>DLC uses its retained bootstrap checkpoint, not a fresh time-matched training run.</p><h2>Rigid fit evidence</h2><table><tr><th>Method</th><th>Challenge poses</th><th>IoU among solved</th><th>Development poses</th><th>Projected error px</th></tr>{geometry_rows}</table><p>Pose metrics are conditional on solved cases; compare coverage too. These are automatic references and silhouette evidence, not pose ground truth.</p>'
    page=page.replace('<img src="comparison-curves.png">',extras+'<img src="comparison-curves.png">')
    (experiment/'comparison.html').write_text(page,encoding='utf8')
    print(json.dumps([{k:r[k] for k in ('label','unfiltered','confidence_filtered','inference_median_ms')} for r in evaluations]))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--experiment',type=Path,required=True)
    report(parser.parse_args().experiment)
