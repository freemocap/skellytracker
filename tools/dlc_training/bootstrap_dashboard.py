"""Read-only localhost dashboard over authoritative experiment files on disk."""
import argparse
import csv
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import mimetypes
import os
from pathlib import Path
import re
import time
from urllib.parse import unquote, urlsplit
from project_store import atomic_json


def read_json(path, default=None):
    try:return json.loads(path.read_text(encoding='utf8'))
    except FileNotFoundError:return default


def read_curve(run):
    paths=list(run.glob('project/dlc-models-pytorch/**/train/learning_stats.csv'))
    if not paths:return []
    with paths[0].open() as stream:rows=list(csv.DictReader(stream))
    points=[]
    for row in rows:
        try:
            epoch=int(row['step']);entry={'epoch':epoch}
            for key,column in [('train','losses/train.total_loss'),('validation','losses/eval.total_loss')]:
                value=float(row[column]) if row.get(column) else None
                entry[key]=value if value is not None and math.isfinite(value) else None
            points.append(entry)
        except (ValueError,TypeError,KeyError):continue  # Ignore an in-flight final CSV row.
    return points


def build_state(root,experiment):
    config=read_json(experiment/'controller-config.json')
    policy=read_json(experiment/'adaptive-policy.json',{})
    baseline=read_json(Path(config['starting_evaluation']))['by_epoch']['120']
    baseline_curve=read_curve(Path(config['starting_run']))
    initial_plan=read_json(Path(config['starting_run'])/'run-plan.json')
    initial_images=read_json(Path(initial_plan['inputs'])/'input-manifest.json')['images']
    initial_training=[r for r in initial_images if r['split']=='training' and r['valid_points']>0]
    stages=[{'id':'starting-model','label':'Starting model','epoch':120,'metrics':baseline,'curve':baseline_curve,
             'dataset':{'training_images':len(initial_training),'training_points':sum(r['valid_points'] for r in initial_training),'added_images':0},'training':{},'status':'complete','promoted':True}]
    latest_source=Path(config['starting_evaluation']).stat().st_mtime
    for folder in sorted(experiment.glob('round-*')):
        if not folder.is_dir():continue
        run=folder/'training';plan=read_json(run/'run-plan.json',{})
        curve=read_curve(run);adaptive=read_json(run/'adaptive-progress.json',{})
        trained=read_json(run/'training-report.json',{});evaluation=read_json(folder/'evaluation/evaluation-report.json')
        candidate=read_json(folder/'candidate-evaluation/evaluation-report.json')
        if candidate:evaluation=candidate
        dataset=read_json(folder/'dataset-report.json',{})
        number=int(folder.name.split('-')[1]);label=f'Round {number}'+(' extension' if folder.name.endswith('extension') else '')+(' candidate' if candidate else '')
        if folder.name.endswith('continuation'):label+=' continuation'
        stage={'id':folder.name,'label':label,'curve':curve,'adaptive':adaptive,'training':trained,'metrics':evaluation,
               'dataset':dataset,'epoch':curve[-1]['epoch'] if curve else plan.get('starting_epoch'),
               'starting_epoch':plan.get('starting_epoch'),'maximum_epoch':plan.get('terminal_epoch'),
               'status':'complete' if evaluation else ('evaluating' if trained else ('training' if plan else 'preparing')),
               'promoted':evaluation.get('promote',False) if evaluation else False}
        stages.append(stage)
        for pattern in ['training/adaptive-progress.json','training/training-report.json','evaluation/evaluation-report.json','dataset-report.json','training/project/dlc-models-pytorch/**/train/learning_stats.csv']:
            for p in folder.glob(pattern):latest_source=max(latest_source,p.stat().st_mtime)
    journals=[]
    for path in (experiment/'journal').glob('*.json'):
        record=read_json(path,{})
        journals.append({'stage':path.stem,'status':record.get('status'),'started':record.get('started_unix',0),
                         'elapsed_seconds':record.get('elapsed_seconds'),'error':record.get('error')})
        latest_source=max(latest_source,path.stat().st_mtime)
    journals.sort(key=lambda r:r['started'])
    active=next((r for r in reversed(journals) if r['status']=='running'),None)
    result=read_json(experiment/'experiment-result.json')
    completed=[s for s in stages if s['metrics']]
    selected=min(completed,key=lambda s:s['metrics']['unfiltered']['mean_pixels'])
    # The live best also includes validated intermediate adaptive checkpoints.
    live_best={'label':selected['label'],'epoch':selected['metrics'].get('epoch',120),'error':selected['metrics']['unfiltered']['mean_pixels']}
    for s in stages:
        h=s.get('adaptive',{}).get('history',[])
        if h and h[-1]['best_mean_pixels']<live_best['error']:
            live_best={'label':s['label'],'epoch':h[-1]['best_epoch'],'error':h[-1]['best_mean_pixels']}
    videos={}
    for comparison in experiment.glob('*report*/comparison.json'):
        report=read_json(comparison,{})
        for row in report.get('rows',[]):
            if not row.get('video'):continue
            path=comparison.parent/row['video']
            if not path.is_file():continue
            key=row.get('stage_id',f"round-{row['round']:02d}");modified=path.stat().st_mtime
            if key not in videos or modified>videos[key]['modified']:
                videos[key]={'id':key,'label':row['label'],'epoch':row['epoch'],'path':path.relative_to(root).as_posix(),'modified':modified}
    pose_report=root/'working/pose-experiment-v001/comparison-report-v002'
    pose_comparison=read_json(pose_report/'comparison.json')
    if pose_comparison:
        for key,label in [('direct-pose','Direct STL pose'),('dlc-pose','DLC + per-image STL fit')]:
            path=pose_report/f'{key}.mp4'
            if path.exists():videos[key]={'id':key,'label':label,'epoch':100 if key=='direct-pose' else 720,'path':path.relative_to(root).as_posix(),'modified':path.stat().st_mtime}
    for path in (root/'working/yolo-synthetic-v001').glob('synthetic-dataset*/synthetic-grid.mp4'):
        videos['synthetic']={'id':'synthetic','label':'Blender synthetic sequence','epoch':0,
            'path':path.relative_to(root).as_posix(),'modified':path.stat().st_mtime}
    for path in (root/'working/yolo-synthetic-v001').glob('*-evaluation/overlay.mp4'):
        identity=path.parent.name
        videos[identity]={'id':identity,'label':identity.replace('-',' '),'epoch':'selected',
            'path':path.relative_to(root).as_posix(),'modified':path.stat().st_mtime}
    aligned=root/'working/yolo-synthetic-v001/aligned-replacements-v2'
    if (aligned/'aligned-review.mp4').exists():
        path=aligned/'aligned-review.mp4'
        videos['aligned-review']={'id':'aligned-review','label':'Original / exact-frame replacement — awaiting review','epoch':0,
            'path':path.relative_to(root).as_posix(),'modified':path.stat().st_mtime}
    smooth=root/'working/yolo-synthetic-v001/smooth-sweep-review-v1'
    if (smooth/'aligned-review.mp4').exists():
        path=smooth/'aligned-review.mp4'
        videos['smooth-review']={'id':'smooth-review','label':'10-second slow rotation with enlarged target views — awaiting review','epoch':0,
            'path':path.relative_to(root).as_posix(),'modified':path.stat().st_mtime}
    yolo_paths=sorted((root/'working/yolo-synthetic-v001').glob('*/progress.json'))
    yolo_runs=[{**read_json(p), 'run_name':p.parent.name} for p in yolo_paths]
    yolo_runs.sort(key=lambda run:run.get('updated_unix',0))
    yolo_active=any(r and r.get('status') in ('starting','training','rendering','evaluating') for r in yolo_runs)
    for path in yolo_paths:latest_source=max(latest_source,path.stat().st_mtime)
    return {'generated_unix':time.time(),'source_modified_unix':latest_source,'project':root.name,'experiment':experiment.name,
            'status':'running' if yolo_active else (result['status'] if result else ('failed' if journals and journals[-1]['status']=='failed' else 'running')),
            'active':active,'stages':stages,'best':live_best,'policy':policy,'journal':journals,
            'videos':list(videos.values()),'result':result,
            'pose_experiment':read_json(root/'working/pose-experiment-v001/direct-pose-run01/progress.json'),
            'pose_comparison':pose_comparison,
            'yolo_experiments':yolo_runs,
            'synthetic_previews':[p.relative_to(root).as_posix() for p in sorted((root/'working/yolo-synthetic-v001').glob('*/synthetic-preview.png'))],
            'synthetic_progress':read_json(smooth/'progress.json') or read_json(aligned/'progress.json') or read_json(root/'working/yolo-synthetic-v001/blender-sequence/progress.json'),
            'yolo_comparison':read_json(root/'working/yolo-synthetic-v001/comparison.json'),
            'reference_note':'Errors measure agreement with automatic geometry references, not independent ground truth.'}


def media_path(root,value):
    path=(root/unquote(value)).resolve()
    if not path.is_relative_to(root.resolve()) or path.suffix.lower() not in ('.mp4','.png') or not path.is_file():
        raise ValueError('Unknown media file')
    return path


def make_server(root,experiment,port=0):
    root=root.resolve();experiment=experiment.resolve()
    if not experiment.is_relative_to(root):raise ValueError('Experiment must be inside the durable training project')
    page=Path(__file__).with_suffix('.html').read_bytes()
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def do_GET(self):
            route=urlsplit(self.path).path
            try:
                if route=='/':data=page;kind='text/html; charset=utf-8'
                elif route=='/api/state':data=json.dumps(build_state(root,experiment),allow_nan=False).encode();kind='application/json'
                elif route.startswith('/media/'):
                    self.send_media(media_path(root,route.removeprefix('/media/')));return
                else:self.send_error(404);return
                self.send_response(200);self.send_header('Content-Type',kind);self.send_header('Cache-Control','no-store')
                self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
            except (BrokenPipeError,ConnectionResetError):pass
            except ValueError as error:self.send_error(400,str(error))
            except Exception as error:self.send_error(500,f'{type(error).__name__}: {error}')
        def send_media(self,path):
            size=path.stat().st_size;start=0;end=size-1;status=200
            requested=self.headers.get('Range')
            if requested:
                match=re.fullmatch(r'bytes=(\d*)-(\d*)',requested)
                if not match or not any(match.groups()):self.send_error(416);return
                first,last=match.groups()
                if first:start=int(first);end=min(end,int(last)) if last else end
                else:start=max(0,size-int(last))
                if start>end or start>=size:self.send_error(416);return
                status=206
            self.send_response(status);self.send_header('Content-Type',mimetypes.guess_type(path.name)[0] or 'application/octet-stream')
            self.send_header('Accept-Ranges','bytes');self.send_header('Content-Length',str(end-start+1))
            if status==206:self.send_header('Content-Range',f'bytes {start}-{end}/{size}')
            self.end_headers()
            with path.open('rb') as stream:
                stream.seek(start);remaining=end-start+1
                while remaining:
                    chunk=stream.read(min(65536,remaining))
                    if not chunk:break
                    self.wfile.write(chunk);remaining-=len(chunk)
    return ThreadingHTTPServer(('127.0.0.1',port),Handler)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--project',type=Path,required=True);p.add_argument('--experiment',type=Path,required=True)
    p.add_argument('--port',type=int,default=0);a=p.parse_args();server=make_server(a.project,a.experiment,a.port)
    state={'url':f'http://127.0.0.1:{server.server_port}/','pid':os.getpid(),'started_unix':time.time(),'storage':'read-only filesystem'}
    atomic_json(a.experiment/'dashboard-server.json',state);print(json.dumps(state),flush=True)
    try:server.serve_forever()
    finally:server.server_close()
