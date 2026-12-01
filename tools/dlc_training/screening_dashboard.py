"""Explicit run registry for the six-run screening experiment; no historical globbing."""
import argparse
import json
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import time
from project_store import atomic_json

RUNS={'YOLO26n':'screening-raw-yolo','DLC ResNet50':'screening-raw-dlc-v2'}


def state(experiment):
    runs=[]
    for model,name in RUNS.items():
        p=json.loads((experiment/name/'progress.json').read_text())
        h=p['history'];measured=[r for r in h if r.get('metrics')]
        best=min(measured,key=lambda r:r['metrics']['unfiltered']['mean_pixels']) if measured else None
        milestones={}
        for minutes in (5,15,20,30):
            eligible=[r for r in measured if r['elapsed_seconds']<=minutes*60]
            if eligible and p['elapsed_seconds']>=minutes*60:
                selected=min(eligible,key=lambda r:r['metrics']['unfiltered']['mean_pixels'])
                milestones[str(minutes)]={'error':selected['metrics']['unfiltered']['mean_pixels'],
                    'epoch':selected['epoch'],'observed_minutes':selected['elapsed_seconds']/60}
            else:milestones[str(minutes)]=None
        runs.append({'model':model,'run_id':name,'status':p['status'],'seconds':p['elapsed_seconds'],
            'epochs':p['epoch'],'stop_reason':p['stop_reason'],'best':best,
            'first_evaluation':measured[0] if measured else None,'last_evaluation':measured[-1] if measured else None,
            'first_loss':h[0]['training_loss'],'last_loss':h[-1]['training_loss'],'history':h,'milestones':milestones})
    failed=json.loads((experiment/'screening-raw-dlc/progress.json').read_text())
    return {'updated':time.time(),'title':'Benchy · six-run screening','runs':runs,
        'training_images':157,'validation_images':12,'validation_points':227,
        'initialization':'Fresh Benchy runs from standard pretrained weights; no earlier Benchy checkpoint',
        'failed_attempt':{'run_id':'screening-raw-dlc','seconds':failed['elapsed_seconds'],
            'reason':'Checkpoint filename collision at epoch 40; fixed and restarted from scratch; excluded from results'},
        'pending_reason':'Composited recordings rejected. New complete Blender scenes awaiting generation and review.',
        'reference_note':'Errors measure agreement with automatic geometry labels on 12 previously inspected validation images, not independent ground truth.',
        'cost_note':'Local GPU wall-clock time is recorded. Monetary cost and integrated energy were not measured.'}


def main(experiment, output, port):
    output.mkdir(parents=True,exist_ok=True)
    page=Path(__file__).with_suffix('.html').read_bytes()
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path=='/api/state':
                data=state(experiment);atomic_json(output/'latest-results.json',data)
                body=json.dumps(data).encode();kind='application/json'
            elif self.path in ('/','/index.html'):
                body=page;kind='text/html; charset=utf-8'
            else:self.send_error(404);return
            self.send_response(200);self.send_header('Content-Type',kind);self.send_header('Cache-Control','no-store')
            self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
        def log_message(self,*args):pass
    server=ThreadingHTTPServer(('127.0.0.1',port),Handler)
    import os
    atomic_json(output/'server.json',{'pid':os.getpid(),'url':f'http://127.0.0.1:{server.server_port}/','run_registry':RUNS})
    server.serve_forever()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--experiment',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--port',type=int,default=54518)
    a=p.parse_args();main(a.experiment,a.output,a.port)
