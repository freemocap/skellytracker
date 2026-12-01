"""Optional image acceptance review; all authoritative state lives on disk."""
import argparse
import json
import secrets
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import cv2
import numpy as np
from project_store import TrainingProject, atomic_json, file_digest, project_lock, relative_path


class ReviewConflict(ValueError):
    pass


class ReviewStore:
    def __init__(self, project, dataset, item_ids):
        self.project = TrainingProject(project)
        if len(relative_path(dataset).parts) != 1:
            raise ValueError('Invalid dataset version')
        self.item_ids = set(item_ids)
        folder = self.project.root / 'reviews' / dataset
        folder.mkdir(parents=True, exist_ok=True)
        self.path = folder / 'decisions.json'
        with project_lock(self.project.root):
            if not self.path.exists():
                atomic_json(self.path, {'schema_version': 1, 'dataset': dataset,
                                       'revision': 0, 'finished': False, 'decisions': {}})
        state = self.read()
        if state['dataset'] != dataset or not set(state['decisions']) <= self.item_ids:
            raise ValueError('Review does not match dataset')

    def read(self):
        return json.loads(self.path.read_text(encoding='utf8'))

    def update(self, expected_revision, item_id=None, decision=None, finish=False):
        if type(expected_revision) is not int:
            raise ValueError('Integer revision required')
        if not finish and (item_id not in self.item_ids or decision not in ('accept', 'reject', 'unset')):
            raise ValueError('Unknown image or decision')
        with project_lock(self.project.root):
            state = self.read()
            if expected_revision != state['revision']:
                raise ReviewConflict('Review changed; reload before saving')
            if finish:
                state['finished'] = True
            else:
                if decision == 'unset':
                    state['decisions'].pop(item_id, None)
                else:
                    state['decisions'][item_id] = decision
                state['finished'] = False
            state['revision'] += 1
            atomic_json(self.path, state)
            return state


PAGE = '''<!doctype html><html><meta charset="utf-8"><title>Benchy review</title>
<style>body{background:#181a20;color:#eee;font:16px system-ui;max-width:1100px;margin:24px auto}button{padding:10px;margin:5px;background:#333b49;color:white;border:1px solid #778;border-radius:5px}img{max-width:100%;max-height:70vh}#status{white-space:pre-wrap}</style>
<h1>Optional geometry-label review</h1><p>Green points are proposed labels. Accept or reject images; no point annotation. Decisions save to disk immediately. Unreviewed images retain automatic eligibility.</p>
<div><button id="previous">Previous</button><button id="next">Next</button><button id="accept">Accept</button><button id="reject">Reject</button><button id="unset">Clear decision</button><button id="finish">Finish review</button></div>
<p id="caption"></p><img id="image"><p id="status" role="status"></p>
<script>const token=__TOKEN__;let state,items,index=0;
const status=document.querySelector('#status');
async function load(){const r=await fetch('/api/state');if(!r.ok)throw Error(await r.text());const v=await r.json();state=v.review;items=v.items;draw();}
function draw(){const item=items[index];document.querySelector('#caption').textContent=`${index+1}/${items.length} · ${item.id} · ${item.split} · ${item.valid_points} proposed points · ${state.decisions[item.id]||'unreviewed'}`;document.querySelector('#image').src='/image/'+encodeURIComponent(item.id);status.textContent=`Loaded disk revision ${state.revision}${state.finished?' · review finished':''}`;}
async function save(decision){const payload={revision:state.revision};if(decision!=='finish')Object.assign(payload,{item_id:items[index].id,decision});try{const r=await fetch('/api/'+(decision==='finish'?'finish':'decision'),{method:'POST',headers:{'Content-Type':'application/json','X-Review-Token':token},body:JSON.stringify(payload)});if(!r.ok)throw Error(await r.text());state=await r.json();draw();status.textContent=`Saved to disk · revision ${state.revision}${state.finished?' · review finished':''}`;}catch(e){status.textContent='NOT SAVED: '+e.message;}}
document.querySelector('#previous').onclick=()=>{index=Math.max(0,index-1);draw()};document.querySelector('#next').onclick=()=>{index=Math.min(items.length-1,index+1);draw()};for(const action of ['accept','reject','unset','finish'])document.getElementById(action).onclick=()=>save(action);load().catch(e=>status.textContent=e.message);
</script></html>'''


def make_server(project_root, dataset='automatic-geometry-v001', port=0):
    project = TrainingProject(project_root)
    project.verify('datasets', dataset)
    project.verify('datasets', 'registered-baseline-v001')
    folder = project.root / 'datasets' / dataset
    with np.load(folder / 'labels.npz', allow_pickle=False) as archive:
        labels = {name: archive[name] for name in archive.files}
    split = json.loads((folder / 'split-policy.json').read_text())
    items = []
    for ci, camera in enumerate(labels['camera_ids']):
        for fi, frame in enumerate(labels['frame_indices']):
            group = next(k.removesuffix('_frames') for k, v in split.items() if k.endswith('_frames') and int(frame) in v)
            items.append({'id': f'{camera}-{frame}', 'split': group,
                          'valid_points': int(labels['label_valid'][ci, fi].sum()),
                          'camera_index': ci, 'frame_index': fi})
    lookup = {item['id']: item for item in items}
    store = ReviewStore(project_root, dataset, lookup)
    token = secrets.token_urlsafe(32)

    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, value, kind='application/json'):
            body = json.dumps(value).encode() if kind == 'application/json' else value
            self.send_response(status)
            self.send_header('Content-Type', kind)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = urlparse(self.path).path
            if path == '/':
                return self.reply(200, PAGE.replace('__TOKEN__', json.dumps(token)).encode(), 'text/html; charset=utf-8')
            if path == '/api/state':
                return self.reply(200, {'review': store.read(), 'items': items})
            if path.startswith('/image/') and path[7:] in lookup:
                item = lookup[path[7:]]
                image = cv2.imread(str(project.root / 'datasets/registered-baseline-v001' / (item['id'] + '.png')))
                ci, fi = item['camera_index'], item['frame_index']
                points = labels['keypoint_xy'][ci, fi][labels['label_valid'][ci, fi]]
                for point in np.rint(points).astype(int):
                    cv2.circle(image, tuple(point), 3, (0, 255, 0), -1)
                ok, encoded = cv2.imencode('.jpg', image)
                if not ok:
                    return self.reply(500, {'error': 'Image encoding failed'})
                return self.reply(200, encoded.tobytes(), 'image/jpeg')
            self.reply(404, {'error': 'Not found'})

        def do_POST(self):
            if self.headers.get('X-Review-Token') != token:
                return self.reply(403, {'error': 'Invalid review token'})
            origin = self.headers.get('Origin')
            if origin and origin != f'http://127.0.0.1:{self.server.server_port}':
                return self.reply(403, {'error': 'Invalid origin'})
            try:
                size = int(self.headers.get('Content-Length', '0'))
                if not 0 < size <= 4096:
                    raise ValueError('Invalid request size')
                data = json.loads(self.rfile.read(size))
                if self.path == '/api/decision':
                    state = store.update(data['revision'], data['item_id'], data['decision'])
                elif self.path == '/api/finish':
                    state = store.update(data['revision'], finish=True)
                else:
                    return self.reply(404, {'error': 'Not found'})
                self.reply(200, state)
            except ReviewConflict as exc:
                self.reply(409, {'error': str(exc)})
            except (ValueError, KeyError, TypeError) as exc:
                self.reply(400, {'error': str(exc)})
            except OSError:
                self.reply(500, {'error': 'Decision not saved to disk'})

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(('127.0.0.1', port), Handler)
    server.review_store = store
    return server


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--dataset', default='automatic-geometry-v001')
    parser.add_argument('--port', type=int, default=0)
    parser.add_argument('--ready-file', type=Path)
    args = parser.parse_args()
    server = make_server(args.project, args.dataset, args.port)
    address = f'http://127.0.0.1:{server.server_port}'
    if args.ready_file:
        atomic_json(args.ready_file, {'url': address})
    print(address, flush=True)
    try:
        server.serve_forever()
    finally:
        server.server_close()
