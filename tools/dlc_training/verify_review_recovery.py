"""Exercise real process/browser loss without modifying actual review decisions."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from urllib.request import urlopen

from project_store import TrainingProject, atomic_json
from review_server import ReviewStore
from test_review_server import review_fixture


def wait_file(path, process):
    for _ in range(300):
        if path.exists():
            return json.loads(path.read_text())
        if process.poll() is not None:
            raise RuntimeError(f'Process exited {process.returncode}: {path}')
        time.sleep(.1)
    raise TimeoutError(path)


def main(output, node, playwright):
    output.mkdir(parents=True, exist_ok=False)
    project = review_fixture(output / 'fixture-project')
    source = Path(__file__).parent
    fresh = output / 'fresh-source'
    fresh.mkdir()
    # No source-checkout state, cache, venv or artifacts are copied.
    for name in ['project_store.py', 'review_server.py']:
        shutil.copyfile(source / name, fresh / name)
    processes = []
    def launch(folder, project_root, name):
        ready = output / f'{name}.json'
        process = subprocess.Popen([sys.executable, '-B', str(folder/'review_server.py'),
                                    '--project', str(project_root), '--ready-file', str(ready)],
                                   stdout=subprocess.DEVNULL)
        processes.append(process)
        return process, wait_file(ready, process)['url']

    browser_script = output / 'browser-check.cjs'
    browser_script.write_text('''const { chromium } = require(process.argv[2]);
(async()=>{const browser=await chromium.launch({channel:'msedge',headless:true});try{
const context=await browser.newContext(); const page=await context.newPage();
await page.goto(process.argv[3]);await page.waitForFunction(()=>document.querySelector('#status').textContent.includes('Loaded disk revision'));
if(process.argv[4]==='save'){await page.click('#reject');await page.waitForFunction(()=>document.querySelector('#status').textContent.includes('Saved to disk · revision 1'));await page.click('#finish');await page.waitForFunction(()=>document.querySelector('#status').textContent.includes('Saved to disk · revision 2'));}
else {await page.waitForFunction(()=>document.querySelector('#caption').textContent.includes('reject')&&document.querySelector('#status').textContent.includes('review finished'));}
const state=await page.evaluate(async()=>({disk:await(await fetch('/api/state')).json(),local:localStorage.length,session:sessionStorage.length}));
if(state.local!==0||state.session!==0)throw Error('Browser storage unexpectedly populated');
await page.screenshot({path:process.argv[5]});console.log(JSON.stringify(state));
await context.close();}finally{await browser.close();}})().catch(e=>{console.error(e);process.exit(1)});''', encoding='utf8')
    try:
        first, address = launch(source, project.root, 'first-server')
        result = subprocess.run([str(node), str(browser_script), str(playwright), address, 'save', str(output/'saved-review.png')], capture_output=True, text=True, check=True)
        first.terminate(); first.wait(timeout=15)
        # Kill after a fully flushed temporary write but before atomic replacement.
        pending_ready = output / 'pending-ready.json'
        worker = output / 'interrupted-write.py'
        worker.write_text('''import sys,time
from pathlib import Path
sys.path.insert(0,sys.argv[1])
import project_store
from review_server import ReviewStore
def interrupted(source,target):
 Path(sys.argv[3]).write_text('{}')
 time.sleep(120)
project_store.os.replace=interrupted
ReviewStore(Path(sys.argv[2]),'automatic-geometry-v001',['camera-1']).update(2,'camera-1','accept')
''')
        writer = subprocess.Popen([sys.executable, '-B', str(worker), str(source), str(project.root), str(pending_ready)])
        processes.append(writer)
        wait_file(pending_ready, writer)
        writer.terminate(); writer.wait(timeout=15)
        state = ReviewStore(project.root, 'automatic-geometry-v001', ['camera-1']).read()
        assert state['revision'] == 2 and state['decisions']['camera-1'] == 'reject' and state['finished']
        backup = project.backup(output / 'backup')
        restored = TrainingProject.restore(backup, output / 'restored-project')
        second, address = launch(fresh, restored.root, 'fresh-server')
        reopened = subprocess.run([str(node), str(browser_script), str(playwright), address, 'reload', str(output/'reopened-review.png')], capture_output=True, text=True, check=True)
        atomic_json(output/'recovery-report.json', {'status':'passed', 'browser_close_reopen':True,
                    'server_terminated_restarted':True, 'killed_before_atomic_replace':True,
                    'backup_restored':True, 'independent_source_copy':True,
                    'browser_storage_entries':0, 'saved_state':state,
                    'first_browser':json.loads(result.stdout), 'reopened_browser':json.loads(reopened.stdout)})
        print((output/'recovery-report.json').read_text())
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate(); process.wait(timeout=15)


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--node',type=Path,required=True)
    parser.add_argument('--playwright',type=Path,required=True)
    args=parser.parse_args();main(args.output,args.node,args.playwright)
