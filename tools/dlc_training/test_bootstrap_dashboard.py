import json
from pathlib import Path
import tempfile
import threading
import unittest
from urllib.request import Request,urlopen
from urllib.error import HTTPError
from bootstrap_dashboard import build_state,make_server,media_path
from project_store import atomic_json


class DashboardTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name);self.exp=self.root/'experiment';self.exp.mkdir()
        self.run=self.root/'initial';self.run.mkdir();inputs=self.root/'inputs';inputs.mkdir()
        atomic_json(inputs/'input-manifest.json',{'images':[{'split':'training','valid_points':9},{'split':'development','valid_points':12}]})
        atomic_json(self.run/'run-plan.json',{'inputs':str(inputs)})
        atomic_json(self.root/'baseline.json',{'by_epoch':{'120':{'unfiltered':{'mean_pixels':6.2}}}})
        atomic_json(self.exp/'controller-config.json',{'starting_run':str(self.run),'starting_evaluation':str(self.root/'baseline.json')})
        self.csv=self.run/'project/dlc-models-pytorch/model/train/learning_stats.csv';self.csv.parent.mkdir(parents=True)
        self.csv.write_text('step,losses/train.total_loss\n120,0.1\n')
    def tearDown(self):self.tmp.cleanup()
    def test_state_reads_new_disk_rows_without_browser_state(self):
        a=build_state(self.root,self.exp);self.csv.write_text('step,losses/train.total_loss\n120,0.1\n121,0.09\n')
        b=build_state(self.root,self.exp)
        self.assertEqual(len(a['stages'][0]['curve']),1);self.assertEqual(len(b['stages'][0]['curve']),2)
        self.assertEqual(b['stages'][0]['dataset']['training_points'],9)
        self.assertEqual(b['stages'][0]['training'],{})
    def test_media_cannot_escape_project_or_expose_other_file_types(self):
        (self.root/'secret.json').write_text('{}')
        for name in ['../outside.mp4','secret.json']:
            with self.assertRaises(ValueError):media_path(self.root,name)
    def test_new_training_run_overrides_old_completion_and_sorts_by_update(self):
        atomic_json(self.exp/'experiment-result.json',{'status':'completed'})
        folder=self.root/'working/yolo-synthetic-v001'
        (folder/'real-run02').mkdir(parents=True)
        (folder/'mixed-run01').mkdir()
        atomic_json(folder/'real-run02/progress.json',{'status':'completed','updated_unix':10})
        atomic_json(folder/'mixed-run01/progress.json',{'status':'training','updated_unix':20})
        state=build_state(self.root,self.exp)
        self.assertEqual(state['status'],'running')
        self.assertEqual(state['yolo_experiments'][-1]['run_name'],'mixed-run01')
    def test_http_state_and_video_range(self):
        (self.root/'clip.mp4').write_bytes(b'0123456789')
        server=make_server(self.root,self.exp);thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        try:
            url=f'http://127.0.0.1:{server.server_port}'
            with urlopen(url+'/api/state') as r:self.assertEqual(json.load(r)['best']['error'],6.2)
            with urlopen(Request(url+'/media/clip.mp4',headers={'Range':'bytes=2-5'})) as r:
                self.assertEqual(r.status,206);self.assertEqual(r.read(),b'2345');self.assertEqual(r.headers['Content-Range'],'bytes 2-5/10')
            with self.assertRaises(HTTPError):urlopen(url+'/media/%2e%2e/outside.mp4')
        finally:server.shutdown();server.server_close();thread.join()


if __name__=='__main__':unittest.main()
