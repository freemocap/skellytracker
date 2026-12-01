import json
import tempfile
import unittest
import threading
import re
from urllib.request import Request, urlopen
from urllib.error import HTTPError
from pathlib import Path
from unittest.mock import patch

import numpy as np
import cv2
from project_store import TrainingProject, atomic_json
from review_server import ReviewStore, ReviewConflict, PAGE, make_server


def review_fixture(root):
    project = TrainingProject(root)
    source = root / 'fixture-source'
    source.mkdir()
    np.savez(source / 'labels.npz', camera_ids=['camera'], frame_indices=[1],
             keypoint_xy=np.array([[[[20., 25.]]]]), label_valid=np.ones((1, 1, 1), bool))
    atomic_json(source / 'split-policy.json', {'training_frames': [1]})
    cv2.imwrite(str(source / 'camera-1.png'), np.full((50, 50, 3), 150, np.uint8))
    project.publish('datasets', 'automatic-geometry-v001',
                    {f.name: f for f in source.glob('*.json')} | {'labels.npz': source / 'labels.npz'}, {})
    project.publish('datasets', 'registered-baseline-v001', {'camera-1.png': source / 'camera-1.png'}, {})
    return project


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name) / 'project'
        self.store = ReviewStore(self.root, 'geometry-v1', ['camera-1', 'camera-2'])

    def tearDown(self):
        self.temp.cleanup()

    def test_reload_and_finish(self):
        self.store.update(0, 'camera-1', 'reject')
        again = ReviewStore(self.root, 'geometry-v1', ['camera-1', 'camera-2'])
        self.assertEqual(again.read()['decisions'], {'camera-1': 'reject'})
        again.update(1, finish=True)
        self.assertTrue(self.store.read()['finished'])
        self.store.update(2, 'camera-1', 'unset')
        self.assertFalse(again.read()['finished'])
        self.assertEqual(again.read()['decisions'], {})

    def test_conflict_and_bad_input_preserve_state(self):
        self.store.update(0, 'camera-1', 'accept')
        previous = self.store.path.read_bytes()
        with self.assertRaises(ReviewConflict):
            self.store.update(0, 'camera-1', 'reject')
        for item, decision in [('../escape', 'accept'), ('camera-1', 'invent')]:
            with self.assertRaises(ValueError):
                self.store.update(1, item, decision)
        self.assertEqual(previous, self.store.path.read_bytes())

    def test_failed_disk_write_preserves_previous(self):
        self.store.update(0, 'camera-1', 'accept')
        previous = self.store.path.read_bytes()
        with patch('project_store.os.replace', side_effect=OSError('interrupted')):
            with self.assertRaises(OSError):
                self.store.update(1, 'camera-1', 'reject')
        self.assertEqual(previous, self.store.path.read_bytes())

    def test_no_browser_storage(self):
        for name in ['localStorage', 'sessionStorage', 'indexedDB', 'document.cookie']:
            self.assertNotIn(name, PAGE)

    def test_http_save_image_and_conflict(self):
        review_fixture(self.root / 'http')
        server = make_server(self.root / 'http')
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        url = f'http://127.0.0.1:{server.server_port}'
        try:
            page = urlopen(url).read().decode()
            token = json.loads(re.search(r'const token=("[^"]+")', page)[1])
            def post(path, data, token_value=token):
                return urlopen(Request(url + path, json.dumps(data).encode(),
                                      {'X-Review-Token': token_value, 'Content-Type': 'application/json'}))
            saved = json.load(post('/api/decision', {'revision': 0, 'item_id': 'camera-1', 'decision': 'reject'}))
            self.assertEqual(saved['revision'], 1)
            self.assertEqual(json.load(urlopen(url+'/api/state'))['review']['decisions'], {'camera-1': 'reject'})
            self.assertGreater(len(urlopen(url+'/image/camera-1').read()), 100)
            with self.assertRaises(HTTPError) as error:
                post('/api/finish', {'revision': 0})
            self.assertEqual(error.exception.code, 409)
            with self.assertRaises(HTTPError) as error:
                post('/api/finish', {'revision': 1}, 'wrong')
            self.assertEqual(error.exception.code, 403)
            self.assertTrue(json.load(post('/api/finish', {'revision': 1}))['finished'])
        finally:
            server.shutdown()
            server.server_close()
            thread.join()


if __name__ == '__main__':
    unittest.main()
