"""Recovery contract tests use temporary directories outside the source tree."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from project_store import TrainingProject, atomic_json, inventory


class ProjectStoreTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='durable-training-')
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.source = self.root / 'source.bin'
        self.source.write_bytes(b'known dataset bytes')
        self.project = TrainingProject(self.root / 'project')

    def publish(self):
        return self.project.publish('datasets', 'v001', {'tensors/labels.bin': self.source}, {'source': 'test fixture'})

    def test_version_is_immutable_and_detects_corruption(self):
        output = self.publish()
        with self.assertRaises(FileExistsError):
            self.publish()
        (output / 'tensors/labels.bin').write_bytes(b'corrupt')
        with self.assertRaisesRegex(ValueError, 'integrity'):
            self.project.verify('datasets', 'v001')

    def test_backup_restores_identical_bytes_in_different_directory(self):
        self.publish()
        backup = self.project.backup(self.root / 'backup')
        restored = TrainingProject.restore(backup, self.root / 'restored')
        self.assertEqual(inventory(restored.root), inventory(self.project.root))
        restored.verify('datasets', 'v001')

    def test_corrupt_backup_refuses_restore(self):
        self.publish()
        backup = self.project.backup(self.root / 'backup')
        (backup / 'datasets/v001/tensors/labels.bin').write_bytes(b'bad')
        with self.assertRaisesRegex(ValueError, 'integrity'):
            TrainingProject.restore(backup, self.root / 'restored')
        self.assertFalse((self.root / 'restored').exists())

    def test_failed_atomic_write_preserves_previous_document(self):
        path = self.root / 'review.json'
        atomic_json(path, {'revision': 1})
        with patch('project_store.os.replace', side_effect=OSError('interrupted')):
            with self.assertRaises(OSError):
                atomic_json(path, {'revision': 2})
        self.assertEqual(json.loads(path.read_text()), {'revision': 1})

    def test_failed_publication_does_not_publish_partial_version(self):
        with patch('project_store.shutil.copyfile', side_effect=OSError('disk full')):
            with self.assertRaises(OSError):
                self.publish()
        self.assertFalse((self.project.root / 'datasets/v001').exists())
        self.assertEqual(list((self.project.root / '.staging').iterdir()), [])

    def test_paths_cannot_escape_project(self):
        for name in ['../escape', '/escape', 'C:/escape', 'a\\escape']:
            with self.assertRaises(ValueError):
                self.project.publish('datasets', 'bad', {name: self.source}, {})

    def test_reject_checkout_storage(self):
        checkout = self.root / 'checkout'
        checkout.mkdir()
        (checkout / '.git').write_text('gitdir: somewhere')
        with self.assertRaises(ValueError):
            TrainingProject(checkout / 'training')


if __name__ == '__main__':
    unittest.main()
