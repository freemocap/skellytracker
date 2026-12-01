import tempfile
import unittest
from pathlib import Path
from train_screening_dlc import managed_checkpoint


class ManagedCheckpointTests(unittest.TestCase):
    def test_best_checkpoint_is_reused_without_duplicate(self):
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory);best=folder/'snapshot-best-020.pt';best.write_bytes(b'checkpoint')
            self.assertEqual(managed_checkpoint(folder,20),best)
            self.assertFalse((folder/'snapshot-020.pt').exists())

    def test_regular_checkpoint_is_reused(self):
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory);regular=folder/'snapshot-020.pt';regular.write_bytes(b'checkpoint')
            self.assertEqual(managed_checkpoint(folder,20),regular)

    def test_ambiguous_checkpoint_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory)
            for name in ('snapshot-020.pt','snapshot-best-020.pt'):(folder/name).write_bytes(b'checkpoint')
            with self.assertRaises(ValueError):managed_checkpoint(folder,20)
