import unittest
import numpy as np
from mine_bootstrap_frames import diverse_selection


class MiningTests(unittest.TestCase):
    def test_selection_is_reproducible_diverse_and_available_only(self):
        scores=np.linspace(0,1,30);features=np.random.default_rng(2).integers(0,256,(30,32),dtype=np.uint8)
        frames=np.arange(180,420,8);available=list(range(4,30))
        a=diverse_selection(scores,features,frames,available,18,7)
        self.assertEqual(a,diverse_selection(scores,features,frames,available,18,7))
        self.assertEqual(len(a),18);self.assertEqual(len({r['frame_index'] for r in a}),18)
        self.assertTrue(all(r['pool_index'] in available for r in a))
        self.assertEqual(sum(r['candidate_group']=='failure' for r in a),9)

    def test_exhausted_pool_returns_no_candidates(self):
        self.assertEqual(diverse_selection(np.ones(2),np.ones((2,3)),np.array([180,188]),[],18,7),[])


if __name__=='__main__':unittest.main()
