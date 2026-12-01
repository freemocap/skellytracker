import unittest
import numpy as np
from merge_bootstrap_labels import select_images, apply_audit


class MergeTests(unittest.TestCase):
    def test_selection_balances_groups_and_preserves_event_diversity(self):
        rows=[dict(id=f'{g}-{f}-{c}',candidate_group=g,frame_index=f,camera_id=str(c),view_iou=.8-c*.01)
              for g in ['reliable','failure'] for f in range(9) for c in range(4)]
        result=select_images(rows,40)
        self.assertEqual(len(result),40)
        self.assertEqual(sum(r['candidate_group']=='reliable' for r in result),20)
        self.assertEqual(len({(r['candidate_group'],r['frame_index']) for r in result}),18)
        self.assertEqual(result,select_images(rows[::-1],40))

    def test_audit_cannot_change_evaluation_or_add_points(self):
        labels={'label_valid':np.array([[True,True],[True,False]])}
        rows=[{'split':'development'},{'split':'training'}]
        changed=labels['label_valid'].copy();changed[1,0]=False
        updated=apply_audit(labels,changed,rows)
        self.assertTrue(labels['label_valid'][1,0]);self.assertFalse(updated['label_valid'][1,0])
        changed[0,0]=False
        with self.assertRaises(AssertionError):apply_audit(labels,changed,rows)
        changed=labels['label_valid'].copy();changed[1,1]=True
        with self.assertRaises(ValueError):apply_audit(labels,changed,rows)


if __name__=='__main__':unittest.main()
