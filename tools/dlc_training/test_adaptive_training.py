import unittest
from train_adaptive_round import PlateauMonitor


class PlateauTests(unittest.TestCase):
    def test_small_improvements_accumulate_against_anchor(self):
        m=PlateauMonitor(360,3.5)
        self.assertFalse(m.update(380,3.48)['meaningful_improvement'])
        self.assertFalse(m.update(400,3.46)['stop'])
        r=m.update(420,3.44)
        self.assertTrue(r['meaningful_improvement']);self.assertFalse(r['stop'])
    def test_stop_keeps_best_instead_of_last(self):
        m=PlateauMonitor(360,3.5)
        m.update(380,3.48);m.update(400,3.49);r=m.update(420,3.52)
        self.assertTrue(r['stop']);self.assertEqual(r['best_epoch'],380)
    def test_meaningful_improvement_restarts_patience(self):
        m=PlateauMonitor(360,3.5)
        self.assertTrue(m.update(380,3.4)['meaningful_improvement'])
        self.assertFalse(m.update(420,3.39)['stop'])
        self.assertTrue(m.update(440,3.4)['stop'])
    def test_nonfinite_validation_stops_with_error(self):
        with self.assertRaises(ValueError):PlateauMonitor(360,3.5).update(380,float('nan'))
    def test_new_dataset_learning_is_separate_from_parent_promotion(self):
        m=PlateauMonitor(580,2.7136,establish_training_anchor=True)
        self.assertTrue(m.update(600,2.985)['training_anchor_established'])
        self.assertFalse(m.update(620,2.999)['stop'])
        result=m.update(640,2.873)
        self.assertTrue(result['meaningful_improvement']);self.assertFalse(result['stop'])
        self.assertEqual(result['best_epoch'],580)
        self.assertEqual(result['patience_anchor_epoch'],640)
    def test_training_plateau_still_stops_without_beating_parent(self):
        m=PlateauMonitor(580,2.7,establish_training_anchor=True)
        m.update(600,3.0);m.update(620,2.99);m.update(640,3.01)
        result=m.update(660,2.98)
        self.assertTrue(result['stop']);self.assertEqual(result['best_epoch'],580)


if __name__=='__main__':unittest.main()
