import unittest
from evaluate_bootstrap_round import promote_model


class SelectionTests(unittest.TestCase):
    def test_requires_improvement_margin_and_complete_predictions(self):
        result={'missing_predictions':0,'unfiltered':{'count':227,'mean_pixels':6.22},'valid_reference_count':227}
        self.assertFalse(promote_model(result,6.245,.05))
        result['unfiltered']['mean_pixels']=6.1
        self.assertTrue(promote_model(result,6.245,.05))
        result['missing_predictions']=1
        with self.assertRaises(ValueError):promote_model(result,6.245,.05)
    def test_nan_cannot_win(self):
        result={'missing_predictions':0,'unfiltered':{'count':227,'mean_pixels':float('nan')},'valid_reference_count':227}
        with self.assertRaises(ValueError):promote_model(result,6.245,.05)


if __name__=='__main__':unittest.main()
