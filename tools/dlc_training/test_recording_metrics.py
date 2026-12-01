import unittest
import numpy as np
from evaluate_recording import error_summary


class MetricTests(unittest.TestCase):
    def test_native_pixels_and_filtered_counts(self):
        target=np.zeros((2,2,2))
        predicted=np.array([[[3,4,.9],[3,4,.1]],[[6,8,.9],[0,0,.9]]],float)
        valid=np.array([[True,True],[True,False]])
        result,errors,retained=error_summary(predicted,target,valid,np.array([.5,1.]))
        self.assertEqual(result['unfiltered']['count'],3)
        self.assertEqual(result['unfiltered']['mean_pixels'],10)
        self.assertEqual(result['confidence_filtered']['count'],2)
        self.assertEqual(result['confidence_filtered']['mean_pixels'],10)

    def test_missing_predictions_not_silently_zero(self):
        prediction=np.array([[[np.nan,1,.9],[1,2,.2]]])
        result,_,_=error_summary(prediction,np.zeros((1,2,2)),np.ones((1,2),bool),np.ones(1))
        self.assertEqual(result['missing_predictions'],1)
        self.assertEqual(result['confidence_filtered']['count'],0)
        self.assertIsNone(result['confidence_filtered']['mean_pixels'])


if __name__=='__main__':unittest.main()
