import unittest
import numpy as np
from prepare_yolo_dataset import encode_label


class YoloDatasetTests(unittest.TestCase):
    def test_named_trainer_losses(self):
        from train_yolo_experiment import scalar_loss
        self.assertEqual(scalar_loss({'pose': np.array(2.), 'box': np.array(3.)}), 5.)

    def test_missing_points_and_non_square_image_roundtrip(self):
        points = np.array([[32., 40.], [120., 80.], [200., 160.]])
        valid = np.array([True, False, True])
        result = encode_label(points, valid, (640, 480))
        restored = result[5:].reshape(3, 3)
        np.testing.assert_allclose(restored[valid, :2] * [640, 480], points[valid])
        np.testing.assert_array_equal(restored[:, 2], [2, 0, 2])
        np.testing.assert_array_equal(restored[1], [0, 0, 0])
        center, extent = result[1:3] * [640, 480], result[3:5] * [640, 480]
        self.assertTrue(np.all(points >= center - extent / 2))
        self.assertTrue(np.all(points <= center + extent / 2))

    def test_bad_supervised_coordinates_fail(self):
        with self.assertRaises(ValueError):
            encode_label(np.array([[-3., 50.], [80., 80.]]), [True, True], (640, 480))


if __name__ == '__main__':
    unittest.main()
