"""Regression test for paired teacher inference, without training or a GPU."""
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src/hdtm'))
from hist_loss import bin_centers
from train_teacher_hist import predict_unlabeled


class TeacherInferenceTest(unittest.TestCase):
    def test_probabilities_and_values_share_one_forward_per_batch(self):
        class StatefulModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.calls = 0

            def forward(self, input_ids):
                self.calls += 1
                centers = input_ids.float()[:, None, None] + torch.arange(3)[None, :, None]
                return -((torch.arange(20)[None, None, :] - centers - self.calls) / 4) ** 2

        def tokenizer(texts, **options):
            return {'input_ids': torch.tensor([int(text) for text in texts])}

        model = StatefulModel()
        values, probs = predict_unlabeled(model, ['1', '3', '5', '7', '9'],
                                          tokenizer, torch.device('cpu'), bs=2)
        self.assertEqual(model.calls, 3)
        self.assertFalse(model.training)
        self.assertEqual(probs.shape, (5, 3, 20))
        self.assertEqual(values.dtype, np.float32)
        np.testing.assert_allclose(probs.sum(-1), 1, rtol=0, atol=2e-7)
        np.testing.assert_array_equal(values, (torch.from_numpy(probs) * bin_centers()).sum(-1).numpy())
        self.assertTrue((np.diff(values, axis=0) > 0).all())


if __name__ == '__main__':
    unittest.main()
