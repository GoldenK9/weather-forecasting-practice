"""Regression checks for forecasting correctness and public-repo reproducibility."""
import math
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from Config import Config
from clean_data import Preprocessing
from data_loader import WeatherDataset
from layers import ProbSparseAttention, SinusoidalPositionEmbedding
from model import Model
from run import write_synthetic_weather
from utils import EarlyStopping, get_lr


def small_config():
    config = Config()
    config.device = 'cpu'
    config.embd, config.n_head = 16, 2
    config.enc_len, config.seq_len, config.pred_len = 16, 8, 4
    return config


class ForecastingRegressions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_attention_trains_queries_and_keys(self):
        torch.manual_seed(42)
        attention = ProbSparseAttention(small_config(), 'enc_input')
        attention(torch.randn(2, 16, 16)).square().sum().backward()
        self.assertGreater(attention.attn_weight.weight.grad[:32].abs().sum().item(), 0)

    def test_masked_attention_selected_queries_ignore_future_values(self):
        config = small_config()
        layer = ProbSparseAttention(config, 'dec', mask=True)
        # Select all queries so selection itself cannot change between inputs.
        layer.key_fact = 100
        layer.eval()
        original = torch.randn(1, 12, 16)
        changed = original.clone()
        changed[:, 6:] += 100
        torch.testing.assert_close(layer(original)[:, :6], layer(changed)[:, :6])

    def test_position_embedding_uses_actual_batch_and_frequency(self):
        layer = SinusoidalPositionEmbedding(small_config())
        positions = layer(torch.zeros(1, 16, 20))
        self.assertEqual(tuple(positions.shape), (1, 16, 16))
        self.assertAlmostEqual(positions[0, 1, 2].item(), math.sin(10000 ** (-2 / 16)), places=6)

    def test_single_sample_and_partial_batch_shapes(self):
        config = small_config()
        model = Model(config).eval()
        for batch in (1, 3):
            enc, dec = torch.zeros(batch, 16, 25), torch.zeros(batch, 12, 6)
            enc[:, :, :2], dec[:, :, :2] = 1, 1
            with torch.inference_mode():
                result = model(enc, dec)
            self.assertEqual(tuple(result.shape), (batch, 12, 1))
            self.assertTrue(torch.isfinite(result).all())

    def test_dataset_keeps_last_strided_window_and_masks_targets(self):
        config = small_config()
        config.sliding_window_stride = 4
        values = np.ones((26, 25))
        labels = np.ones((26, 6))
        dataset = WeatherDataset(config, values, labels)
        self.assertEqual(len(dataset), 2)
        _, decoder, target = dataset[1]
        self.assertTrue(decoder[-4:, -1].eq(0).all())
        self.assertTrue(target[:, -1].eq(1).all())
        self.assertTrue(np.all(labels == 1))
        with self.assertRaises(IndexError):
            dataset[2]

    def test_short_split_has_clear_error(self):
        with self.assertRaisesRegex(ValueError, 'at least 20 rows'):
            WeatherDataset(small_config(), np.zeros((19, 25)), np.zeros((19, 6)))

    def test_first_epoch_is_saved_and_early_stopping_tracks_best(self):
        stopper = EarlyStopping(2, 0)
        self.assertTrue(stopper.update(1.0, 0))
        self.assertTrue(stopper.update(0.5, 1))
        self.assertFalse(stopper.update(0.7, 2))
        self.assertFalse(stopper.update(0.8, 3))
        self.assertTrue(stopper.flag)
        self.assertEqual(stopper.best_score_model_epoch, 1)

    def test_fixed_learning_rate_stays_fixed(self):
        self.assertEqual(get_lr(0.001, 30, 12, flag='fixed'), 0.001)

    def test_cleanup_uses_only_past_values_and_restores_time_grid(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'weather.csv'
            write_synthetic_weather(path, rows=40)
            data = pd.read_csv(path)
            expected = data.loc[3, 'feature_0']
            data.loc[4, 'feature_0'] = -9999
            data = pd.concat([data.iloc[:5], data.iloc[4:]])
            data = data[data['date'] != data.iloc[8]['date']]
            data.to_csv(path, index=False)
            config = small_config()
            config.data_path = str(path)
            with warnings.catch_warnings(record=True) as captured:
                clean = Preprocessing(config).read_dataset()
            self.assertEqual(len(clean), 40)
            self.assertAlmostEqual(clean.loc[4, 'feature_0'], expected)
            self.assertTrue(clean.date.diff().dropna().eq(pd.Timedelta(minutes=10)).all())
            self.assertTrue(captured)
            self.assertEqual(len(pd.read_csv(path)), 40)  # Source file was not rewritten.

    def test_validation_does_not_refit_training_statistics(self):
        data = pd.DataFrame({'date': pd.date_range('2024-01-01', periods=4, freq='10min'),
                             'feature': [1., 3., 100., 102.], 'T': [10., 12., 30., 32.]})
        processor = Preprocessing(small_config())
        _, _, scales, target_scales = processor.load_data(data.iloc[:2], 'train')
        values, target = processor.load_data(data.iloc[2:], 'val', scaler_dict=scales,
                                             target_scaler_dict=target_scales)
        self.assertEqual(target[0, -1], 19.)
        self.assertEqual(values[0, -1], 19.)
        np.testing.assert_allclose(processor.inverse_normalization(target[:, -1:], target_scales),
                                   data.iloc[2:][['T']].to_numpy())


if __name__ == '__main__':
    unittest.main()
