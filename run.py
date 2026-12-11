"""Command-line training, evaluation and prediction. Importing this file is safe."""
import argparse
import json
import random
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from Config import Config


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def write_synthetic_weather(path, rows=320):
    """Make artificial data for installation checks, never a weather benchmark."""
    t = np.arange(rows)
    data = pd.DataFrame({'date': pd.date_range('2024-12-31', periods=rows, freq='10min')})
    for i in range(19):
        data[f'feature_{i}'] = np.sin(t / (12 + i)) + i
    data['T'] = 10 + 5 * np.sin(t / 24)
    data.to_csv(path, index=False)


def execute(config, mode='train', checkpoint=None):
    from main_Informer import Informer

    seed_everything(config._seed)
    informer = Informer(config)
    if mode == 'train':
        loss = informer.train_model()
        informer.draw_loss(loss['epoch_train_loss'], loss['epoch_val_loss'])
    else:
        informer.load_model(checkpoint)
        if mode == 'evaluate':
            loader = informer._initialize_dataloader(
                'test', informer.data_scaler_dict, informer.target_data_scaler_dict)
            print(json.dumps(informer._evaluate(loader), indent=2))
            return
    _, _, target, prediction = informer.inference(sample_fixed=True)
    informer.draw_pred_temp(target, prediction)
    print(f'Artifacts saved to: {informer.Checkpoint_folder_path}')


def main():
    parser = argparse.ArgumentParser(description='Informer-inspired weather forecasting')
    parser.add_argument('mode', nargs='?', choices=['train', 'evaluate', 'predict'], default='train')
    parser.add_argument('--data', help='Path to the weather CSV')
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--checkpoint', help='Checkpoint created by this version of the code')
    parser.add_argument('--output-dir', help='Root directory for new training runs')
    parser.add_argument('--sample-index', type=int, default=0)
    parser.add_argument('--no-show', action='store_true', help='Save plots without opening windows')
    parser.add_argument('--smoke-test', action='store_true', help='One tiny CPU epoch on synthetic data')
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.sample_index < 0:
        parser.error('epochs and batch-size must be positive; sample-index must be nonnegative.')
    if args.mode != 'train' and not args.checkpoint:
        parser.error('evaluate and predict require --checkpoint.')
    if args.smoke_test and args.mode != 'train':
        parser.error('--smoke-test is a training installation check.')
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is unavailable; use --device cpu or auto.')
    if args.no_show or args.smoke_test:
        import matplotlib
        matplotlib.use('Agg')
    config = Config()
    config.max_epochs, config.batch_size = args.epochs, args.batch_size
    config.sample_idx = args.sample_index
    config.show_plots = not (args.no_show or args.smoke_test)
    if args.data:
        config.data_path = args.data
    if args.output_dir:
        config.Checkpoint_root_path = args.output_dir
    if args.device != 'auto':
        config.device = args.device
    if args.smoke_test:
        config.device, config.max_epochs, config.batch_size = 'cpu', 1, 8
        config.embd, config.n_head = 16, 2
        config.enc_len, config.seq_len, config.pred_len = 16, 8, 4
        config.sample_idx = 0
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory(prefix='weather-smoke-') as folder:
            config.data_path = str(Path(folder) / 'synthetic.csv')
            write_synthetic_weather(config.data_path)
            execute(config)
        print('Smoke test passed (synthetic data; not a forecast-quality benchmark).')
    else:
        execute(config, args.mode, args.checkpoint)


if __name__ == '__main__':
    main()
