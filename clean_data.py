"""Chronological weather preprocessing; fit statistics on training data only."""
import warnings

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


class Preprocessing:
    def __init__(self, config):
        self.path = config.data_path
        self.input_dim = config.input_dim

    def read_dataset(self):
        try:
            data = pd.read_csv(self.path)
        except FileNotFoundError as exc:
            raise FileNotFoundError(
                f'Weather CSV not found: {self.path}. See Data/README.md for the schema.'
            ) from exc
        # Accept both the abbreviated local headers and headers with unit suffixes.
        data = data.rename(columns={
            name: ('date' if name.strip() == 'Date Time' else name.strip().split(' (', 1)[0])
            for name in data.columns
        })
        if data.columns.duplicated().any():
            raise ValueError('Column names must remain unique after removing unit suffixes.')
        if not {'date', 'T'}.issubset(data.columns):
            raise ValueError("Weather CSV must contain 'date' and 'T' columns.")
        if len(data.columns) != self.input_dim + 1:
            raise ValueError(f'Expected date plus {self.input_dim} numeric columns.')
        data['date'] = pd.to_datetime(data['date'], format='%Y-%m-%d %H:%M:%S', errors='raise')
        duplicate_count = len(data) - len(data.drop_duplicates())
        data = data.drop_duplicates()
        if data.empty or data['date'].isna().any():
            raise ValueError('Weather CSV needs non-empty, valid timestamps.')
        if data['date'].duplicated().any():
            raise ValueError('Conflicting observations have the same timestamp.')
        if not data['date'].is_monotonic_increasing:
            raise ValueError('Weather CSV must be sorted in chronological order.')
        if not data['date'].eq(data['date'].dt.floor('10min')).all():
            raise ValueError('Timestamps must lie on the 10-minute grid.')
        data = data.set_index('date').apply(pd.to_numeric, errors='raise')
        missing_values = int((data.isna() | data.eq(-9999) | data.isin([np.inf, -np.inf])).sum().sum())
        grid = pd.date_range(data.index.min(), data.index.max(), freq='10min', name='date')
        missing_times = len(grid) - len(data)
        # Use past observations only; never change the source CSV.
        data = data.reindex(grid).replace([-9999, np.inf, -np.inf], np.nan).ffill()
        if data.isna().any().any():
            raise ValueError('Leading missing values cannot be filled from past observations.')
        if duplicate_count or missing_times or missing_values:
            warnings.warn(
                f'Data cleanup: removed {duplicate_count} identical duplicate rows; '
                f'forward-filled {missing_times} missing timestamps and {missing_values} missing values.',
                UserWarning,
            )
        return data.reset_index()

    def train_val_test_split(self, data):
        train_end, val_end = int(0.8 * len(data)), int(0.9 * len(data))
        return (data.iloc[:train_end].copy(), data.iloc[train_end:val_end].copy(),
                data.iloc[val_end:].copy())

    def load_data(self, data, flag, return_scaler_dict=None, scaler_dict=None,
                  target_scaler_dict=None):
        dates = pd.to_datetime(data['date'])
        time_data = np.column_stack((dates.dt.month, dates.dt.day, dates.dt.hour,
                                     dates.dt.minute, dates.dt.weekday))
        columns = [name for name in data.columns if name not in ('date', 'T')] + ['T']
        values = data[columns]
        if flag == 'train':
            scaler = StandardScaler().fit(values)
            scaler_dict = {}
            for name, mean, std in zip(columns, scaler.mean_, scaler.scale_):
                scaler_dict[f'{name}_mean'] = float(mean)
                scaler_dict[f'{name}_std'] = float(std)
            target_scaler_dict = {'target_data_mean': scaler_dict['T_mean'],
                                  'target_data_std': scaler_dict['T_std']}
        elif flag not in ('val', 'test'):
            raise ValueError(f'Unsupported split: {flag}')
        elif scaler_dict is None or target_scaler_dict is None:
            raise ValueError('Validation and test splits require training scalers.')
        means = np.array([scaler_dict[f'{name}_mean'] for name in columns])
        stds = np.array([scaler_dict[f'{name}_std'] for name in columns])
        normalized = (values.to_numpy() - means) / stds
        target = ((data[['T']].to_numpy() - target_scaler_dict['target_data_mean'])
                  / target_scaler_dict['target_data_std'])
        normalized = np.concatenate((time_data, normalized), axis=1)
        target = np.concatenate((time_data, target), axis=1)
        if flag == 'train':
            if return_scaler_dict is True:
                return scaler_dict
            if return_scaler_dict is None:
                return normalized, target, scaler_dict, target_scaler_dict
        return normalized, target

    def inverse_normalization(self, target, target_scaler_dict):
        return (np.asarray(target) * target_scaler_dict['target_data_std']
                + target_scaler_dict['target_data_mean'])
