import numpy as np
import torch
from torch.utils.data import Dataset

class WeatherDataset(Dataset):
    def __init__(self,config,data:np.ndarray,target_data:np.ndarray):

        self.device = config.device
        self.stride = config.sliding_window_stride
        self.enc_len = config.enc_len
        self.seq_len = config.seq_len
        self.pred_len = config.pred_len

        if self.stride < 1 or self.enc_len < 1 or self.pred_len < 1:
            raise ValueError('Stride, encoder length and prediction length must be positive.')
        if not 0 < self.seq_len <= self.enc_len:
            raise ValueError('Decoder history length must be between 1 and enc_len.')
        if len(data) != len(target_data):
            raise ValueError('Input and target arrays must have the same number of rows.')

        self.data = data
        self.target_data = target_data
        self.data_len = self.data.shape[0]

        self.valid_len = self.data_len - self.enc_len - self.pred_len + 1
        self.sample_num = max(0, (self.valid_len - 1) // self.stride + 1)
        if self.sample_num == 0:
            raise ValueError(f'Each split needs at least {self.enc_len + self.pred_len} rows; got {self.data_len}.')

    def __len__(self):
        return self.sample_num

    def __getitem__(self, idx):

        if idx < 0:
            idx += self.sample_num
        if not 0 <= idx < self.sample_num:
            raise IndexError('Weather sample index out of range.')

        enc_input = self.data[idx*self.stride : idx*self.stride+self.enc_len , : ].copy()


        dec_input = self.target_data[idx * self.stride + (self.enc_len - self.seq_len)
                                     : idx * self.stride + self.enc_len + self.pred_len, : ].copy()
        dec_input[-self.pred_len:,-1] = 0

        label = self.target_data[idx*self.stride + self.enc_len : idx*self.stride + self.enc_len + self.pred_len, :]

        return (
            torch.tensor(enc_input,dtype=torch.float32),
            torch.tensor(dec_input,dtype=torch.float32),
            torch.tensor(label,dtype=torch.float32)
        )



