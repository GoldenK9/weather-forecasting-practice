import torch
from torch import nn
from pathlib import Path

class Config:
    def __init__(self):

        self._seed = 42

        project_root = Path(__file__).resolve().parent
        self.data_path = str(project_root / 'Data' / 'cleaned_weather.csv')
        self.Checkpoint_root_path = str(project_root / 'Checkpoint')
        self.show_plots = True

        self.input_dim = 20

        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'

        self.enc_len = 96
        self.seq_len = 48
        self.pred_len = 24
        self.batch_size = 32
        self.n_head = 8
        self.embd = 512
        self.sliding_window_stride = 1

        #ProbSparseAttention
        self.k_fact = 1  #
        self.activation = nn.GELU(approximate='tanh')
        self.dropout = 0.05

        #Input embedding
        self.value_factor = 1
        self.time_flag = 'fixed'  # 'fixed' or 'features'

        #Training
        self.loss_fn = nn.MSELoss(reduction='mean')   # or nn.L1loss(reduction='mean')
        self.train_loss_show_step = 200
        self.max_epochs = 30

        #Training --- Early stopping
        self.patience = 3
        self.min_delta = 0

        #optimizer
        self.lr = 1e-4
        self.lr_flag = 'fixed'  # constant, 'half_decay', or 'cos_decay'

        #Test_sample
        self.sample_idx = 75

