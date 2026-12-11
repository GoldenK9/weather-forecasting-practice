import torch
from torch import nn
from layers import ProbSparseAttention, FullMultiHeadAttention, MLP, Distilling, SinusoidalPositionEmbedding, TemporalEmbedding_Features,TemporalEmbedding_fixed, ValueEmbedding

class Encoder(nn.Module):
    def __init__(self,config,flag,distilling):
        super().__init__()

        self.ProbS_attn = ProbSparseAttention(config,flag=flag,mask=False)
        self.mlp = MLP(config)

        self.distilling = distilling

        if self.distilling:
            self.downsampling = Distilling(config)

        self.ln1 = nn.LayerNorm(config.embd)
        self.ln2 = nn.LayerNorm(config.embd)

        self.dropout = nn.Dropout(config.dropout)

    def forward(self,X):

        X = X + self.dropout(self.ProbS_attn(self.ln1(X)))
        X = X + self.dropout(self.mlp(self.ln2(X)))

        if self.distilling:
            X = self.downsampling(X)

        return X

class Decoder(nn.Module):
    def __init__(self,config):
        super().__init__()

        self.ProbS_attn = ProbSparseAttention(config,flag='dec',mask=True)
        self.cross_MHA = FullMultiHeadAttention(config,flag='cross',mask=False)

        self.mlp = MLP(config)

        self.ln1 = nn.LayerNorm(config.embd)
        self.ln2 = nn.LayerNorm(config.embd)
        self.ln3 = nn.LayerNorm(config.embd)

        self.dropout = nn.Dropout(config.dropout)

        self.proj = nn.Linear(config.embd,config.embd)

    def forward(self,X,enc_input):

        X = X + self.dropout(self.ProbS_attn(self.ln1(X)))
        X = X + self.dropout(self.cross_MHA(self.ln2(X),enc_input))
        X = X + self.dropout(self.mlp(self.ln3(X)))
        X = self.proj(X)

        return X

class InputEmbedding(nn.Module):
    def __init__(self,config,flag,time_flag='fixed'):
        super().__init__()

        self.time_flag = time_flag
        self.device = config.device
        self.batch_size = config.batch_size
        self.pred_len = config.pred_len

        self.pe = SinusoidalPositionEmbedding(config)
        if self.time_flag == 'features':
            self.te = TemporalEmbedding_Features(config)
        elif self.time_flag == 'fixed':
            self.te = TemporalEmbedding_fixed(config)
        else:
            raise ValueError("time_flag must be 'fixed' or 'features'.")

        self.ve = ValueEmbedding(config,flag)   #flag = 'enc' or 'dec'
        self.ve_fact = config.value_factor

    def forward(self,X):

        time, value = self._seperate_time_value(X,time_flag=self.time_flag)
        #print(f'time shape: {time.shape}')
        #print(f'value shape:{value.shape}')
        PE = self.pe(value)
        #print(f'pe completed: {PE.shape}')
        TE = self.te(time)
        #print(f'te completed:{TE.shape}')
        #print(TE)
        VE = self.ve(value)
        #print(f've completed:{VE.shape}')

        input = PE + TE + self.ve_fact * VE
        #print(f'input completed')
        return input

    def _seperate_time_value(self,X:torch.tensor,time_flag):
        if time_flag in ['features','fixed']:
            time = X[:, :, :5]
            value = X[:, :, 5:]
        else:
            raise KeyError(f'Unsupported time_flag:{time_flag}')

        return time,value




