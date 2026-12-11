import torch
import torch.nn as nn
from torch.nn import functional as F
import math

class ProbSparseAttention(nn.Module):
    def __init__(self,config,flag,mask=False):
        super().__init__()

        self.device = config.device

        self.embd = config.embd
        self.n_head = config.n_head
        self.h_embd = self.embd // self.n_head

        if flag == 'enc_input':
            self.seq_len = config.enc_len
        elif flag == 'enc_second':
            self.seq_len = config.enc_len // 2
        elif flag == 'dec':
            self.seq_len = config.seq_len + config.pred_len
        else:
            raise KeyError('False layer name')

        self.mask = mask

        self.key_fact = config.k_fact

        self.attn_weight = nn.Linear(config.embd,3*config.embd)
        self.attn_proj = nn.Linear(config.embd,config.embd)


    def forward(self,X):
        #X.size() : [batch,sequence,dimension]
        B, T, C = X.size()
        qkv = self.attn_weight(X)  # dimension: n_embd -> 3*n_embd
        assert T == self.seq_len
        q, k, v = qkv.split(self.embd, dim=2)
        q = q.view(B, T, self.n_head, self.h_embd).transpose(1, 2)  # B,nh,T,n_embd_per_head
        k = k.view(B, T, self.n_head, self.h_embd).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.h_embd).transpose(1, 2)

        sample_count = min(T, max(1, int(self.key_fact * math.log(T))))
        k_sample_index, _ = torch.sort(torch.multinomial(
            torch.ones(T, dtype=torch.float32, device=X.device), sample_count))
        k_sampled  = torch.index_select(k,dim=2,index=k_sample_index)

    #Measure query sparsity
        q_score = torch.matmul(q,k_sampled.transpose(2,3))
        q_score = q_score.sum(dim=1) #[batch,num_q,num_k_sampled]

        average_q_score = q_score.mean(dim=-1)
        max_q_score = q_score.max(dim=-1)[0] #value

        _,q_selected_idx = torch.topk(max_q_score - average_q_score,
                                    min(T, max(1, int(self.key_fact * math.log(T)))),
                                    dim= -1)   #[B, reduced_T]

        q_selected_idx = q_selected_idx.unsqueeze(1).unsqueeze(-1)  #[B, 1, reduced_T, 1]
        q_idx_expand = q_selected_idx.expand(-1, self.n_head, -1, self.h_embd)  #[b, n_head, reduced_T, h_embd]
        q_selected = torch.gather(q, dim=2, index=q_idx_expand)   #[b, n_head, reduced_T, h_embd]

    #active queries
        active_attn_score = (q_selected @ k.transpose(-2,-1)) / math.sqrt(self.h_embd)  #[b, n_head, reduced_T, T]

        if self.mask:
            n_selected_q = q_selected_idx.shape[2]  #reduced_T
            mask = torch.zeros((B, n_selected_q, T), device=self.device)
            col_index = torch.arange(T, device=self.device).unsqueeze(0).unsqueeze(0).expand(B, n_selected_q, -1)
            q_selected_idx_0 = q_selected_idx.squeeze(1)  #[B, reduced_T,-1]  --> same idx in all heads and embd.
            index = q_selected_idx_0 - col_index
            mask_index = index < 0
            mask[mask_index] = -float('inf')
            mask = mask.unsqueeze(1).expand(-1,self.n_head,-1,-1)
            active_attn_score += mask

        active_attn_score = F.softmax(active_attn_score, dim=-1) #[b, n_head, reduced_T, T]
        active_y = active_attn_score @ v #[reduced_T, T(full_k)] @ [T(v) , h_embd]  -->  [reduced_T, h_embd]

    #lazy queries
        '''
        average_v = v.mean(dim=2, keepdim=True).expand(-1,-1,T - q_selected_idx.shape[2],-1)
        full_index = torch.arange(0, T, device=self.device).unsqueeze(0).expand(B,-1)
        q_selected_idx_2d = q_selected_idx.squeeze(1).squeeze(-1)  #[B,reduced_T]
        lazy_index = ~torch.isin(full_index,q_selected_idx_2d)
        lazy_index = lazy_index.unsqueeze(1).unsqueeze(-1).expand(-1,self.n_head,-1,self.h_embd)
        '''
        if self.mask:
            output = v.cumsum(dim=2)
        else:
            output = v.mean(dim=2,keepdim=True).expand(-1,-1,T,-1)

    #output
        output = output.scatter(dim=2,index=q_idx_expand,src=active_y)

        output = output.transpose(1, 2).contiguous().view(B, T, C)

    #linear projection
        Y = self.attn_proj(output)
        return Y

class FullMultiHeadAttention(nn.Module):
    def __init__(self,config,flag='causal',mask=False):
        super().__init__()

        self.flag = flag
        self.device = config.device

        self.embd = config.embd
        self.n_head = config.n_head
        self.h_embd = self.embd // self.n_head

        self.mask = mask
        self.seq_len = config.seq_len + config.pred_len

        if self.flag == 'cross':
            self.q_proj = nn.Linear(config.embd, config.embd)
            self.kv_proj = nn.Linear(config.embd, 2 * config.embd)
            self.bias = None

        elif self.flag == 'causal':
            self.attn_weight = nn.Linear(config.embd, 3 * config.embd)
            if self.mask:
                self.register_buffer("bias", torch.tril(torch.ones(self.seq_len, self.seq_len))
                                     .view(1, 1, self.seq_len, self.seq_len))
        else:
            raise ValueError(f"Unsupported flag: {flag}")

        self.attn_proj = nn.Linear(config.embd, config.embd)

    def forward(self,X,enc_input=None):
        # X.size() : [batch,sequence,dimension]
        B, T, C = X.size()
        assert T == self.seq_len
        if self.flag == 'cross' and enc_input is not None:
            q = self.q_proj(X)  # [B, T, embd]
            kv = self.kv_proj(enc_input)  # [B, enc_T, 2*embd]
            k, v = kv.split(self.embd, dim=2)

            _, enc_T, _ = enc_input.size()
            q = q.view(B, T, self.n_head, self.h_embd).transpose(1, 2)
            k = k.view(B, enc_T, self.n_head, self.h_embd).transpose(1, 2)
            v = v.view(B, enc_T, self.n_head, self.h_embd).transpose(1, 2)

        elif self.flag == 'causal' and enc_input is None:

            dec_qkv = self.attn_weight(X)
            q, k, v = dec_qkv.split(self.embd, dim=2)
            q = q.view(B, T, self.n_head, self.h_embd).transpose(1, 2)  # B,nh,T,n_embd_per_head
            k = k.view(B, T, self.n_head, self.h_embd).transpose(1, 2)
            v = v.view(B, T, self.n_head, self.h_embd).transpose(1, 2)

        else:
            raise ValueError('Unsupported flag or encoder input.')

        attn_score = (q @ k.transpose(-2, -1) * (1.0 / math.sqrt(k.size(-1))))

        if self.mask == True and self.flag == 'causal':
            attn_score = attn_score.masked_fill(self.bias[:, :, :T, :T] == 0, float('-inf'))

        attn_score = F.softmax(attn_score, dim=-1)
        y = attn_score @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.attn_proj(y)

        return y

class MLP(nn.Module):
    def __init__(self,config):
        super().__init__()

        self.linear = nn.Linear(config.embd,4*config.embd)
        self.act_fn = config.activation
        self.proj = nn.Linear(4*config.embd,config.embd)

    def forward(self,X):
        Y = self.proj(self.act_fn(self.linear(X)))
        return Y

class Distilling(nn.Module):
    def __init__(self,config):
        super().__init__()

        self.ELU = nn.ELU()
        self.conv = nn.Conv1d(config.embd,config.embd,3,1,1) #input --> [B,C,T]
        self.maxpool = nn.MaxPool1d(2,2)

    def forward(self,X):
        x = X.transpose(1,2)
        Y = self.maxpool(self.ELU(self.conv(x)))
        Y = Y.transpose(1,2)
        return Y

class SinusoidalPositionEmbedding(nn.Module):
    def __init__(self,config):
        super().__init__()

        self.device = config.device
        self.embd = config.embd
        self.batch_size = config.batch_size

    def forward(self,X):
        B, T, _ = X.size()

        pe = torch.ones((T,self.embd),device=X.device)

        div_term = torch.exp(torch.arange(0, self.embd, 2,device=X.device).float() * (-math.log(10000.0) / self.embd))

        pos = torch.arange(0, T, device=X.device, requires_grad=False).unsqueeze(1)

        pe[:, 0::2] = torch.sin(pos * div_term)
        pe[:, 1::2] = torch.cos(pos * div_term)

        pe = pe.unsqueeze(0).expand(B,-1,-1)

        return pe

class TemporalEmbedding_None(nn.Module):
    def __init__(self,config):
        super().__init__()

        self.device = config.device
        self.embd = config.embd
        self.t_embedding= nn.Embedding(31+24+6+7,self.embd,device=self.device)

    def forward(self,X):

        X = self._get_time_index(X)
        X = self.t_embedding(X)  #[B, seq, times categories, dim]
        #print(X.shape)
        #print(f'x after time embedding:{X.shape}')
        X = X.sum(dim=2)
        #print(X.shape)

        return X  #[B,T, C]

    def _get_time_index(self,input):
        norm_1 = torch.tensor([1,1,10,1],device=self.device)  #[day,hour,per 10 minutes,weekday]
        input = input / norm_1
        norm_2 = torch.tensor([-1,31,31+24,31+24+6],device=self.device) #day-1
        input = input + norm_2

        return input.type(torch.int64)

class TemporalEmbedding_Features(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.device = config.device
        self.embd = config.embd

        self.proj = nn.Linear(5,self.embd,device=self.device)

    def forward(self,X):

        X = self.proj(X)

        return X

class TemporalEmbedding_fixed_embedding(nn.Module):
    def __init__(self, c_in, d_model):
        super().__init__()

        w = torch.zeros(c_in, d_model).float()
        w.require_grad = False

        position = torch.arange(0, c_in).float().unsqueeze(1)
        div_term = (torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model)).exp()

        w[:, 0::2] = torch.sin(position * div_term)
        w[:, 1::2] = torch.cos(position * div_term)

        self.emb = nn.Embedding(c_in, d_model)
        self.emb.weight = nn.Parameter(w, requires_grad=False)

    def forward(self, x):
        return self.emb(x).detach()

class TemporalEmbedding_fixed(nn.Module):
    def __init__(self,config):
        super().__init__()
        self.device = config.device

        self.month_embedding = TemporalEmbedding_fixed_embedding(12,config.embd)
        self.day_embedding = TemporalEmbedding_fixed_embedding(31,config.embd)
        self.hour_embedding = TemporalEmbedding_fixed_embedding(24, config.embd)
        self.minute_embedding = TemporalEmbedding_fixed_embedding(6, config.embd)
        self.weekday_embedding = TemporalEmbedding_fixed_embedding(7, config.embd)


    def forward(self,X):

        #print(X[1,1])
        month = self.month_embedding((X[:,:,0]+torch.tensor([-1],device=self.device)).int())
        day = self.day_embedding((X[:,:,1]+torch.tensor([-1],device=self.device)).int())
        hour = self.hour_embedding(X[:,:,2].int())
        minute = self.minute_embedding((X[:,:,3]/torch.tensor([10],device=self.device)).int())
        weekday = self.weekday_embedding(X[:,:,4].int())

        return month + day + hour + minute + weekday


class ValueEmbedding(nn.Module):
    def __init__(self,config,flag):
        super().__init__()

        if flag == 'enc':
            self.input_dim = config.input_dim
        elif flag == 'dec':
            self.input_dim = 1
        else:
            raise KeyError('Unsupported flag')

        self.embd = config.embd

        self.conv = nn.Conv1d(self.input_dim,self.embd,3,1,1,padding_mode='circular')
        #self.activ = nn.GELU(approximate='tanh')

    def forward(self,X):

        X = X.transpose(1,2)  #[B, C, T]
        #X = self.activ(self.conv(X))
        X = self.conv(X)
        X = X.transpose(1,2)  #[B, T, C]

        return X


