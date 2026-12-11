from torch import nn
from blocks import Encoder,Decoder,InputEmbedding

class Model(nn.Module):
    def __init__(self,config):
        super().__init__()

        if config.n_head < 1 or config.embd % config.n_head or config.embd % 2:
            raise ValueError('embd must be even and divisible by a positive n_head.')
        if config.enc_len < 4:
            raise ValueError('enc_len must be at least 4 for encoder distilling.')

        self.encoder_1 = Encoder(config,flag='enc_input',distilling=True)
        self.encoder_2 = Encoder(config,flag='enc_second',distilling=False)


        self.decoder_1 = Decoder(config)

        self.enc_embedding = InputEmbedding(config,flag='enc',time_flag=config.time_flag)
        self.dec_embedding = InputEmbedding(config,flag='dec',time_flag=config.time_flag)

        self.final_proj = nn.Linear(config.embd,1)

    def forward(self,enc_input, dec_input):

        enc_output = self.encoder_2(self.encoder_1(self.enc_embedding(enc_input)))
        dec_output = self.decoder_1(self.dec_embedding(dec_input),enc_output)
        output = self.final_proj(dec_output)

        return output
