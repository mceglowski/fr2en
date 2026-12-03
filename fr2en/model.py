from torch import nn

from fr2en.layers import TokenEmbedding
from fr2en.layers import PositionEncoding
from fr2en.layers import Encoder
from fr2en.layers import Decoder
from fr2en.masks import padding_mask
from fr2en.masks import causal_mask


class Transformer(nn.Module):

    def __init__(self, c, vocab_size, pad_id): # c is config
        
        super().__init__()
        
        self.pad_id = pad_id
        self.vocab_size = vocab_size
        self.config = c
        
        # registered layers
        self.embedding = TokenEmbedding(vocab_size, c.d_model)
        self.position_enc = PositionEncoding(c.d_model, c.max_len)
        self.dropout = nn.Dropout(c.dropout)
        self.encoder = Encoder(c.n_layers, c.d_model, c.n_heads, c.d_ff, c.dropout)
        self.decoder = Decoder(c.n_layers, c.d_model, c.n_heads, c.d_ff, c.dropout)
        self.output = nn.Linear(c.d_model, vocab_size)
        
        # tie output to embedding 
        self.output.weight = self.embedding.embedding.weight  # yuck, grabbing an internal
        
    def forward(self, src_ids, tgt_ids):
        
        # english ids have shape (B, Tq)
        Tq = tgt_ids.shape[1]
        
        src_mask = padding_mask(src_ids, self.pad_id)
        tgt_mask = padding_mask(tgt_ids, self.pad_id) | causal_mask(Tq, device=tgt_ids.device)
        
        memory = self.encode(src_ids, src_mask)
        
        # decoder step
        decoded = self.decode(tgt_ids, memory, src_mask, tgt_mask)
    
        return self.output(decoded)
    
    def encode(self, src_ids, src_mask):
        fr_embed = self.embedding(src_ids) # returns (B, Tq, d_model)
        p_fr = self.position_enc(fr_embed)
        fr_drop = self.dropout(p_fr)
        memory = self.encoder(fr_drop, src_mask=src_mask)
        return memory
        
    def decode(self, tgt_ids, memory, src_mask, tgt_mask):
    
        eng_embed = self.embedding(tgt_ids)
        p_eng     = self.position_enc(eng_embed)
        eng_drop  = self.dropout(p_eng)
        decoded   = self.decoder(eng_drop, memory, src_mask=src_mask, tgt_mask=tgt_mask)
        return decoded
        