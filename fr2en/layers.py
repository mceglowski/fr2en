import math
import torch
from torch import nn


class Encoder(nn.Module):
    
    def __init__(self, n_layers, d_model, n_heads, d_ff, dropout):
        
        super().__init__()
        
        self.layers = nn.ModuleList()
        for i in range(n_layers):
            self.layers.append(EncoderLayer(d_model, n_heads, d_ff, dropout))
        self.norm = nn.LayerNorm(d_model)
        
    def forward(self, x, src_mask=None):
        for layer in self.layers:
            x = layer(x, src_mask)
        return self.norm(x)
        
            
class Decoder(nn.Module):
    
    def __init__(self, n_layers, d_model, n_heads: int, d_ff: int, dropout):
        
        super().__init__()
        
        self.layers = nn.ModuleList()
        for i in range(n_layers):
            self.layers.append(DecoderLayer(d_model, n_heads, d_ff, dropout))
        self.norm =nn.LayerNorm(d_model)
        
    def forward(self, x, memory, tgt_mask=None, src_mask=None):
        for layer in self.layers:
            x = layer(x, memory, src_mask=src_mask, tgt_mask=tgt_mask)
        return self.norm(x)
        
class DecoderLayer(nn.Module):

    def __init__(self, d_model, n_heads: int, d_ff: int, dropout):
    
        super().__init__()
        
        assert d_model > 0
        assert n_heads > 0
        assert n_heads < d_model
        assert not d_model % n_heads
        
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.ln3 = nn.LayerNorm(d_model)
        
        self.cross_attention = MultiHeadAttention(d_model, n_heads)
        self.self_attention  = MultiHeadAttention(d_model, n_heads)
        self.ff              = FeedForward(d_model, d_ff)
        
        self.dropout = nn.Dropout(dropout)
        
    
    def forward(self, v, memory, src_mask=None, tgt_mask=None):
        
        # layer 1
        normed = self.ln1(v)
        self_a = self.self_attention(normed, normed, tgt_mask)
        v = v + self.dropout(self_a)
        
        # layer 2
        norm2 = self.ln2(v)
        cross = self.cross_attention(norm2, memory, src_mask)
        v = v + self.dropout(cross)
        
        # layer 3
        norm3 = self.ln3(v)
        ff    = self.ff(norm3)
        return v + self.dropout(ff)


class EncoderLayer(nn.Module):
    
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout):
        super().__init__()
        
        assert d_model > 0
        assert n_heads > 0
        assert n_heads < d_model
        assert not d_model % n_heads
        
        self.ln1         = nn.LayerNorm(d_model)
        self.attention   = MultiHeadAttention(d_model, n_heads)
        self.dropout     = nn.Dropout(dropout)
        
        self.ln2         = nn.LayerNorm(d_model)
        self.ff          = FeedForward(d_model, d_ff)
        
        
    def forward(self, v, mask=None):
        
        # shape is (B, T, d_model)
        # layer 1
        normed = self.ln1(v)
        
        attention = self.attention(normed, normed, mask) # self-attention
        residual  = self.dropout(attention)
        
        v = v + residual
        
        # layer 2
        normed2 = self.ln2(v)
        activated = self.ff(normed2)
        residual2 = self.dropout(activated)
        
        return v + residual2

        
        

class TokenEmbedding(nn.Module):
    
    def __init__(self, vocab_size, d_model):
        
        super().__init__()
        
        assert d_model > 0
        
        self.d_model = d_model
        self.embedding  = nn.Embedding(vocab_size, d_model)
        
        
        dev = 1 / math.sqrt(d_model)
        nn.init.normal_(self.embedding.weight, std=dev)
        
    def forward(self, ids):
        assert len(ids.shape) == 2
        return self.embedding(ids) * math.sqrt(self.d_model)
        

class PositionEncoding(nn.Module):
    
    def __init__(self, d_model, max_len):
        
        super().__init__()
        
        PE = []
        assert d_model % 2 == 0
        self.max_len = max_len
        
        pos = 0
        for pos in range(max_len) :
            PE.append([])
            for j in range(d_model//2):

                v_even = math.sin(pos / math.pow(10000, ( 2*j / d_model)))
                v_odd  = math.cos(pos / math.pow(10000, (2*j / d_model)))
                PE[pos].append(v_even)
                PE[pos].append(v_odd)
        
        self.register_buffer("table", torch.tensor(PE))
        
    def forward(self, matrix):
        ms = matrix.shape
        size = ms[1]
        assert size <= self.max_len
        
        sl = self.table[:size, :]        
        return sl + matrix
        

class FeedForward(nn.Module):
    
    def __init__(self, d_model: int, d_ff: int):
        
        super().__init__()
        
        self.in_layer = nn.Linear(d_model, d_ff)
        self.out_layer = nn.Linear(d_ff, d_model)
        self.activate = nn.ReLU()
    
    def forward(self, t):
        # project to d_ff
        expanded = self.in_layer(t)
        
        # activate
        activated = self.activate(expanded)
        out = self.out_layer(activated)
        return out
        
        
        
class MultiHeadAttention(nn.Module):
    
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)

    def forward(self, x_q, x_kv, mask=None):
        
        # x_q will equal x_kv in self-attention
        assert len(x_q.shape)  == 3 # (B, Tq, d_model)
        assert len(x_kv.shape) == 3 # (B, Tk, d_model)
        
        # project 
        proj_q = self.w_q(x_q)
        proj_k = self.w_k(x_kv)
        proj_v = self.w_v(x_kv)
        
        # split
        split_q = split(proj_q, self.n_heads)
        split_k = split(proj_k, self.n_heads)
        split_v = split(proj_v, self.n_heads)
        
        # attend
        a  = scaled_dot_product_attention(split_q, split_k, split_v, mask)
        
        # merge
        merged = merge(a)
        proj_out = self.w_o(merged)
        return proj_out
        
        
def scaled_dot_product_attention(Q, K, V, mask = None):

    # Q: batch, heads, query_len, d_k
    # K: batch, heads, key_len,   d_k
    # V: batch, heads, key_len,   d_k
    
    # mask needs to broadcast to (batch, heads, query_len, key_len)
    
    # attention(Q,K,V) = softmax(Q * K^T / sqrt(d_k)) * V
    
    # first let's get Q * K^T 
    K_T = torch.transpose(K,-2,-1)
    
    QK_T = torch.matmul(Q, K_T)

    d_k = Q.size()[-1]
    
    inner = torch.divide(QK_T, math.sqrt(d_k))

    # apply mask before the softmax
    if mask is not None:
        masked = inner.masked_fill(mask, float("-inf"))
    else:
        masked = inner
        
    maxed = softmax(masked, -1)
    
    attention = torch.matmul(maxed, V)
    
    return attention
    
    

def softmax(m, dim):
    
    # S(z)_i = e^z_i / sum(e^z_j)
    # where j = 1 to K
    
    
    # subtract each row's maximum for numerical stability
    # subtracting a constant leaves softmax unchanged
    
    rmax = torch.max(m, dim=dim, keepdim=True)
    normalized = m - rmax.values     
    raised = torch.exp(normalized)

    rsum = raised.sum(dim = dim, keepdim = True)
    out = raised / rsum
    
    return out

def split(vec, H):
    B, T, d_model = vec.shape
    
    # sanity check number of heads
    assert H > 0
    assert d_model % H == 0
    
    d_k = d_model // H
    
    a = vec.reshape((B, T, H, d_k))
    b = a.transpose(1,2)
    return b

def merge(vec):
    B, H, T, d_k = vec.shape
    a = vec.transpose(1,2)
    b = a.reshape(B, T, H * d_k)
    return b
    
    