import math
import torch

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