from fr2en.layers import EncoderLayer
from fr2en.masks import padding_mask
import torch


def make_encoder(d_model, d_ff):
    H, dropout = 10, 0.0
    e = EncoderLayer(d_model, H, d_ff, dropout)
    return e 
    
def make_tensor(d_model):
    B, T = 9, 30
    v = torch.randn(B, T, d_model)
    return v
    
def test_encoder_shape():
    d_model, d_ff = 1340, 9090
    
    e = make_encoder(d_model, d_ff)
    v = make_tensor(d_model)
    
    s = e(v)
    assert s.shape == v.shape


def test_encoder_param_count():
    
    d_model, d_ff = 2020, 9080
    
    e = make_encoder(d_model, d_ff)
   
   
    # multi-head attention has four matrices that are d_model * d_model, plus 4 bias
    mha = 4 * (d_model * d_model + d_model)
    
    # feed-forward has two matrices d_model * d_ff, plus one bias of each size
    ff = 2 * (d_model * d_ff) + d_ff + d_model
    
    # two norms each have a 1-d weight and a bias 
    norm = 2 * ( d_model + d_model)    
    
    expected = norm + mha + ff
    observed = sum(p.numel() for p in e.parameters())
    assert expected == observed 
    

def test_encoder_sentence_independence():
    d_model, d_ff = 1020, 3400
    
    v = make_tensor(d_model)
    x = v.clone()
    x[2] = torch.randn_like(x[2])
    
    e = make_encoder(d_model, d_ff)
    
    v_out = e(v)
    x_out = e(x)
    
    assert torch.allclose(v_out[:2], x_out[:2])
    assert torch.allclose(v_out[3:], x_out[3:])
    assert not torch.allclose(v_out[2], x_out[2])
    

def test_encoder_dropout():
    H,  d_model, d_ff, dropout = 2, 98, 130, 0.2
    
    v = make_tensor(d_model)
    e = EncoderLayer(d_model, H, d_ff, dropout)
    
    e.eval()
    assert torch.allclose(e(v), e(v))
    
    e.train()
    assert not torch.allclose(e(v), e(v))

    
def test_encoder_padding_invariance():
    
    B, T, d_model, H = 2, 7, 16, 2
    d_ff, dropout = 50, 0.0
    
    pad_id = 1
   
    t = v = torch.randn(B, T, d_model)
    ids = torch.full((B, T), 5)
    ids[0, 3:] = pad_id
    
    # make a duplicate tensor, and alter the values at positions that should be masked
    x = t.clone()
    x[0, 3:] = torch.randn_like(x[0, 3:])
    
    mask = padding_mask(ids, pad_id)
    
    e = EncoderLayer(d_model, H, d_ff, dropout)
  
    t_out = e(t, mask)
    x_out = e(x, mask) 

    real = ids != pad_id
    
    assert torch.allclose(t_out[real], x_out[real])
   
    # make sure this test fails if the mask is absent
    t2 = e(t)
    x2 = e(x)
    
    assert not torch.allclose(t2[real], x2[real])
    

    
    
    