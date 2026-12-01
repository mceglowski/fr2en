import torch
import pytest

from fr2en.layers import split
from fr2en.layers import merge
from fr2en.layers import MultiHeadAttention

from fr2en.masks import causal_mask
from fr2en.masks import padding_mask


def test_mha_element_count():
    H, d = 3, 12
    m = MultiHeadAttention(d, H)
    pcount = sum(p.numel() for p in m.parameters()) 
    assert pcount == 4 * (d * d + d)
    
def test_mha_pad_masking_works(): 
    
    # this test changes some matrix values that are supposed to be masked,
    # if the masking is working correctly, the outputs should be identical 
    
    B, T, d_model, H = 2, 7, 16, 2
    pad_id = 1
    torch.manual_seed(42)
    torch.set_printoptions(sci_mode=False)

    t = make_tensor(B, T, d_model)
    ids = torch.full((B, T), 5)
    ids[0, 3:] = pad_id
    
    # make a duplicate tensor, and alter the values at positions that should be masked
    x = t.clone()
    x[0, 3:] = torch.randn_like(x[0, 3:])
    
    mask = padding_mask(ids, pad_id)
    
    m = MultiHeadAttention(d_model, H)
  
    t1 = m(t,t, mask)
    x1 = m(t,x, mask) # queries should come from the unchanged input

    assert torch.allclose(t1, x1)
   
    # make sure this test fails if the mask is absent
    t2 = m(t,t)
    x2 = m(t,x)
    
    assert not torch.allclose(t2, x2)
    
def test_mha_causal_masking_works(): 
    
    # this test changes some matrix values that are supposed to be masked,
    # if the masking is working correctly, the outputs should be identical 
    
    B, T, d_model, H = 3, 7, 22, 2
    pad_id = 1
    torch.manual_seed(42)
    torch.set_printoptions(sci_mode=False)

    t = make_tensor(B, T, d_model)
   
    # make a duplicate tensor, and alter the last token vector
    x = t.clone()
    x[:, -1] = torch.randn_like(x[:, -1])
    
    mask = causal_mask(T)
    
    m = MultiHeadAttention(d_model, H)
  
    t1 = m(t,t, mask)
    x1 = m(t,x, mask) 
    
    # these two matrices should be different
    assert not torch.allclose(t1, x1)

    # everything up to the last row should be the same
    assert torch.allclose(t1[:, :-1], x1[:, :-1])
   
    # the last row specifically must differ
    assert not torch.allclose(t1[:, -1], x1[:, -1])
  
def test_split():
    B, T, d_model, H = 1, 5, 18, 3

    mid = torch.tensor([[ 6,  7,  8,  9, 10, 11],
          [24, 25, 26, 27, 28, 29],
          [42, 43, 44, 45, 46, 47],
          [60, 61, 62, 63, 64, 65],
          [78, 79, 80, 81, 82, 83]])
    r = B * T * d_model
    vec = torch.arange(r).reshape(B, T, d_model)
    sp = split(vec, H)
    print(sp)
    assert torch.equal(sp[0,1], mid)
    assert sp.shape == (B, H, T, d_model // H) 
        
def test_split_zero_multiple():
    B, T, d_model, d_k = 1, 3, 18, 0
    vec = make_tensor(B, T, d_model)
    with pytest.raises(AssertionError):
        sp = split(vec, d_k)
    
def test_split_merge_round_trip():
    B, T, d_model, H = 2, 7, 18, 3
    vec = make_tensor(B, T, d_model)
    assert torch.equal(vec, merge(split(vec, H)))
    
def test_single_head():
    B, T, d_model, H = 2, 3, 6, 1
    vec = make_tensor(B, T, d_model)
    sp = split(vec, H)
    assert torch.equal(vec, sp[:,0])
    
def test_mha_output_shape():
    B, H, T, d_model = 3, 5, 7, 20
    test_vec = make_tensor(B, T, d_model)
    m = MultiHeadAttention(d_model, H)
    bak = m(test_vec, test_vec)
    assert bak.shape == (B, T, d_model)

def test_mha_cross_output_shape():
    B, H, Tk, Tq, d_model = 3, 5, 9, 7, 20
    qv = make_tensor(B, Tq, d_model)
    kv = make_tensor(B, Tk, d_model)
    m = MultiHeadAttention(d_model, H)
    bak = m(qv, kv)
    assert bak.shape == (B, Tq, d_model)
    
def test_mha_bad_configuration():
    B, H, T, d_model = 3, 5, 7, 19
    test_vec = make_tensor(B, T, d_model)
    with pytest.raises(AssertionError):
        m = MultiHeadAttention(d_model, H)


    
def make_tensor(B, T, d_model):
    r = B * T * d_model
    return torch.randn(r, dtype=torch.float).reshape(B, T, d_model)
    
  
