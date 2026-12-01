from fr2en.layers import softmax
from fr2en.layers import scaled_dot_product_attention
from fr2en.layers import split
from fr2en.layers import merge
from fr2en.layers import MultiHeadAttention

from fr2en.masks import causal_mask
from fr2en.masks import padding_mask

import torch
import math
import torch.nn.functional as F
import pytest

def test_softmax():
    vec = torch.tensor([1,2,8])
    predicted = torch.tensor([0.00090880, 0.0024704, 0.99662])
    smax = softmax(vec, -1)
    assert torch.allclose(predicted, smax, atol=1e-3)
        
    
def test_softmax_stable():
    vec = torch.tensor([100001,100001.001,100001.03])
    predicted = torch.tensor([0.3298, 0.3298, 0.3403])
    smax = softmax(vec, -1)
    assert torch.allclose(predicted, smax, atol=1e-3)

    
def test_smallcase():
    t = [
              [                                   # batch 0
                [ [1., 0.], [0., 1.], [1.,1.] ],     # head 0
                [ [1., 0.], [0., 1.], [1.,1.] ],     # head 1
              ],
              [                                   # batch 1
                [ [2., 0.], [0., 2.], [1.,0.] ],     # head 0
                [ [1., 1.], [1., 1.], [1.,1.] ],     # head 1
              ],
            ]
   
    Q = torch.arange(24, dtype=torch.float32).reshape(2, 2, 3, 2)
    K = torch.arange(24, dtype=torch.float32).reshape(2, 2, 3, 2)
    V = torch.eye(3)
    a = scaled_dot_product_attention(Q, K, V)
    torch.testing.assert_close(a, F.scaled_dot_product_attention(Q, K, V))
    
def test_uniform_attention_with_causal_mask():
    # Q: batch, heads, query_len, d_k
    # K: batch, heads, key_len,   d_k
    # V: batch, heads, key_len,   d_k    
    Q = torch.zeros(2,2,3,2, dtype=torch.float)
    V = torch.tensor([[0,3],[3,0],[3,3]], dtype=torch.float)
    V = V.expand(2,2,3,2)
    K = torch.randn(2,2,3,2)
    mask = causal_mask(V.shape[-2]) # no padding mask needed
    
    attention = scaled_dot_product_attention(Q, K, V, mask)
    expected = torch.tensor(
       [
          [0.0000, 3.0000],
          [1.5000, 1.5000],
          [2.0000, 2.0000],
        ])
    assert torch.allclose(attention, expected.expand_as(attention))
    
def test_uniform_attention_no_causal_mask():

    Q = torch.zeros(2,2,3,2, dtype=torch.float)
    V = torch.tensor([[0,3],[3,0],[3,3]], dtype=torch.float).expand(2,2,3,2)
    K = torch.randn(2,2,3,2)
    attention = scaled_dot_product_attention(Q, K, V)
    assert torch.allclose(attention, torch.full((2,2,3,2), 2.0))


def test_padding_mask_with_one_key():
    Q = torch.randn(2,2,3,2)
    K = torch.randn(2,2,3,2)
    V = torch.tensor([[9,22],[3,0],[3,3]], dtype=torch.float)
    mask = torch.ones((2,2,3,3), dtype=torch.bool)
    mask[...,0] = False
    attention = scaled_dot_product_attention(Q, K, V, mask)
    expected = torch.tensor([9.,22.])
    assert torch.allclose(attention, expected.expand_as(attention))
    
def test_scaling_factor():
    Q = torch.tensor([1.,0.,0,0]).reshape(1, 1, 1, 4)
    
    # scaled scores are ln(3), 0, so softmax converts them to 3/4, 1/4
    K = torch.tensor([[2 * math.log(3), 0., 0., 0.], [0., 0., 0., 0.]]).reshape(1, 1, 2, 4)
    V = torch.eye(2, dtype = torch.float)
    V = V.expand(1,1,2,2)
    attention = scaled_dot_product_attention(Q, K, V)
    assert torch.allclose(attention, torch.tensor([0.75, 0.25]).reshape(1,1,1,2))

def test_compare_torch_attention():

    B, H, Tq, Tk, d_k = 2, 3, 4, 5, 6
    

    for i in range(10):
        torch.manual_seed(i)
        Q = torch.randn((B, H, Tq, d_k))
        K = torch.randn((B, H, Tk, d_k))
        V = torch.randn((B, H, Tk, d_k))
        attention = scaled_dot_product_attention(Q, K, V)
        lib_attention = F.scaled_dot_product_attention(Q, K, V)
        assert torch.allclose(attention, lib_attention, atol=1e-6)

def test_compare_torch_attention_masked():

    B, H, Tq, Tk, d_k = 2, 3, 4, 5, 6

    pad_id = 1
        
    positions = torch.arange(Tk)
    

    for i in range(10): 
        torch.manual_seed(i)
        
        lengths = torch.randint(1, Tk + 1, (B,))
        is_pad = positions[None, :] >= lengths[:, None]     # (1, Tk) vs (B, 1) → (B, Tk)
         # generate some fake IDs
        ids = torch.randint(4, 100, (B, Tk))
        ids[is_pad] = pad_id
        
        mask = padding_mask(ids, pad_id)


        Q = torch.randn((B, H, Tq, d_k))
        K = torch.randn((B, H, Tk, d_k))
        V = torch.randn((B, H, Tk, d_k))
        attention = scaled_dot_product_attention(Q, K, V, mask)
        lib_attention = F.scaled_dot_product_attention(Q, K, V, ~mask) # note ~ inversion
        torch.testing.assert_close(attention, lib_attention)
    
def test_compare_torch_attention_causal_mask():

    B, H, T, d_k = 2, 3,  5, 6

    pad_id = 1
        
    positions = torch.arange(T)
    
    cmask = causal_mask(T)
    
    for i in range(10): 
        torch.manual_seed(i)
        
        lengths = torch.randint(1, T + 1, (B,))
        is_pad = positions[None, :] >= lengths[:, None]     # (1, Tk) vs (B, 1) → (B, Tk)
         # generate some fake IDs
        ids = torch.randint(4, 100, (B, T))
        ids[is_pad] = pad_id
        
        pmask = padding_mask(ids, pad_id)
        
        mask = cmask | pmask
        assert mask.shape == (B, 1, T, T)

        Q = torch.randn((B, H, T, d_k))
        K = torch.randn((B, H, T, d_k))
        V = torch.randn((B, H, T, d_k))
        attention = scaled_dot_product_attention(Q, K, V, mask)
        lib_attention = F.scaled_dot_product_attention(Q, K, V, ~mask) # note ~ inversion
        torch.testing.assert_close(attention, lib_attention)
        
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
  
    
  

    
def make_tensor(B, T, d_model):
    r = B * T * d_model
    return torch.randn(r, dtype=torch.float).reshape(B, T, d_model)
    
