import pytest
import torch
import torch.nn.functional as F 

from fr2en.masks import padding_mask
from fr2en.masks import causal_mask

pad_id = 12 # arbitrary value for testing

@pytest.fixture(scope="module")
def vectors():
    e1 = [4,5,22,59,41390, pad_id, pad_id, pad_id]
    e2 = [83,902,4242,43,68,11,17,91]
    return (e1, e2)
    
def test_tiny_mask():
    
    e1 = [4,5,22,59,41390, pad_id, pad_id, pad_id]
    e2 = [83,902,4242,43,68,11,17,91]
    
    tm1 = torch.tensor([[False, False, False, False, False, True, True, True], 
                        [False, False, False, False, False, False, False, False]])
    tm2 = tm1[:, None, None, :] # reshape
    
    tens = torch.tensor([e1,e2])
    
    mask = padding_mask(tens, pad_id)
    
    assert mask.shape == (2,1,1,len(e2))
    assert mask[0, 0, 0, 5] == True
    assert mask[0, 0, 0, 3] == False
    assert torch.equal(mask, tm2)
    
def test_broadcast(vectors):
    vec = torch.ones((2,4,8,8))
    tens = torch.tensor(vectors)
    mask = padding_mask(tens, pad_id)
    
    r = vec.masked_fill(mask, float("-inf"))
    
    # expect the last three positions to be padded
    for s in r[0]:
        for t in s:
            assert t[5] == float("-inf")
            assert t[6] == float("-inf")
            assert t[7] == float("-inf")
            assert t[4] == float(1)
    
    # row 1 should have no padding
    for s in r[1]:
        for t in s:
            for e in t:
                assert e == float(1)
                
    
def test_padding_input_shape():
    pvec = torch.ones((2,2,4,1))
    with pytest.raises(AssertionError):
        pmask = padding_mask(pvec, pad_id)
    
def test_causal_shape():
    n = 100
    m = causal_mask(n)
    assert m.shape == torch.Size([1, 1, 100,100])
    
def test_causal_content():
    n = 4
    m = [[False, True, True, True], [False, False, True, True], [False, False, False, True], [False, False, False, False]]
    known = torch.tensor(m)
    comp = causal_mask(n)[0,0] # ignore first two dims
    assert torch.equal(known, comp)
    
def test_combined_masks():
    s0 = [5, 3, 149, pad_id, pad_id]
    s1 = [22, 57, 82, 83, 44]
    
    pad_mask = padding_mask(torch.tensor([s0,s1]), pad_id)
    causal = causal_mask(len(s0))
    
    #print(pad_mask)
    #print(causal)
    combined = ( pad_mask | causal)
    desired = torch.tensor([[False,  True,  True,  True,  True],
                            [False, False,  True,  True,  True],
                            [False, False, False,  True,  True],
                            [False, False, False,  True,  True],
                            [False, False, False,  True,  True]])
        
    assert(torch.equal(desired, combined[0,0]))
    