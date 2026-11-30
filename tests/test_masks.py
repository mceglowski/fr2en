import pytest
import torch
import torch.nn.functional as F 

from fr2en.masks import padding_mask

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
    for s in r[0]:
        for t in s:
            assert t[5] == float("-inf")
            assert t[6] == float("-inf")
            assert t[7] == float("-inf")
            assert t[4] == float(1)
    