from fr2en.layers import PositionEncoding
import torch
import pytest

def test_pe_shape():
    max_len = 20
    dims = 8
    torch.set_printoptions(sci_mode=False)

    pe = PositionEncoding(dims, max_len)
    assert torch.allclose(pe.table[1,0:2], pe.table[10,2:4])
    assert torch.allclose(pe.table[0,:2], torch.tensor([0.0, 1.0]))

def test_pe_zero_tensor():
    B, T, model_dim, max_len = 7, 11, 22, 24
    vec = torch.zeros((B, T, model_dim))
    pe = PositionEncoding(model_dim, max_len)
    app = pe(vec)
    assert torch.equal(app[0,:,:], pe.table[:T,])
    
def test_pe_too_long():
    B, T, model_dim, max_len = 7, 11, 22, 8
    vec = torch.zeros((B, T, model_dim))
    pe = PositionEncoding(model_dim, max_len)
    with pytest.raises(AssertionError):
        app = pe(vec)