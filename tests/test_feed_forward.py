import torch

from fr2en.layers import FeedForward

def make_tensor(B, T, d_model):
    r = B * T * d_model
    return torch.randn(r, dtype=torch.float).reshape(B, T, d_model)
    
@pytest.fixture(autouse=True)
def seed_rng():
    torch.manual_seed(99)
    yield                 # the test runs here
    # anything after yield runs once the test finishes
    
def test_ff_return_shape():
    B, T, d_model = 5, 7, 12
    d_ff = 100 
    t = make_tensor(B, T, d_model)
    FF = FeedForward(d_model, d_ff)
    ret = FF(t)
    assert ret.shape == t.shape
    
def test_ff_parameter_count():
    d_model = 14
    d_ff = 1024
    
    anticipated = 2 * (d_model * d_ff) + d_ff + d_model
    FF = FeedForward(d_model, d_ff)
    found = sum(p.numel() for p in FF.parameters())
    assert found == anticipated
    
def test_ff_token_change():
    B, T, d_model = 5, 7, 12
    d_ff = 1024
    
    t = make_tensor(B, T, d_model)
    x = t.clone()
    x[3,-1] = torch.randn_like(x[3, -1])

    FF = FeedForward(d_model, d_ff)
    t_res = FF(t)
    x_res = FF(x)
    
    # make sure the matrices are different
    assert not torch.equal(t_res, x_res)
    
    # non-edited rows should be identical
    assert torch.allclose(t_res[3,:-1], x_res[3,:-1])
    assert torch.allclose(t_res[:2,], x_res[:2,])
    for i in range(B):
        if i != 3:
            assert torch.allclose(t_res[i,:], x_res[i,:])
    
    # should differ in the last row of batch 3
    assert not torch.allclose(t_res[3,-1], x_res[3,-1])
    
def test_ff_activation_happened():
    
    B, T, d_model = 5, 7, 12
    d_ff = 1024
    
    t = make_tensor(B, T, d_model)
    
    FF = FeedForward(d_model, d_ff)
    
    t_res = FF(t)
    x_res = FF.out_layer(FF.in_layer(t))
    
    assert not torch.allclose(t_res, x_res)
    
    
    
    