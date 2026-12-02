from fr2en.layers import DecoderLayer
from fr2en.masks import causal_mask
from fr2en.masks import padding_mask
import torch

def test_decoder_shape():
    d_model, H, d_ff, dropout = 48, 4, 80, 0.0
    B, T = 3, 6
    
    v = torch.randn(B, T, d_model)
    m = torch.randn(B, T, d_model)
    
    d = DecoderLayer(d_model, H, d_ff, dropout)
    x = d(v, m)
    
    assert x.shape == v.shape
    
    
def test_decoder_parameter_count():
    
    d_model, H, d_ff, dropout = 48, 4, 80, 0.0

    d = DecoderLayer(d_model, H, d_ff, dropout)
    
    # three layers
    self_attention  = 4 * (d_model * d_model + d_model)
    cross_attention = 4 * (d_model * d_model + d_model)
    feed_forward = 2 * (d_model * d_ff) + d_ff + d_model
    norms = 3 * (d_model + d_model)
    
    expected = self_attention + cross_attention + feed_forward + norms
    observed = sum(p.numel() for p in d.parameters())
    assert expected == observed 
    

def test_decoder_target_mask():
    B, Tq, Tk, d_model, H, d_ff = 2, 5, 7, 16, 2, 40
    dropout = 0.0
    
    layer = DecoderLayer(d_model, H, d_ff, dropout)
    
    v = torch.randn(B, Tq, d_model)             # english side
    memory = torch.randn(B, Tk, d_model)        # french side
    
    tgt_mask = causal_mask(Tq)
    
    # alter the last token 
    v2 = v.clone()
    v2[:, -1] = torch.randn_like(v2[:, -1])
    
    out1 = layer(v, memory, tgt_mask=tgt_mask)    
    out2 = layer(v2, memory, tgt_mask=tgt_mask)    
    
    assert torch.allclose(out1[:, :-1], out2[:, :-1])    
    assert not torch.allclose(out1[:, -1], out2[:, -1])
    
    out3 = layer(v, memory, tgt_mask=None)    
    out4 = layer(v2, memory, tgt_mask=None) 
    
    assert not torch.allclose(out3[:, :-1], out4[:, :-1])    
    
    
def test_decoder_dropout():
    B, Tq, Tk, d_model, H, d_ff = 2, 5, 7, 16, 2, 40
    dropout = 0.3    
    
    v = torch.randn(B, Tq, d_model)    
    memory = torch.randn(B, Tq, d_model)     
    d = DecoderLayer(d_model, H, d_ff, dropout)
    
    d.eval()
    assert torch.allclose(d(v, memory), d(v, memory))
    
    d.train()
    assert not torch.allclose(d(v, memory), d(v, memory))

def test_decoder_source_padding_invariance():
    B, Tq, Tk, d_model, H, d_ff = 2, 5, 7, 16, 2, 40
    dropout = 0.0
    pad_id = 1

    layer = DecoderLayer(d_model, H, d_ff, dropout)

    y = torch.randn(B, Tq, d_model)            # English side: the same in every run
    memory = torch.randn(B, Tk, d_model)       # French side: the encoder output

    # French token IDs: sentence 0 is padded from position 4 on, sentence 1 not at all
    src_ids = torch.full((B, Tk), 5)
    src_ids[0, 4:] = pad_id
    src_mask = padding_mask(src_ids, pad_id)   # (B, 1, 1, Tk)

    # change the memory only at the padded French positions
    memory2 = memory.clone()
    pad = src_ids == pad_id                    # (B, Tk), True at padded positions
    memory2[pad] = torch.randn(int(pad.sum()), d_model)

    out1 = layer(y, memory,  src_mask=src_mask)
    out2 = layer(y, memory2, src_mask=src_mask)

    # padded French positions are only ever keys/values in cross-attention, and
    # memory is never added through a residual, so EVERY output must be unchanged
    assert torch.allclose(out1, out2)

    # counter-check: without the source mask, the padded positions do affect the output
    out3 = layer(y, memory)
    out4 = layer(y, memory2)
    assert not torch.allclose(out3, out4)

def test_decoder_cross_attention_reads_memory():
    B, Tq, Tk, d_model, H, d_ff = 2, 5, 7, 16, 2, 40
    dropout = 0.0

    layer = DecoderLayer(d_model, H, d_ff, dropout)

    y = torch.randn(B, Tq, d_model)            # English side: the same in both runs
    memory = torch.randn(B, Tk, d_model)       # French side

    # change one real French position (sentence 0, position 2), nothing else
    memory2 = memory.clone()
    memory2[0, 2] = torch.randn_like(memory2[0, 2])

    out1 = layer(y, memory)
    out2 = layer(y, memory2)

    # every English position in sentence 0 can see French position 2,
    # so every one of them should change
    for t in range(Tq):
        assert not torch.allclose(out1[0, t], out2[0, t])

    # sentence 1's memory was untouched, so its output must not change
    assert torch.allclose(out1[1], out2[1])
    

def test_decoder_sentence_independence():
    B, Tq, Tk, d_model, H, d_ff = 3, 5, 7, 16, 2, 40
    dropout = 0.0

    d = DecoderLayer(d_model, H, d_ff, dropout)
    
    v = torch.randn(B, Tq, d_model)  
    memory = torch.randn(B, Tq, d_model)  
    x = v.clone()
    x[2] = torch.randn_like(x[2])
    
    
    v_out = d(v, memory)
    x_out = d(x, memory)
    
    assert torch.allclose(v_out[:2], x_out[:2])
    assert torch.allclose(v_out[3:], x_out[3:])
    assert not torch.allclose(v_out[2], x_out[2])


       