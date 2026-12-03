from fr2en.model import Transformer
from fr2en.config import Config
from fr2en.config import TINY
from fr2en.config import DEFAULT
from fr2en.masks import padding_mask

import torch
import pytest

CONF = TINY
VOCAB_SIZE = TINY.vocab_size
PAD_ID = 1

def test_model_shape():
    
    t = Transformer(CONF, VOCAB_SIZE, PAD_ID)
    
    B, Tk, Tq = 2, 7, 5

    src_ids = torch.randint(4, VOCAB_SIZE, (B, Tk))    # French:  (B, Tk)
    tgt_ids = torch.randint(4, VOCAB_SIZE, (B, Tq))    # English: (B, Tq)
  
    
    bak = t(src_ids, tgt_ids)
    assert bak.shape == torch.Size([B, Tq, VOCAB_SIZE])
    

def test_model_tied():
    
    t = Transformer(CONF, VOCAB_SIZE, PAD_ID)
    
    assert t.embedding.embedding.weight is t.output.weight

def test_model_batch_independence(): # claude written

    """A sentence pair gets the same logits whether it's run alone or padded
    inside a batch alongside a longer pair."""
    model = Transformer(CONF, VOCAB_SIZE, PAD_ID)
    model.eval()

    # pair A is the longer one; pair B is shorter on both sides
    src_a = torch.randint(4, VOCAB_SIZE, (7,))
    tgt_a = torch.randint(4, VOCAB_SIZE, (5,))
    src_b = torch.randint(4, VOCAB_SIZE, (4,))
    tgt_b = torch.randint(4, VOCAB_SIZE, (3,))

    # each pair on its own: a batch of one, no padding
    alone_a = model(src_a[None, :], tgt_a[None, :])      # (1, 5, V)
    alone_b = model(src_b[None, :], tgt_b[None, :])      # (1, 3, V)

    # both pairs together: B is padded up to A's lengths on both sides
    src = torch.full((2, 7), PAD_ID)
    tgt = torch.full((2, 5), PAD_ID)
    src[0], tgt[0] = src_a, tgt_a
    src[1, :4], tgt[1, :3] = src_b, tgt_b
    together = model(src, tgt)                           # (2, 5, V)

    assert not torch.isnan(together).any()

    # pair A: every position matches
    torch.testing.assert_close(together[0], alone_a[0])
    # pair B: its real target positions match; positions 3-4 are padding, ignored
    torch.testing.assert_close(together[1, :3], alone_b[0])
    

def test_model_causality():
    
    B, Tk, Tq = 3, 5, 7
    
    model = Transformer(CONF, VOCAB_SIZE, PAD_ID)
    model.eval()
    
    src_ids = torch.randint(4, VOCAB_SIZE, (B, Tk)) # french
    tgt_ids = torch.randint(4, VOCAB_SIZE, (B, Tq)) # english
    
    tgt2 = tgt_ids.clone()
    tgt2[:, -1] = (tgt_ids[:, -1] - 4 + 1) % (VOCAB_SIZE - 4) + 4    # a different ID, still >= 4

    out1 = model(src_ids, tgt_ids)
    out2 = model(src_ids, tgt2)
    
    assert torch.allclose(out1[:, :-1], out2[:, :-1])
    assert not torch.allclose(out1[:, -1], out2[:,-1])
    
    # test that leaving out the causal mask does affect earlier tokens
    
    src_mask = padding_mask(src_ids, PAD_ID)
    no_causal = padding_mask(tgt_ids, PAD_ID)          # deliberately NOT combined with causal_mask
    memory = model.encode(src_ids, src_mask)
    leak1 = model.output(model.decode(tgt_ids, memory, src_mask, no_causal))
    leak2 = model.output(model.decode(tgt2,    memory, src_mask, no_causal))
    assert not torch.allclose(leak1[:, :-1], leak2[:, :-1])

def test_model_parameter_count():
    model = Transformer(DEFAULT, 8004, PAD_ID)
    
    num_p = sum(p.numel() for p in model.parameters())
    print(num_p)
    assert num_p > 5_000_000
    assert num_p < 10_000_000

def test_model_train_eval_dropout():
    from dataclasses import replace
    
    model = Transformer(replace(CONF, dropout=0.3), VOCAB_SIZE, PAD_ID)
    B, Tk, Tq = 2, 7, 5

    src_ids = torch.randint(4, VOCAB_SIZE, (B, Tk))    # French:  (B, Tk)
    tgt_ids = torch.randint(4, VOCAB_SIZE, (B, Tq))    # English: (B, Tq)
  
    model.eval()
    
    assert all(not m.training for m in model.modules())
    a1 = model(src_ids, tgt_ids)
    a2 = model(src_ids, tgt_ids)
    
    assert torch.allclose(a1, a2)
    
    model.train()
    
    assert all(m.training for m in model.modules())
    a3 = model(src_ids, tgt_ids)
    a4 = model(src_ids, tgt_ids)
    
    assert not torch.allclose(a3, a4)
    
@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs Apple GPU (MPS)")
def test_model_runs_on_mps():
    
    B, Tk, Tq = 2, 7, 5
    
    model = Transformer(CONF, VOCAB_SIZE, PAD_ID)
    model.to("mps")

    src_ids = torch.randint(4, VOCAB_SIZE, (B, Tk)).to("mps")    # French:  (B, Tk)
    tgt_ids = torch.randint(4, VOCAB_SIZE, (B, Tq)).to("mps")    # English: (B, Tq)
  
    logits = model(src_ids, tgt_ids)
    assert logits.device.type == "mps"


    