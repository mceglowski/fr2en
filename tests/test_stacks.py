"""Tests for the Encoder and Decoder stacks: N layers plus a final LayerNorm.

The per-layer behaviour is tested in test_encoder.py and test_decoder.py. These
tests check what the *stack* adds: that the layers are separate and registered,
that the final norm is applied, and that masks and memory reach every layer.
"""

import pytest
import torch

from fr2en.layers import Decoder, Encoder
from fr2en.masks import causal_mask, padding_mask

# Small, deliberately distinct sizes (d_k = 8). Two layers, so anything that only
# goes wrong when layers are chained has a chance to show up.
N_LAYERS, D_MODEL, N_HEADS, D_FF = 2, 24, 3, 48
B, TQ, TK = 2, 5, 7
PAD_ID = 1


@pytest.fixture(autouse=True)
def seed_rng():
    torch.manual_seed(0)


def make_encoder(dropout=0.0):
    return Encoder(N_LAYERS, D_MODEL, N_HEADS, D_FF, dropout)


def make_decoder(dropout=0.0):
    return Decoder(N_LAYERS, D_MODEL, N_HEADS, D_FF, dropout)


def count_params(module):
    return sum(p.numel() for p in module.parameters())


def attention_params(d):
    return 4 * (d * d + d)


def feed_forward_params(d, d_ff):
    return 2 * d * d_ff + d_ff + d


def layer_norm_params(d):
    return 2 * d


# --------------------------------------------------------------------------
# Encoder
# --------------------------------------------------------------------------

def test_encoder_shape():
    x = torch.randn(B, TK, D_MODEL)
    assert make_encoder()(x).shape == (B, TK, D_MODEL)


def test_encoder_param_count():
    """N separate layers + one final norm. Catches a plain list (layers not
    registered) and `[layer] * n` (one layer repeated, so too few parameters)."""
    per_layer = attention_params(D_MODEL) + feed_forward_params(D_MODEL, D_FF) + 2 * layer_norm_params(D_MODEL)
    expected = N_LAYERS * per_layer + layer_norm_params(D_MODEL)
    assert count_params(make_encoder()) == expected


def test_encoder_layers_are_distinct():
    enc = make_encoder()
    assert len(enc.layers) == N_LAYERS
    assert enc.layers[0] is not enc.layers[1]
    w0 = next(enc.layers[0].parameters())
    w1 = next(enc.layers[1].parameters())
    assert w0 is not w1


def test_encoder_output_is_normalised():
    """At initialisation the final LayerNorm has scale 1 and shift 0, so each
    token's output has mean ~0 and std ~1 across d_model. A stack that forgot the
    final norm fails this."""
    x = torch.randn(B, TK, D_MODEL) * 5 + 3          # deliberately off-scale input
    out = make_encoder()(x)
    torch.testing.assert_close(out.mean(dim=-1), torch.zeros(B, TK), atol=1e-5, rtol=0)
    torch.testing.assert_close(out.std(dim=-1, correction=0), torch.ones(B, TK), atol=1e-3, rtol=0)


def test_encoder_padding_invariance():
    """Changing padded positions leaves real positions unchanged through every layer."""
    enc = make_encoder()
    ids = torch.full((B, TK), 5)
    ids[0, 4:] = PAD_ID
    mask = padding_mask(ids, PAD_ID)
    real = ids != PAD_ID

    x = torch.randn(B, TK, D_MODEL)
    x2 = x.clone()
    x2[~real] = torch.randn(int((~real).sum()), D_MODEL)

    torch.testing.assert_close(enc(x, mask)[real], enc(x2, mask)[real])

    # counter-check: without the mask, the real positions do change
    assert not torch.allclose(enc(x)[real], enc(x2)[real])


# --------------------------------------------------------------------------
# Decoder
# --------------------------------------------------------------------------

def test_decoder_shape():
    """Output length follows the English (query) side, not the French memory."""
    y = torch.randn(B, TQ, D_MODEL)
    memory = torch.randn(B, TK, D_MODEL)
    assert make_decoder()(y, memory).shape == (B, TQ, D_MODEL)


def test_decoder_param_count():
    per_layer = (
        2 * attention_params(D_MODEL)                 # self-attention + cross-attention
        + feed_forward_params(D_MODEL, D_FF)
        + 3 * layer_norm_params(D_MODEL)
    )
    expected = N_LAYERS * per_layer + layer_norm_params(D_MODEL)
    assert count_params(make_decoder()) == expected


def test_decoder_layers_are_distinct():
    dec = make_decoder()
    assert len(dec.layers) == N_LAYERS
    assert dec.layers[0] is not dec.layers[1]


def test_decoder_output_is_normalised():
    y = torch.randn(B, TQ, D_MODEL) * 5 + 3
    memory = torch.randn(B, TK, D_MODEL)
    out = make_decoder()(y, memory)
    torch.testing.assert_close(out.mean(dim=-1), torch.zeros(B, TQ), atol=1e-5, rtol=0)
    torch.testing.assert_close(out.std(dim=-1, correction=0), torch.ones(B, TQ), atol=1e-3, rtol=0)


def test_decoder_causal_through_stack():
    """Changing the last English token leaves earlier positions unchanged."""
    dec = make_decoder()
    y = torch.randn(B, TQ, D_MODEL)
    memory = torch.randn(B, TK, D_MODEL)
    tgt_mask = causal_mask(TQ)

    y2 = y.clone()
    y2[:, -1] = torch.randn_like(y2[:, -1])

    out1 = dec(y, memory, tgt_mask=tgt_mask)
    out2 = dec(y2, memory, tgt_mask=tgt_mask)
    torch.testing.assert_close(out1[:, :-1], out2[:, :-1])

    # counter-check: without the causal mask, earlier positions do change
    assert not torch.allclose(dec(y, memory)[:, :-1], dec(y2, memory)[:, :-1])


def test_decoder_source_padding_through_stack():
    """Changing memory at padded French positions changes nothing, at any position."""
    dec = make_decoder()
    y = torch.randn(B, TQ, D_MODEL)
    memory = torch.randn(B, TK, D_MODEL)

    src_ids = torch.full((B, TK), 5)
    src_ids[0, 4:] = PAD_ID
    src_mask = padding_mask(src_ids, PAD_ID)
    pad = src_ids == PAD_ID

    memory2 = memory.clone()
    memory2[pad] = torch.randn(int(pad.sum()), D_MODEL)

    torch.testing.assert_close(dec(y, memory, src_mask=src_mask), dec(y, memory2, src_mask=src_mask))

    # counter-check: without the source mask, the padded positions do leak in
    assert not torch.allclose(dec(y, memory), dec(y, memory2))


def test_decoder_reads_memory_through_stack():
    """Changing a real French position changes every English position in that sentence."""
    dec = make_decoder()
    y = torch.randn(B, TQ, D_MODEL)
    memory = torch.randn(B, TK, D_MODEL)

    memory2 = memory.clone()
    memory2[0, 2] = torch.randn_like(memory2[0, 2])

    out1, out2 = dec(y, memory), dec(y, memory2)
    for t in range(TQ):
        assert not torch.allclose(out1[0, t], out2[0, t])
    torch.testing.assert_close(out1[1], out2[1])


def test_decoder_dropout_modes():
    dec = make_decoder(dropout=0.3)
    y = torch.randn(B, TQ, D_MODEL)
    memory = torch.randn(B, TK, D_MODEL)

    dec.eval()
    torch.testing.assert_close(dec(y, memory), dec(y, memory))

    dec.train()
    assert not torch.allclose(dec(y, memory), dec(y, memory))
