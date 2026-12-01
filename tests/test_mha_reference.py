"""Compare fr2en's MultiHeadAttention against torch.nn.MultiheadAttention.

Both modules get identical weights and identical inputs; their outputs must
agree to float32 tolerance. This is a harness around the module, not part of
it: if a test here fails, the bug is in fr2en/layers.py (or in how the masks
are translated below), and the other attention tests should help locate it.

How the two modules line up:

    fr2en                       nn.MultiheadAttention
    -----                       ---------------------
    w_q.weight, w_k.weight,     in_proj_weight: the three stacked as rows,
    w_v.weight                  shape (3*d_model, d_model), order q, k, v
    w_q.bias, w_k.bias,         in_proj_bias: shape (3*d_model,)
    w_v.bias
    w_o.weight, w_o.bias        out_proj.weight, out_proj.bias

Mask conventions: fr2en uses True = masked, and so does nn.MultiheadAttention
for its boolean masks, so no inversion is needed (unlike
F.scaled_dot_product_attention). Only the shapes differ:

    fr2en padding mask (B, 1, 1, Tk)   ->  key_padding_mask (B, Tk)
    fr2en causal mask (1, 1, T, T)     ->  attn_mask (T, T)
    fr2en combined mask (B, 1, T, T)   ->  attn_mask (B*H, T, T)
"""

import pytest
import torch
from torch import nn

from fr2en.layers import MultiHeadAttention
from fr2en.masks import causal_mask, padding_mask

PAD_ID = 1


def make_pair(d_model, n_heads):
    """Return (mine, reference) with identical weights."""
    mine = MultiHeadAttention(d_model, n_heads)
    reference = nn.MultiheadAttention(d_model, n_heads, dropout=0.0, batch_first=True)
    with torch.no_grad():
        reference.in_proj_weight.copy_(
            torch.cat([mine.w_q.weight, mine.w_k.weight, mine.w_v.weight], dim=0)
        )
        reference.in_proj_bias.copy_(
            torch.cat([mine.w_q.bias, mine.w_k.bias, mine.w_v.bias], dim=0)
        )
        reference.out_proj.weight.copy_(mine.w_o.weight)
        reference.out_proj.bias.copy_(mine.w_o.bias)
    return mine, reference


def run_reference(reference, x_q, x_kv, key_padding_mask=None, attn_mask=None):
    out, _ = reference(
        x_q, x_kv, x_kv,
        key_padding_mask=key_padding_mask,
        attn_mask=attn_mask,
        need_weights=False,
    )
    return out


def fake_ids(B, T, generator=None):
    """Token IDs where each sentence has a random length >= 1 and the rest is padding."""
    lengths = torch.randint(1, T + 1, (B,), generator=generator)
    ids = torch.randint(PAD_ID + 1, 100, (B, T), generator=generator)
    ids[torch.arange(T)[None, :] >= lengths[:, None]] = PAD_ID
    return ids


SIZES = [
    # (B, Tq, Tk, d_model, n_heads): all distinct where possible
    (2, 4, 5, 12, 3),
    (3, 7, 6, 20, 5),
    (1, 3, 9, 16, 1),  # single head
]


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize(("B", "Tq", "Tk", "d_model", "H"), SIZES)
def test_self_attention_unmasked(seed, B, Tq, Tk, d_model, H):
    torch.manual_seed(seed)
    mine, reference = make_pair(d_model, H)
    x = torch.randn(B, Tq, d_model)
    torch.testing.assert_close(mine(x, x), run_reference(reference, x, x))


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize(("B", "Tq", "Tk", "d_model", "H"), SIZES)
def test_cross_attention_unmasked(seed, B, Tq, Tk, d_model, H):
    torch.manual_seed(seed)
    mine, reference = make_pair(d_model, H)
    x_q = torch.randn(B, Tq, d_model)
    x_kv = torch.randn(B, Tk, d_model)
    torch.testing.assert_close(mine(x_q, x_kv), run_reference(reference, x_q, x_kv))


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize(("B", "Tq", "Tk", "d_model", "H"), SIZES)
def test_cross_attention_padding_mask(seed, B, Tq, Tk, d_model, H):
    """Encoder-style padding on the key side, as in cross-attention."""
    torch.manual_seed(seed)
    mine, reference = make_pair(d_model, H)
    x_q = torch.randn(B, Tq, d_model)
    x_kv = torch.randn(B, Tk, d_model)
    mask = padding_mask(fake_ids(B, Tk), PAD_ID)      # (B, 1, 1, Tk)

    expected = run_reference(reference, x_q, x_kv, key_padding_mask=mask[:, 0, 0, :])
    torch.testing.assert_close(mine(x_q, x_kv, mask), expected)


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize(("B", "Tq", "Tk", "d_model", "H"), SIZES)
def test_self_attention_causal_mask(seed, B, Tq, Tk, d_model, H):
    torch.manual_seed(seed)
    mine, reference = make_pair(d_model, H)
    x = torch.randn(B, Tq, d_model)
    mask = causal_mask(Tq)                            # (1, 1, T, T)

    expected = run_reference(reference, x, x, attn_mask=mask[0, 0])
    torch.testing.assert_close(mine(x, x, mask), expected)


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize(("B", "Tq", "Tk", "d_model", "H"), SIZES)
def test_self_attention_causal_and_padding(seed, B, Tq, Tk, d_model, H):
    """The decoder self-attention mask: target padding | causal."""
    torch.manual_seed(seed)
    mine, reference = make_pair(d_model, H)
    x = torch.randn(B, Tq, d_model)
    mask = padding_mask(fake_ids(B, Tq), PAD_ID) | causal_mask(Tq)   # (B, 1, T, T)
    assert mask.shape == (B, 1, Tq, Tq)

    # nn.MultiheadAttention wants a per-(batch, head) mask stacked as (B*H, T, T)
    per_head = mask.expand(B, H, Tq, Tq).reshape(B * H, Tq, Tq)
    expected = run_reference(reference, x, x, attn_mask=per_head)
    torch.testing.assert_close(mine(x, x, mask), expected)


def test_weights_were_copied():
    """Guards the harness itself: the copy must make the two modules agree."""
    torch.manual_seed(0)
    mine, reference = make_pair(12, 3)
    x = torch.randn(2, 4, 12)
    fresh = nn.MultiheadAttention(12, 3, batch_first=True)   # different random weights
    assert not torch.allclose(mine(x, x), run_reference(fresh, x, x))
    torch.testing.assert_close(mine(x, x), run_reference(reference, x, x))
