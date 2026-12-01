# Masks

A mask tells attention which (query, key) cells are forbidden. Forbidden scores
are set to −∞ before the softmax, so their weight becomes exactly 0. This doc
covers building the masks; applying them is in [attention.md](attention.md).

## Why padding exists

The model processes a **batch** of sentences at once, as a 2-D tensor of token
IDs with shape `(B, T)`. Tensors must be rectangular, but sentences aren't, so
short rows are filled with `<pad>` up to the longest sentence in the batch:

```
"Go."               → [ 412,    5,   0,    0,   0,  0 ]
"Il vit au Maroc."  → [  88, 1203,  97, 3051,   5,  0 ]
"Tom a 20 ans."     → [  61,   14, 340,   17, 902,  5 ]
```

(Pad ID shown as 0 for illustration; the real one comes from the tokenizer.)

Padding must then be ignored in two places:

1. **Attention:** real tokens must not attend to pad positions → the padding mask.
2. **The loss:** pad target positions must not count → the loss's ignore index.

Padding is wasted computation, so batching similar-length sentences together
(in `dataset.py`) reduces it.

### What `T` (seq_len) means

`T` is the number of positions in each row **after padding**, measured in
**tokens** (not words or characters), including `<bos>`/`<eos>` if added. It
changes from batch to batch, and source and target batches have their own
lengths (`src_len`, `tgt_len`). It isn't a parameter: read it from the tensor
(`ids.shape[1]`), which is always right even if batches are padded to a fixed
length.

## The two masks, as grids

**Encoder self-attention, sentence with 3 real tokens + 2 pads**
(✓ allowed, ✗ masked):

```
            key: 0  1  2  3  4
query 0          ✓  ✓  ✓  ✗  ✗
query 1          ✓  ✓  ✓  ✗  ✗
query 2          ✓  ✓  ✓  ✗  ✗
query 3 (pad)    ✓  ✓  ✓  ✗  ✗
query 4 (pad)    ✓  ✓  ✓  ✗  ✗
```

- **Every row is identical**: the mask depends only on the key column.
- **Pad rows aren't blocked**: their output is computed but never used (nothing
  attends to them and the loss ignores them). Only pad *keys* need masking.

**Decoder causal mask, length 4** — position *i* may see only positions ≤ *i*:

```
            key: 0  1  2  3
query 0          ✓  ✗  ✗  ✗
query 1          ✓  ✓  ✗  ✗
query 2          ✓  ✓  ✓  ✗
query 3          ✓  ✓  ✓  ✓
```

- The **diagonal is allowed** (a position sees itself). Blocking it makes row 0
  fully masked → softmax of all −∞ → NaN, which then spreads everywhere.
- It depends only on the length, not on content.
- The decoder sees the whole target during training; this mask is what stops it
  from cheating by looking at the word it's supposed to predict.

## Shapes: the one rule

Attention scores have shape `(B, H, Tq, Tk)`. A mask needs a shape that
**broadcasts** to that, and:

> **A dimension gets size 1 exactly when the mask doesn't change along it.**

| Dimension | Padding mask | Causal mask |
|---|---|---|
| batch | varies (each sentence has its own padding) | same, so **1** |
| heads | same, so **1** | same, so **1** |
| query | same, so **1** | **varies** |
| key | **varies** | **varies** |

```
padding mask:        (B, 1, 1, T)
causal mask:         (1, 1, T, T)
combined with |:     (B, 1, T, T)
```

The size-1 query dimension of the padding mask means one source padding mask
works for **both** encoder self-attention (`src_len` rows) and cross-attention
(`tgt_len` rows).

## Which mask goes where

| Attention | Queries (rows) | Keys (columns) | Mask |
|---|---|---|---|
| Encoder self-attention | French positions | same French positions | source padding |
| Decoder self-attention | English positions | same English positions | target padding **\|** causal |
| Cross-attention | English positions | French positions | source padding |

A **causal mask only makes sense when queries and keys are the same sequence**
(`Tq == Tk`). In cross-attention the whole French sentence is legitimately
available; there's nothing to hide except padding.

## Which way round: True means what?

PyTorch is inconsistent, so pick one convention and write it down.

| API | `True` means |
|---|---|
| `nn.MultiheadAttention` (`key_padding_mask`, boolean `attn_mask`) | **blocked** |
| `F.scaled_dot_product_attention` (boolean `attn_mask`) | **allowed** |
| **This project** | **masked (blocked)** |

Convert with `~mask` when calling an API with the opposite convention. A
comment that contradicts the code is the classic mask bug: you'll later decide
which cells get −∞ by reading your own convention.

### Combining masks

| Convention | Combine with | Why |
|---|---|---|
| True = masked (this project) | `\|` (OR) | a cell is masked if *either* mask blocks it |
| True = allowed | `&` (AND) | a cell is allowed only if *both* allow it |

Using the wrong one silently lets the future leak through.

- Tensor logic uses `|`, `&`, `~` — Python's `or`/`and`/`not` raise
  "Boolean value of Tensor with more than one value is ambiguous".
- `|` and `&` bind tighter than `==`: write `(ids == pad) | other`.

## Useful idioms

- `ids == pad_id` compares every element at once → boolean tensor `(B, T)`.
- Index with `None` (or `unsqueeze`) to insert size-1 dimensions.
- **Row vs column broadcasting** builds a grid in one comparison. Example — a
  padding pattern from random lengths:

  ```python
  positions[None, :] >= lengths[:, None]   # (1, T) vs (B, 1) → (B, T)
  ```

  With `T = 5`, `lengths = [3, 5]`: the row `[0..4]` is copied down, the column
  `[3, 5]` copied across, and each cell asks "is position t past sentence b's
  end?" → `[[F,F,F,T,T],[F,F,F,F,F]]`. The same pattern can build a causal mask.
- `torch.tensor(data)` builds a tensor *containing* data;
  `torch.zeros(*shape)` / `torch.ones(*shape)` build one *of a shape*.
  `torch.tensor([2, 1, 1, 9])` is a 4-element vector, not a `(2,1,1,9)` tensor.
- Avoid Python loops over tensor elements; whole-tensor operations are the idiom
  and much faster.

## Devices

Every tensor lives on a device (`"cpu"`, `"mps"`, `"cuda"`), and combining
tensors on different devices raises an error. Tensors created from scratch
(`torch.ones`) take a `device=` argument; give the causal mask one and pass the
device of the tensor it'll be combined with. Results of operations on existing
tensors (like `ids == pad_id`) land on the input's device automatically.

## Testing checklist

- Exact values on a tiny hand-made batch (`torch.equal` is right for booleans).
- Shapes asserted explicitly.
- Broadcasting test: apply the mask to dummy scores `(B, H, T, T)` and check
  −∞ lands in the right columns for **every** head and row, and nowhere in an
  unpadded sentence.
- Causal values for a small length, including an allowed diagonal; no row
  entirely masked.
- The combined decoder mask on a batch with padding.
- Masks don't need the tokenizer: hand-written IDs and a `pad_id` suffice.
