# Multi-head attention

Scaled dot-product attention (see [attention.md](attention.md)) is one kind of
looking. Multi-head attention runs **several attentions in parallel, each with
its own learned projections**, so different heads can learn different
relationships — word alignment between languages, verb–subject agreement,
what a pronoun refers to.

It costs about the same as one big attention because the heads **split**
`d_model` between them: with `d_model = 256` and 8 heads, each head works with
`d_k = 32`.

## Weights versus results

"The query matrix" can mean two different things:

| | Name | Shape | What it is |
|---|---|---|---|
| **Weights** | `W_Q` | `(d_model, d_k)` | learned and stored; the same for every batch |
| **Result** | `Q` | `(T, d_k)` | computed fresh per batch; one row per position |

`W_Q` has no position axis: its rows correspond to a token vector's features,
its columns to the query's features. **Every position is multiplied by all of
`W_Q`**, so a one-token sentence uses every part of the weights. Sentence
length decides only *how many* positions are processed, never *which parts* of
the weights are involved.

(What *is* tied to positions is the positional encoding — with learned position
embeddings, rarely-seen late positions get trained less.)

## `nn.Module` basics

- Subclass `nn.Module`; call `super().__init__()` first in `__init__`.
- Create learned pieces as **attributes** in `__init__` (e.g. an `nn.Linear`).
  Assigning a module to an attribute registers its weights, so the optimiser
  and save/load can find them.
- Put the computation in `forward(self, ...)`, and call the module as
  `mha(x, ...)`, not `mha.forward(x, ...)`.
- `nn.Linear(d_in, d_out)` is a learned matrix plus bias applied to the **last**
  dimension; leading dimensions pass through.
- `torch.nn.functional` (imported as `F`) holds the stateless function versions;
  `torch.nn` holds module versions that own weights.

## The design

**Inputs:** query input `x_q` of shape `(B, Tq, d_model)`, key/value input
`x_kv` of shape `(B, Tk, d_model)`, and a mask. No heads dimension yet —
creating it is this module's job. Self-attention passes the same tensor twice;
cross-attention passes the decoder state and the encoder output.

**Learned parameters:** four `nn.Linear(d_model, d_model)` layers: `W_Q`,
`W_K`, `W_V`, and the output projection `W_O`.

**Shapes through the forward pass:**

```
x_q (B, Tq, d_model)      x_kv (B, Tk, d_model)
   │ W_Q                      │ W_K, W_V
q  (B, Tq, d_model)        k, v (B, Tk, d_model)
   │ split into heads
q  (B, H, Tq, d_k)         k, v (B, H, Tk, d_k)
   │ scaled dot-product attention (with mask)
out (B, H, Tq, d_k)
   │ merge heads
out (B, Tq, d_model)
   │ W_O
out (B, Tq, d_model)
```

## Every head sees everything

Each head sees **all the tokens**, and every head reads **all `d_model`
features** of each token. What's divided among the heads is only the size of
the space each head *compares* in.

With `d_model = 256` and 8 heads, `W_Q` is one `(256, 256)` matrix, but its 256
output columns form 8 groups of 32: columns 0–31 produce head 0's query,
columns 32–63 head 1's, and so on. **Each column is a learned combination of
all 256 input features**, so in effect every head has its own `(256, 32)`
projection that reads the whole token vector:

```
token vector (256 features) ──W_Q, head 0 (256×32)──▶ head 0's query (32)
                            ──W_Q, head 1 (256×32)──▶ head 1's query (32)
                            ...
```

One big `(256, 256)` matrix followed by the head split computes exactly the
same thing as 8 separate `(256, 32)` matrices; it's just the efficient way to
do all 8 in one multiplication. The same holds for `W_K` and `W_V`. Each head
learns *which 32 combinations* of the input features matter for the
relationship it tracks.

### Why not give every head the full 256?

You could: per-head `(256, 256)` projections, a concatenated output of
8 × 256 = 2,048 features, and `W_O` mapping that back to 256. It works, but
costs about 8× the parameters and computation in the projections. Choosing
`d_k = d_model / H` keeps multi-head attention at roughly the cost of one
256-dimensional attention. The bet is that several narrow comparisons beat one
wide one: a single softmax focuses each query on one pattern, while 8 heads can
focus on 8 (e.g. a word's subject *and* its neighbour, each sharply).

The trade-off: with very many heads, each `d_k` gets so small a head may not be
able to express the comparison it needs (Bhojanapalli et al., 2020, *Low-Rank
Bottleneck in Multi-head Attention Models*). At this scale, 256 / 8 = 32 per
head is a common choice; 4 heads (64 each) or 16 (16 each) trade the number of
patterns against the richness of each — a reasonable hyperparameter experiment.

### Do heads learn different things?

There's no explicit mechanism forcing it — no loss term rewards diversity.

- **Random initialisation breaks the symmetry**, and it's essential: heads
  started with identical weights would get identical gradients and stay
  identical forever (true of neurons in any layer, too).
- **The shared objective loosely encourages complementary roles:** the gradient
  to each head reflects how much it could reduce the *remaining* loss given
  what the other heads provide, so a duplicate head tends to drift toward
  whatever is still unexplained. A tendency, not a guarantee.
- **In practice:** trained translation models show some clearly specialised
  heads (previous/next token, syntactic relations, rare words) and many
  redundant ones that can be pruned with little loss (Voita et al., 2019;
  Michel et al., 2019). Explicit diversity penalties (Li et al., 2018) gave
  modest gains and never became standard.
- To see it in this model: once trained, plot each head's `Tq × Tk` attention
  weights for a few sentences; alignment-following heads (`vit` ↔ `lives`) and
  positional heads are usually easy to spot.

## The trap: splitting and merging heads

Splitting takes **two** steps:

1. Reshape `(B, Tq, d_model)` → `(B, Tq, H, d_k)`: each token's `d_model`
   features are cut into `H` consecutive chunks of `d_k`.
2. Swap dimensions 1 and 2 → `(B, H, Tq, d_k)`.

Reshaping straight to `(B, H, Tq, d_k)` gives the right *shape* but scrambles
the data: a reshape refills the new shape by reading numbers in stored order
(token 0's features, then token 1's…), so one head's "position" would contain
pieces of different tokens. No error — attention just computes nonsense. This
is the classic silent multi-head bug. Try both on an `arange` tensor and compare.

Merging is the reverse: swap dimensions 1 and 2 back, then reshape to
`(B, Tq, d_model)`. After a `transpose`, memory is no longer laid out in order
and `.view()` refuses; use `.contiguous().view(...)` or `.reshape(...)`.

### Rearranging versus repeating

| Operation | What it does | Element count |
|---|---|---|
| `reshape(...)` / `view(...)` | rearranges the same elements into a new shape | must stay the same |
| `expand(...)` | repeats size-1 (or missing leading) dimensions, without copying | grows, virtually |
| `repeat(...)` | repeats the data, making real copies | grows, really |

- Changing how the same numbers are arranged → `reshape`/`view`.
- "Use this same thing for every batch item and head" → `expand`.
- Splitting `d_model` into `H × d_k` keeps every number: it's a reshape.

## Smaller decisions

- **Assert `d_model % H == 0`** in `__init__`, so a bad config fails immediately.
- **Keep the biases** (the `nn.Linear` default); `nn.MultiheadAttention` has them too.
- **Keep `W_Q`, `W_K`, `W_V` as separate layers.** PyTorch packs them into one
  `in_proj_weight` of shape `(3·d_model, d_model)`; the comparison harness
  handles the slicing.
- **No dropout yet.** It makes outputs random; add it in the model milestone
  along with `train()`/`eval()` modes.
- `d_model` and the number of heads come from `config.py`; the module takes
  them as constructor arguments.
- Mask convention stays True = masked; `nn.MultiheadAttention` also uses
  True = blocked for its boolean masks.

## Tests that need no reference implementation

- **Shapes** with distinct sizes (e.g. `B=2, Tq=4, Tk=5, d_model=12, H=3`), for
  both self-attention- and cross-attention-shaped inputs: output is always
  `(B, Tq, d_model)`.
- **Masking really hides things:** changing the input at a *padded* key
  position must not change the output at all; with a causal mask, changing a
  *later* token must not change earlier positions' outputs. These check
  behaviour rather than numbers, and would catch a scrambled split.
- **Divisibility:** `pytest.raises` confirms `d_model = 10, H = 3` is rejected.

Behaviour tests should include a **counter-check** proving the test *can* fail:
without the mask, the change at the masked position must alter the output; with
a causal mask, the last position must change. Otherwise a module that ignored
its input would pass.

## The comparison harness

`tests/test_mha_reference.py` copies identical weights into `MultiHeadAttention`
and `nn.MultiheadAttention`, runs both on the same inputs and masks, and checks
the outputs agree with `torch.testing.assert_close`.

### How the weights line up

| fr2en | `nn.MultiheadAttention` |
|---|---|
| `w_q.weight`, `w_k.weight`, `w_v.weight` | `in_proj_weight`: the three stacked as rows, shape `(3·d_model, d_model)`, order q, k, v |
| `w_q.bias`, `w_k.bias`, `w_v.bias` | `in_proj_bias`, shape `(3·d_model,)` |
| `w_o.weight`, `w_o.bias` | `out_proj.weight`, `out_proj.bias` |

`nn.Linear` stores weights as `(out_features, in_features)`, and so does
PyTorch's packed matrix, so copying needs `torch.cat` but no transposes.
Copies happen inside `torch.no_grad()` with `.copy_()`. The reference is built
with `dropout=0.0` and `batch_first=True` (its default layout is `(T, B, d_model)`).

### How the masks translate

`nn.MultiheadAttention`'s boolean masks also mean **True = masked**, so no `~`
is needed (unlike `F.scaled_dot_product_attention`). Only the shapes differ:

| fr2en mask | Shape | `nn.MultiheadAttention` argument | Shape |
|---|---|---|---|
| padding | `(B, 1, 1, Tk)` | `key_padding_mask` | `(B, Tk)` |
| causal | `(1, 1, T, T)` | `attn_mask` | `(T, T)` |
| padding \| causal | `(B, 1, T, T)` | `attn_mask`, one per (sentence, head) | `(B·H, T, T)` |

### What it covers

| Test | Setup |
|---|---|
| self-attention, unmasked | `Tq == Tk` |
| cross-attention, unmasked | `Tq ≠ Tk` |
| cross-attention + padding mask | padding on the key side |
| self-attention + causal mask | decoder without padding |
| self-attention + causal \| padding | the real decoder mask |
| harness check | other weights disagree; copied weights agree |

Each runs over three size configurations (distinct dimensions, plus a
single-head case) and five seeds.

### Checking that the harness can fail

Swapping in the classic broken split (reshaping straight to `(B, H, T, d_k)`)
made 51 of 76 comparisons fail. The 25 that still passed were exactly the
single-head cases, where the broken split happens to be equivalent — the
concrete reason behaviour tests need several heads. The behaviour tests in
`test_attention.py` caught the same bug independently. A test suite you've
never seen fail is a test suite you can't fully trust; deliberately breaking
the code once is a cheap way to find out.

## Building it in small steps

The order that worked:

1. Explore `nn.Linear` in IPython: output shape = input shape with the last
   dimension replaced; weights stored `(out, in)`; parameters = `in·out + out`.
2. Write a toy `nn.Module`; see that layers stored in a plain list aren't
   registered (use `nn.ModuleList`).
3. Explore the split on an `arange` tensor with distinct sizes; see why the
   direct reshape is wrong and when `view` fails after `transpose`.
4. Write `split` and `merge` as standalone functions with round-trip and
   content tests (including merging a fresh, contiguous tensor).
5. Assemble the module: shape tests, parameter count `4·(d_model² + d_model)`,
   rejected configurations.
6. Behaviour tests for padding and causal masking, with counter-checks.
7. Hyperparameters into `config.py`.
8. The comparison harness.

## Questions to check your understanding

1. With `d_model = 256` and 8 heads, what is `d_k`, and how many learned
   parameters does the module have (each `nn.Linear` has a bias)?
2. Why split `d_model` among the heads rather than giving every head the full
   256 dimensions?
