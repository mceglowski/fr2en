# Attention

## Queries, keys and values

In attention, every token position plays roles:

- **As a query**, it's the position *doing the looking*: "which positions have
  information relevant to me?"
- **As a key**, it's a position *being looked at*: "here's what I contain."
- **As a value**, it's the *content handed over* if it's attended to.

The score for a (query, key) pair says how relevant key *k* is to query *q*.
Each query's scores go through a softmax, and its output is a weighted average
of the values. Example: in `The cat sat down because it was tired`, the row for
the query `it` should score high at the key `cat`.

Analogy: a library catalogue — you search with a *query*, it's matched against
*keys* (index entries), you get back *values* (books). Attention is the soft
version: a weighted blend of all values instead of the single best match.

| Attention | Queries (rows) | Keys/values (columns) |
|---|---|---|
| Encoder self-attention | French positions | the same French positions |
| Decoder self-attention | English positions | the same English positions |
| Cross-attention | English positions | **French** positions (encoder output) |

Cross-attention is where translation happens: when producing `lives`, the
decoder's query should match the French key `vit`.

## Where attention sits in the model

None of the attention matrices touches the vocabulary. Only the two matrices
at the very ends of the model bridge between token IDs and vectors:

```
token ID  (an integer, 0 … V-1)
   │  EMBEDDING: lookup in a (V, d_model) table       ← vocabulary → 256
   ▼
vector (d_model = 256)  + positional encoding
   │
   │  ┌─ repeated for each encoder/decoder layer ───────────────┐
   │  │  multi-head attention: W_Q, W_K, W_V, W_O  (256 → 256)  │
   │  │  feed-forward block                        (256 → 256)  │
   │  └─────────────────────────────────────────────────────────┘
   ▼
vector (256)
   │  OUTPUT PROJECTION: (d_model, V)                 ← 256 → vocabulary
   ▼
V scores → softmax → probability of each possible next token
```

| Matrix | Shape | Where | Job |
|---|---|---|---|
| Embedding | `(V, d_model)` | very start | turn each token ID into a vector (a lookup, not a multiplication) |
| `W_Q` | `(d_model, d_model)` | inside each attention | make each token's **query**: what it's looking for |
| `W_K` | `(d_model, d_model)` | inside each attention | make each token's **key**: what it can be found by |
| `W_V` | `(d_model, d_model)` | inside each attention | make each token's **value**: what it hands over |
| `W_O` | `(d_model, d_model)` | inside each attention | mix the heads' combined outputs back into one 256-dimensional vector |
| Output projection | `(d_model, V)` | very end | score every vocabulary token as the next word |

- `d_model` (256) is the *width* of the vectors inside the model; `V` (~8,000)
  is the vocabulary size. They're unrelated numbers.
- With a shared vocabulary, the embedding and the output projection can be the
  **same matrix** (used transposed at the end): weight tying.

### What the three attention projections each do

All three start from **the same** 256-dimensional vector for each token and
produce three different versions of it, for three roles:

- **`W_Q`, the query:** "What kind of information am I looking for?" A
  pronoun's query might effectively say "I need a noun that I could refer to."
- **`W_K`, the key:** "What kind of token am I, for matching purposes?" A
  noun's key might say "I'm a noun, singular, an animal."
- **`W_V`, the value:** "If someone attends to me, what information do I pass
  along?" The noun's meaning, its gender for agreement, and so on.

Why three separate matrices instead of comparing token vectors directly?

- **What makes a token relevant isn't the same as what it should contribute.**
  A noun gets *found* because of its grammatical role (the key), but what it
  *passes along* is its meaning (the value). Separate matrices let the model
  learn those independently.
- **Relevance isn't symmetric.** "`it` should look at `cat`" doesn't mean
  "`cat` should look at `it`". With separate projections, `q_it · k_cat` can be
  large while `q_cat · k_it` is small. Using the raw vectors for both roles
  would make every score symmetric.

`W_O` then combines what the heads found into one vector for the rest of the
layer (see [multi-head-attention.md](multi-head-attention.md)).

## Every tensor, and its shape

| Tensor | Shape | One cell means… |
|---|---|---|
| `Q` | `(B, H, Tq, d_k)` | one feature of one query position |
| `K` | `(B, H, Tk, d_k)` | one feature of one key position |
| `V` | `(B, H, Tk, d_v)` | one feature of one key position's content |
| `Kᵀ` | `(B, H, d_k, Tk)` | the same values, last two dimensions swapped |
| scores = `Q @ Kᵀ` | `(B, H, Tq, Tk)` | how much one query attends to one key |
| mask | broadcasts to `(B, H, Tq, Tk)` | whether that pair is allowed |
| weights = softmax(scores) | `(B, H, Tq, Tk)` | same grid, each row summing to 1 |
| output = weights `@ V` | `(B, H, Tq, d_v)` | one feature of one query's result |

- **Feature space:** `Q`, `K`, `V`, output end in a feature width. Each row
  describes a position.
- **Score space:** scores, mask, weights end in `(Tq, Tk)`. Each cell is a
  relationship between two positions. **Masks always live in score space.**
- **Matrix multiplication:** `(…, a, b) @ (…, b, c)` → `(…, a, c)`; the shared
  inner dimension disappears and leading dimensions are batch dimensions.
- `d_k` must match between `Q` and `K`; `V`'s width (`d_v`) is independent and
  just carries through (multi-head attention usually makes them equal).
- `d_k` is the *width* of each key vector; `Tk` is *how many* keys there are.

## Why sequence length isn't fixed

None of the learned matrices has a dimension tied to sentence length.

| Symbol | Meaning | Typical value |
|---|---|---|
| `V` | vocabulary size | ~8,000 |
| `d_model` | width of each token's vector | e.g. 256 |
| `d_k` | width per head | `d_model / H`, e.g. 32 |
| `T` | positions in this batch | varies |

The vocabulary appears only at the ends: the embedding lookup `(V, d_model)` on
the way in, and the output layer `d_model → V` on the way out. The projections
`W_Q`, `W_K`, `W_V` map `d_model → d_k`. In `(T, d_model) @ (d_model, d_k)`,
`T` simply passes through — every position is multiplied by the same matrix.
The `T × T` score grid is an intermediate result, rebuilt per batch.

```python
W = torch.randn(4, 2)               # a fixed "learned" matrix: 4 → 2
(torch.randn(3, 4) @ W).shape       # (3, 2)
(torch.randn(7, 4) @ W).shape       # (7, 2): same W, different length
```

Where a maximum length *does* exist:

- **Positional encoding:** sinusoidal works for any length; a *learned*
  position table has a fixed number of rows (and rarely-seen late positions get
  trained less).
- **Memory:** the score grid grows with T², so configs usually set a `max_len`
  and drop/cut longer pairs.

## Scaled dot-product attention

The computation, per (batch, head):

1. scores = `Q @ Kᵀ`
2. divide by `√d_k`
3. masked positions → −∞
4. softmax along the **key** dimension (`dim=-1`), so each query's row sums to 1
5. output = weights `@ V`

### Why mask before the softmax

The softmax divides by the sum over the whole row. Scores `[2, 1, 0]`, last
position padding:

| | Weights | Sum |
|---|---|---|
| Mask **after** softmax (zero it out) | `[0.67, 0.24, 0]` | **0.91** |
| Mask **before** softmax (score → −∞) | `[0.73, 0.27, 0]` | **1.0** |

Masking afterwards shrinks the output by an amount that depends on how much
padding there is. Renormalising would fix it — which is exactly what masking
first with −∞ does directly.

- Use −∞ (or a large negative number), **not 0**: e^0 = 1 still gets weight.
- A row where *every* key is masked gives 0/0 = NaN. Correct masks can't
  produce one (a position always sees itself; padding is at the end), but
  recognise the symptom.

### Why divide by √d_k

- A dot product sums `d_k` terms. With components of typical size ~1, the sum's
  standard deviation grows like **√d_k** (terms partly cancel). With `d_k = 64`,
  scores are ~±8 instead of ~±1.
- The softmax is sensitive to the *spread* of its inputs: ±1 gives a soft
  distribution; ±8 gives nearly one-hot.
- A saturated softmax has **near-zero gradients**, so `W_Q`/`W_K` stop learning.
- Dividing by `√d_k` keeps scores in the softmax's responsive "dynamic range"
  regardless of head width. It sets the **starting** range, not a limit: the
  model can still learn sharp attention by growing `W_Q`/`W_K`.
- Same principle as weight initialisation and layer norm: keep values flowing
  through the network at roughly unit scale.

```python
for d in (4, 64, 512):
    q, k = torch.randn(1000, d), torch.randn(1000, d)
    print(d, (q * k).sum(dim=1).std())    # grows like √d
```

## Writing softmax for tensors

- Use tensor operations (`torch.exp`), not `math.exp` and loops.
- Reduce along one chosen `dim`, with **`keepdim=True`** so the result
  broadcasts back correctly.
- **Subtract each row's maximum from the inputs, before `exp`**, for stability
  (`exp` overflows to `inf` above ~88 in float32; `inf/inf` = NaN). This works
  because e^(z−c) = e^z·e^(−c) and the common factor cancels. Subtracting from
  the exponentials instead does *not* cancel and gives nonsense.
- `max(dim=..., keepdim=True)` returns values *and* indices; use `.values`.
- Avoid naming variables `max`/`sum` (hides the built-ins).

### The silent broadcasting trap

```python
x = torch.tensor([[1., 2., 3.], [4., 5., 6.], [7., 8., 9.]])
x / x.sum(dim=-1, keepdim=True)   # correct: each row sums to 1
x / x.sum(dim=-1)                 # wrong, and no error!
```

Without `keepdim`, the `(3,)` totals broadcast as a **row** and divide each
*column*. Because the matrix is square, nothing complains. Self-attention score
grids are square, so this bug would go unnoticed there.

"Softmax over dimension *d*" means the values along *d* form one distribution
(and *d* is the one summed away). For attention that's the **key** dimension:
check with `weights.sum(dim=-1)` being all ones.

## Testing attention

### Hand-checkable cases

Choose inputs that make the softmax trivial:

| Case | Setup | Expected | Catches |
|---|---|---|---|
| Uniform | `Q = 0` (every score 0) | each output row = average of `V` rows | softmax, weighted sum |
| Uniform + causal | `Q = 0`, causal mask | row *i* = average of `V[0..i]` | mask placement, wrong triangle |
| One visible key | mask hides all keys but key 0 | every row = `V[0]` exactly | masked keys getting weight |
| Scaling | `d_k=4`, q=`[1,0,0,0]`, k₀=`[2 ln 3,0,0,0]`, k₁=0, `V = eye(2)` | `[0.75, 0.25]` | wrong scale factor |
| Independence | different cases in different (batch, head) slots | each slot its own answer | mixing across dimensions |

- **Identity trick:** with `V = torch.eye(Tk)`, the output *is* the weights.
- **Scaling case diagnostics:** no scaling → `[0.9, 0.1]`; dividing by `d_k`
  instead of `√d_k` → about `[0.634, 0.366]`.
- Why a zero query gives uniform weights: q·k = 0 for every key; softmax of
  equal values gives each `1/Tk`; equal weights average the values.
- Pair tests with and without a mask that expect *different* outputs — if they
  ever agree, the mask isn't being applied.
- Build the expected value from the real derivation, not from the function's
  output; a wrong expected value hides bugs.

### Distinct dimension sizes

Use sizes like `B=2, H=3, Tq=4, Tk=5, d_k=6` in at least one test. When sizes
coincide, swapped dimensions don't raise errors and messages like "size 2 vs 3"
are ambiguous. With distinct sizes, every mix-up errors or gives an obviously
wrong shape, and `Tq ≠ Tk` gives a cross-attention-shaped test for free.

### Reference comparison

Compare against `F.scaled_dot_product_attention` (`import torch.nn.functional as F`)
on seeded random inputs, unmasked, with a padding mask (`Tq ≠ Tk`), and with
padding | causal (`Tq == Tk`). Pass PyTorch `~mask` — its convention is
True = allowed.

### Comparing floats

| Tool | Use for |
|---|---|
| `torch.equal` | exact-by-construction values: booleans, integers, copied data |
| `torch.allclose` | computed floats; defaults `rtol=1e-5, atol=1e-8` |
| `torch.testing.assert_close` | computed floats with dtype-appropriate tolerance (float32: ~`rtol=1.3e-6, atol=1e-5`); reports the largest difference |

- Floating-point addition isn't associative (`(0.1+0.2)+0.3 != 0.1+(0.2+0.3)`),
  so two correct implementations differ by ~1e-7 in float32.
- `allclose`'s relative tolerance gives almost no room for values near zero —
  comparing two implementations needs an explicit `atol` or `assert_close`.
- PyTorch prints 4 decimals: two tensors can *print* identically and still
  differ. Use `.tolist()` or `torch.set_printoptions(precision=10)`.
- Seed with `torch.manual_seed(n)` **inside each test** (or an autouse fixture
  in `tests/conftest.py`) so tests don't depend on each other's draws.

### Building test tensors

```python
torch.randn(2, 2, 3, 2)                                    # random
torch.arange(24, dtype=torch.float32).reshape(2, 2, 3, 2)  # recognisable values
torch.tensor([[...]], dtype=torch.float)                   # literal; nesting = batch → heads → positions → features
```

Literals of whole numbers become `int64`; use `1.` or `dtype=torch.float`.
