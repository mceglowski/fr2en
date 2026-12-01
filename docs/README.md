# fr2en docs

Explainers written while building this project, collecting the concepts,
project decisions, and pitfalls worked out along the way. They describe
*what* each piece does and *why*; the code itself lives in `fr2en/`.

| Doc | Covers |
|---|---|
| [bpe-tokenizer.md](bpe-tokenizer.md) | data prep, word splitting, BPE training and encoding, vocabulary, special tokens, IDs |
| [masks.md](masks.md) | padding, the padding mask, the causal mask, shapes and broadcasting, mask conventions |
| [attention.md](attention.md) | queries/keys/values, scaled dot-product attention, softmax, scaling, testing attention |
| [multi-head-attention.md](multi-head-attention.md) | heads, weights vs results, `nn.Module`, splitting and merging heads |

## Notation used throughout

| Symbol | Meaning | Typical value here |
|---|---|---|
| `B` | batch size (sentences per batch) | e.g. 64 |
| `H` | number of attention heads | e.g. 8 |
| `T` | sequence length in tokens (after padding) | varies per batch |
| `Tq`, `Tk` | number of queries / keys in an attention call | varies |
| `V` | vocabulary size | ~8,000 |
| `d_model` | width of each token's vector inside the model | e.g. 256 |
| `d_k` | width of each head's query/key/value vectors | `d_model / H` |

## Project conventions (decided so far)

- **Masks: `True` means masked (blocked).** PyTorch is inconsistent about
  this; see [masks.md](masks.md#which-way-round-true-means-what).
- Pre-LN transformer blocks; shared French/English vocabulary.
- Special tokens live only in the tokenizer; nothing else hard-codes their IDs.
- Every hyperparameter lives in `fr2en/config.py`.
