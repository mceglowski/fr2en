# BPE tokenizer

The tokenizer turns a sentence into a list of integer IDs and back. This
project uses **byte-pair encoding (BPE)** over a shared French + English
vocabulary, trained only on the training split.

## Upstream: data preparation

`scripts/prepare_data.py` runs once and produces `data/processed/{train,val,test}.tsv`
(`French \t English`, no header). Everything downstream reads those files.

- **Minimal cleanup:** Unicode NFC, no-break/thin spaces → plain spaces,
  curly apostrophes (`’ ‘ ʼ`) → `'`, invisible characters removed, whitespace
  collapsed. Case and punctuation are left to the tokenizer.
- **Grouped split (~90/5/5, seeded):** pairs that share a sentence on *either*
  side are linked, and each linked group goes to one split. Tatoeba often has
  one sentence with several translations; without grouping, val/test would
  contain sentences seen in training and scores would be inflated.
- **The tokenizer learns only from `train.tsv`**, so val/test stay unseen.
- Sentences typed into `translate.py` later must go through the same cleanup.

## Step 1: splitting text into words

BPE never merges across word boundaries, so text is first split into words.

### Project decisions

A space is prepended to every sentence, then each character falls into one class:

| Class | Characters | Forms words by |
|---|---|---|
| word | letters + `'` | maximal runs (`l'homme`) |
| digit | `0`–`9` only | one character each |
| punctuation | anything that isn't a letter, digit, `'` or space | maximal runs (`...`, `?!`) |
| space | ` ` | attaching to the *following* word |

Defining punctuation as "everything else" means unseen characters (`«`, `€`,
`°`) are handled automatically. Case is kept.

Note: Python's `str.isdigit()` / `isnumeric()` are broader than `0`–`9`
(they accept `₂`, `½`); the project uses an explicit `"0123456789"`.

### Expected splits (quotes show the spaces)

| Input | Words |
|---|---|
| `Go!` | `" Go"` `"!"` |
| `Va !` | `" Va"` `" !"` |
| `Qu'est-ce que c'est ?` | `" Qu'est"` `"-"` `"ce"` `" que"` `" c'est"` `" ?"` |
| `Wait...` | `" Wait"` `"..."` |
| `Il est né en 1990.` | `" Il"` `" est"` `" né"` `" en"` `" 1"` `"9"` `"9"` `"0"` `"."` |
| `« Bonjour ! »` | `" «"` `" Bonjour"` `" !"` `" »"` |
| `He said, "Hi."` | `" He"` `" said"` `","` `' "'` `"Hi"` `'."'` |

### Consequences worth knowing

- **Lossless:** every character lands in exactly one word, so
  `"".join(words) == " " + sentence`. This round trip is the single best test.
- The space before a number goes on its first digit (`" 1"`, then `"9"`…), so
  `" 1"` and `"1"` are different tokens — just like `" homme"` vs `"homme"`
  after `l'`.
- `!` and ` !` are different tokens (French puts a space before `!`).
- Mixed punctuation runs become one word (`."`, `?»`).
- Edge apostrophes stick to words: `" boys'"`, `" 'Hello'"`.

## Step 2: learning merges

### The algorithm

1. Count word frequencies in the training text, and represent each distinct
   word as a **tuple of symbols**, initially its characters.
2. Count every adjacent pair of symbols, weighted by word frequency.
3. Merge the **single most frequent pair** everywhere, add the joined string to
   the vocabulary, and record the pair in an **ordered merge list**.
4. **Recount** and repeat until the vocabulary reaches the target size (or the
   best pair occurs only once).

Two common misconceptions: BPE merges **pairs** (not trigrams), and it merges
**one pair at a time, then recounts** (not the top N at once). Long tokens
appear because merged symbols get merged again (`e`+`s` → `es`, then
`es`+`t` → `est`).

### Why you must recount after every merge

Words and counts: `low`×5, `lower`×2, `newest`×6, `widest`×3.

- Top pairs: `e s` = 9, `s t` = 9, `w e` = 8 (newest 6 + lower 2).
- Merge `e s` → `es`. `newest` becomes `n e w es t`.
- Now `w e` has dropped from **8 to 2**: the `e` in "newest" went into `es`.
  Taking the top 3 pairs up front would have made a merge that's no longer
  justified.
- Meanwhile `es t` = 9, so the next merge is `est`.

### Ties

`e s` and `s t` were tied above. Choose an explicit tie-break (this project:
higher count, then alphabetically smaller pair) so the merge list doesn't
depend on the order the data happened to be read in.

### Pairs are tuples of symbols, never joined strings

After merges, symbols are multi-character, so pairs must be pairs of
*symbols*, not 2-character slices of the word string. And never identify a
pair by its joined string: `("n", "ew")` and `("ne", "w")` both join to
`"new"` but are different merges.

## Step 3: encoding new text

Split into words, split each word into characters, **replay the merges in the
order they were learned**, then map tokens to IDs.

### Why the order matters

A string can usually be split into vocabulary tokens in more than one way, and
the merge order picks one. Suppose merges were learned as 1. `b c` → `bc`,
2. `a b` → `ab`. Vocabulary: `{a, b, c, d, bc, ab}`. Encode `abc`:

| Method | Result |
|---|---|
| Replay merges in order | `a b c` → `a bc` (merge 2 can't apply) → **`[a, bc]`** |
| Greedy longest match | **`[ab, c]`** |

Both use valid tokens, but training data was encoded the first way. What
matters is **consistency**: the same procedure must encode training data,
val/test, and anything translated later. (WordPiece, used by BERT, does use
greedy longest-match — consistently everywhere. It's just not BPE.) So the
ordered merge list *is* the tokenizer.

### The consistency test

During training you keep a word table that ends with the final segmentation of
every training word. `encode()` computes the same thing a different way
(replaying from scratch). For every training word, they must agree. This
catches overlapping-pair conventions (`a a a` with merge `a a` → `aa a`),
merges applied to only the first occurrence, and merges saved out of order.

## The vocabulary

The vocabulary is a **set of strings**: every base character, the joined
string of every merge, and the special tokens. So its size is **at most**
base + merges + specials:

- Two different merges can produce the same string (`(" to", "ut")` and
  `(" tou", "t")` both give `" tout"`) — the second adds a rule but no token.
- Tokens that disappear from the training table (e.g. ` touj`, consumed into
  ` toujours`) **stay in the vocabulary**: encoding new text can stop partway
  (a typo like ` toujou`) and needs them; base characters must always stay so
  new text can contain them.

Stop training when `len(vocab)` reaches the target, rather than doing arithmetic.

### Choosing the size (~8,000)

- **Parameters:** each token is a row in the embedding matrix. 8,000 × 256 ≈ 2M
  parameters — a large share of a 5–10M model. With a shared vocabulary you can
  *tie* the source embedding, target embedding and output layer into one
  matrix, keeping that cost at ~2M.
- **Data:** with ~216k pairs, a much larger vocabulary leaves many rare tokens
  the model sees too rarely to learn.
- **Too small** (say 2k) makes sequences longer and words harder to assemble.
- Reasonable range for this setup: ~4k–16k. The value lives in `config.py`.

## Special tokens

| Token | Purpose |
|---|---|
| `<pad>` | fills short rows so a batch is rectangular (see [masks.md](masks.md)) |
| `<unk>` | stands in for characters never seen in training |
| `<bos>` | start signal the decoder conditions its first prediction on |
| `<eos>` | the model outputs it to say the sentence is finished |

- Represent them as **reserved strings** (`"<pad>"` etc.). A `StrEnum` gives
  readable names whose members *are* strings: JSON writes them as strings, and
  `Tokens.UNKNOWN == "<unk>"` with equal hashes, so lookups still work after a
  save/load round trip. A plain `Enum` breaks both.
- **They can't collide with real text:** word splitting turns `<unk>` into
  `<`, `unk`, `>`, and BPE never merges across words.
- Other modules (masks, loss, decoding) ask the tokenizer for `pad_id` etc.;
  nothing hard-codes the IDs.

## Token IDs must be deterministic

A Python `set` of strings iterates in a **different order in every process**
(string hashing is randomised). Assigning IDs with `enumerate(vocab_set)` would
give a model trained today garbage IDs tomorrow. Build the order from stable
things: special tokens, then sorted base characters, then merged tokens in
merge order (skipping strings already present). The ID is the list index.

## The encode/decode contract

- `encode(str) -> list[int]`: **one flat list per sentence.** Batches are 2-D
  tensors, and model output is flat. Word boundaries are already carried by the
  leading spaces, so no nesting is needed.
- `decode(list[int]) -> str`: join token strings and strip the one leading
  space. It should handle real model output gracefully: skip `<pad>`/`<bos>`,
  stop at `<eos>`, cope with an empty list or a missing leading space (use
  `removeprefix(" ")`, not an `assert`).
- Adding `<bos>`/`<eos>` around target sentences and padding batches happen
  when building training batches, not inside `encode`.

## Saving and loading

JSON only knows a few types:

| Python | Becomes in JSON | Comes back as |
|---|---|---|
| `dict` with string keys | object | `dict` |
| `list` | array | `list` |
| `tuple` | array (silently) | **`list`** |
| `set` | **error** | — |
| `dict` with integer keys | object, keys turned into strings | `dict` with **string** keys |
| `Enum` member | **error** | — |
| `StrEnum` member | string | plain `str` |

Save only what can't be derived: the **token list in ID order** and the
**merge list** (convert pairs back to tuples on load). Lookups (token → ID) and
sets are rebuilt on load; storing derived copies invites them drifting apart.
Use `encoding="utf-8"` (and `ensure_ascii=False` for a readable file), and let
the *caller* choose the path — the library opens exactly what it's given.

## Speed notes

- Naive training recounts every pair after every merge (~0.1 s per merge on the
  full split; ~15 min for 8k merges). Optimisation: a merge only changes pair
  counts for words containing that pair, so update those incrementally.
- Naive encoding loops over every merge for every word. Cheap fix: cache each
  word's result (words repeat — ~1.5M occurrences, ~49k distinct). Faster:
  rank merges by position and repeatedly apply the lowest-ranked pair present.
- Get it correct first, then optimise with the tests as a safety net.

## Testing checklist

- Exact splits for a table of tricky sentences (parametrized).
- Round trip `"".join(split(s)) == " " + s` over all of `train.tsv`.
- Invariants over all training words: no empty words; spaces only at position
  0; each word (minus its space) is purely one class; digit words have length 1.
- Merges: overlapping pairs, multiple occurrences, colliding tables.
- A tiny hand-worked training corpus (`low/lower/newest/widest`).
- Training table == `encode()` for every training word.
- `decode(encode(s)) == s` over real val sentences; unknown characters → `<unk>`.
- Save → load → identical encodings (use pytest's `tmp_path`).
- Tests should not depend on generated files; train a tiny tokenizer in a fixture.
