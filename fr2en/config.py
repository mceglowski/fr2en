"""Every hyperparameter for fr2en lives here.

Usage:

    from fr2en.config import DEFAULT, TINY

    model = Transformer(DEFAULT, ...)        # the real model
    model = Transformer(TINY, ...)           # fast, for tests and smoke runs

    from dataclasses import replace
    wider = replace(DEFAULT, d_model=384)    # a variation for an experiment

Modules should take plain numbers as constructor arguments (as
MultiHeadAttention does); only the code that *assembles* things reads a Config
and passes the values in. That keeps every module testable with arbitrary
small sizes.

Configs are frozen: values can't be changed by accident after creation. Make a
modified copy with dataclasses.replace instead.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    # --- tokenizer -------------------------------------------------------
    # Target size for BPE training (characters + merges, excluding special
    # tokens). The model should read the *actual* vocabulary size from the
    # trained tokenizer, not from here.
    vocab_size: int = 8000

    # --- model -----------------------------------------------------------
    d_model: int = 256        # width of every token vector inside the model
    n_heads: int = 8          # attention heads; d_model must divide evenly
    n_layers: int = 3         # encoder layers, and separately decoder layers
    d_ff: int = 1024          # hidden width of the feed-forward block
    dropout: float = 0.1      # applied in training mode only
    max_len: int = 64         # longest sequence, in tokens, the model accepts

    # --- training --------------------------------------------------------
    # Batch size, learning rate, warmup, label smoothing, epochs etc. will be
    # added here in the training milestone.
    seed: int = 0

    def __post_init__(self):
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {self.dropout}")
        for name in ("vocab_size", "d_model", "n_heads", "n_layers", "d_ff", "max_len"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive, got {getattr(self, name)}")

    @property
    def d_k(self) -> int:
        """Width of each attention head."""
        return self.d_model // self.n_heads


# The real model. Values are proposals; see docs or the chat for rationale.
DEFAULT = Config()

# Small enough that a full forward/backward pass takes milliseconds.
# Dimensions are deliberately all different (d_k = 8, d_ff = 48, ...) so shape
# bugs raise errors instead of silently broadcasting. Dropout is off so tests
# are deterministic.
TINY = Config(
    vocab_size=200,
    d_model=24,
    n_heads=3,
    n_layers=2,
    d_ff=48,
    dropout=0.0,
    max_len=20,
)

# Kept so existing code (BPETokenizer.train's default) keeps working; prefer
# DEFAULT.vocab_size in new code.
VOCABULARY_SIZE = DEFAULT.vocab_size
