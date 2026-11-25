"""Turn the raw Tatoeba file into train/val/test splits.

Input:  data/raw/fra.txt, one pair per line: English \\t French \\t attribution
        (the fra-eng file from https://www.manythings.org/anki/, built from
        tatoeba.org; download it by hand -- see missing_raw_message()).

Output: data/processed/{train,val,test}.tsv, one pair per line, no header:
        French \\t English

What this does, in order:
  1. Drop the attribution column and reorder each pair to French -> English.
  2. Minimal cleanup: Unicode NFC, no-break spaces -> ordinary spaces,
     curly apostrophes -> ', invisible characters removed, runs of
     whitespace collapsed, ends trimmed. Nothing else (case and punctuation
     are left for the tokenizer to deal with).
  3. Drop exact duplicate pairs.
  4. Grouped split: pairs that share a sentence -- on either side -- are
     linked, and every linked group goes to the same split. That way no
     English target and no French source in val/test was seen in training.
  5. Shuffle the groups with a fixed seed and deal them out ~90/5/5.

Run:    uv run python scripts/prepare_data.py
"""

import argparse
import random
import re
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RAW = ROOT / "data" / "raw" / "fra.txt"
DEFAULT_OUT = ROOT / "data" / "processed"
DOWNLOAD_URL = "https://www.manythings.org/anki/fra-eng.zip"

# No-break and thin spaces. French typography puts one before ! ? : ;
# ("Va !"), and Tatoeba is inconsistent about which kind it uses.
ODD_SPACES = re.compile("[\u00a0\u202f\u2007\u2009]")
# Curly apostrophes -> straight, so "C’est" and "C'est" are the same word.
APOSTROPHES = re.compile("[\u2018\u2019\u02bc]")
# Zero-width spaces/joiners, word joiner, byte-order mark, soft hyphen.
INVISIBLES = re.compile("[\u200b\u200c\u200d\u2060\ufeff\u00ad]")
WHITESPACE_RUN = re.compile(r"\s+")


def missing_raw_message(raw_path: Path) -> str:
    # manythings.org refuses scripted downloads, so this step is manual.
    return (
        f"{raw_path} not found.\n"
        f"Download {DOWNLOAD_URL} in a browser, unzip it, and move fra.txt to {raw_path}"
    )


def clean(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = ODD_SPACES.sub(" ", text)
    text = APOSTROPHES.sub("'", text)
    text = INVISIBLES.sub("", text)
    return WHITESPACE_RUN.sub(" ", text).strip()


def read_pairs(raw_path: Path) -> list[tuple[str, str]]:
    """Return unique (french, english) pairs, in first-seen order."""
    pairs = {}
    with raw_path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 2:
                raise ValueError(f"{raw_path}:{line_no}: expected tab-separated fields")
            en, fr = clean(fields[0]), clean(fields[1])
            if en and fr:
                pairs[(fr, en)] = None  # dict as an ordered set
    return list(pairs)


def group_pairs(pairs: list[tuple[str, str]]) -> list[list[tuple[str, str]]]:
    """Group pairs that are connected through a shared French or English sentence.

    Union-find over sentences: each pair links its French and its English
    sentence; a group is everything reachable through such links.
    """
    parent: dict[tuple[str, str], tuple[str, str]] = {}

    def find(node):
        parent.setdefault(node, node)
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for fr, en in pairs:
        parent[find(("fr", fr))] = find(("en", en))

    groups: dict[tuple[str, str], list[tuple[str, str]]] = {}
    for fr, en in pairs:
        groups.setdefault(find(("en", en)), []).append((fr, en))
    return list(groups.values())


def split_groups(groups, val_frac: float, test_frac: float, seed: int):
    # Sort first so the result depends only on the data and the seed,
    # not on the order lines happen to appear in the raw file.
    groups = sorted(groups)
    random.Random(seed).shuffle(groups)

    total = sum(len(g) for g in groups)
    targets = {"test": test_frac * total, "val": val_frac * total}
    splits = {"train": [], "val": [], "test": []}
    for group in groups:
        for name in ("test", "val"):
            if len(splits[name]) < targets[name]:
                splits[name].extend(group)
                break
        else:
            splits["train"].extend(group)
    return splits


def write_tsv(path: Path, pairs: list[tuple[str, str]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for fr, en in pairs:
            f.write(f"{fr}\t{en}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw", type=Path, default=DEFAULT_RAW, help="raw Tatoeba file (default: %(default)s)")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT, help="where to write splits (default: %(default)s)")
    parser.add_argument("--val-frac", type=float, default=0.05, help="fraction of pairs for validation (default: %(default)s)")
    parser.add_argument("--test-frac", type=float, default=0.05, help="fraction of pairs for test (default: %(default)s)")
    parser.add_argument("--seed", type=int, default=0, help="shuffle seed (default: %(default)s)")
    args = parser.parse_args()

    if not args.raw.exists():
        parser.exit(1, missing_raw_message(args.raw) + "\n")

    pairs = read_pairs(args.raw)
    groups = group_pairs(pairs)
    splits = split_groups(groups, args.val_frac, args.test_frac, args.seed)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"{len(pairs)} unique pairs in {len(groups)} groups")
    for name, split_pairs in splits.items():
        path = args.out_dir / f"{name}.tsv"
        write_tsv(path, split_pairs)
        print(f"  {name:5s} {len(split_pairs):7d} pairs -> {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}")


if __name__ == "__main__":
    main()
