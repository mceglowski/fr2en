from fr2en.tokenizer import split_words
from fr2en.tokenizer import count_words
from fr2en.tokenizer import count_pairs
from fr2en.tokenizer import top_result
from fr2en.tokenizer import apply_merge
from fr2en.tokenizer import vocab_size

from fr2en.tokenizer import BPETokenizer

file = "data/processed/smalltrain.tsv"


with open(file, encoding="utf-8") as f:
    words = [word for line in f for part in line.rstrip().split("\t") for word in split_words(part)]

wcounts = count_words(words)

print(f"found {len(wcounts)} distinct words")

bpe = BPETokenizer()

merge_list = bpe.train(wcounts)
print(f"Done: {len(merge_list)} tokens")