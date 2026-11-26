from fr2en.tokenizer import split_words
from fr2en.tokenizer import count_words
from fr2en.tokenizer import count_pairs
from fr2en.tokenizer import top_result
from fr2en.tokenizer import apply_merge


file = "data/processed/smalltrain.tsv"


with open(file, encoding="utf-8") as f:
    words = [word for line in f for part in line.rstrip().split("\t") for word in split_words(part)]

wcounts = count_words(words)

print(f"found {len(wcounts)} distinct words")

for i in range(1,1000):
    pairs   = count_pairs(wcounts)
    (pair, cnt) = top_result(pairs)
    print(f"what: <<{pair}>> {cnt} {len(pairs)}")
    if len(pairs) > 8000:
        break
    wcounts = apply_merge(wcounts, pair)
