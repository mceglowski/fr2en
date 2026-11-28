from fr2en.tokenizer import split_words
from fr2en.tokenizer import count_words
from fr2en.tokenizer import count_pairs
from fr2en.tokenizer import top_result
from fr2en.tokenizer import apply_merge
from fr2en.tokenizer import vocab_size

from fr2en.tokenizer import BPETokenizer

import os.path

DATADIR = "data/processed"
trainfile = "smalltrain.tsv"

desired_vocab_size = 8000




bpe = BPETokenizer()

#merge_list = bpe.train(wcounts, 2000)

fname = "trained_small_model.json"
path = os.path.join(DATADIR, fname)
if os.path.exists(path):
    print("found stored")
    bpe.load(fname)
else:
    print(f"not found {path}")
    exit()
    
    trainpath = os.path.join(DATADIR, fname)
    with open(trainpath, encoding="utf-8") as f:
        words = [word for line in f 
                      for part in line.rstrip().split("\t") 
                      for word in split_words(part)]

    wcounts = count_words(words)
    print(f"found {len(wcounts)} distinct words")

    bpe.train(wcounts, desired_vocab_size)
    bpe.save(path)
 
print(f"Done: {len(bpe.merge_list)} tokens")

s = bpe.encode("Je ne veux pas 用-他们a拍的照片 dormir avec la grande assiette!!")
z = bpe.decode(s)
