from fr2en.tokenizer import split_words
from fr2en.tokenizer import apply_merge
from fr2en.tokenizer import NUMERIC
from fr2en.tokenizer import BPETokenizer
from fr2en.tokenizer import Tokens

import re
import pytest
import os
from pathlib import Path
from collections import Counter

DATADIR = "data/processed"

CASES = [
        ("Mark my words", [" Mark", " my", " words"]),
        ("Il est né en 1990.", [" Il", " est", " né", " en", " 1", "9", "9", "0", "."]),
        ("Wait...", [" Wait", "..."]),
        ("Où est-il ??", [" Où", " est", "-", "il", " ??"]),
        ("Qu'est-ce que c'est ?" , [ " Qu'est", "-", "ce", " que", " c'est", " ?"]),
        ("« Bonjour ! »", [" «", " Bonjour", " !", " »"]),
        ('He said, "Hi."', [" He", " said", ",", ' "', "Hi", '."']),
        ('6h30', [' 6', 'h', '3', '0']),
        ('1970s, 17e:', [' 1', '9','7', '0', 's', ',', ' 1', '7', 'e', ':']),
        ('Ça fait un bail...', [' Ça', ' fait', ' un', ' bail', "..."]),
        ("Qu'est-ce que c'est que ça ?!", [" Qu'est", '-', 'ce', ' que', " c'est" , " que", " ça",  " ?!"]),
        ('"Did it hurt when you fell?" "You bet."', [' "', "Did", " it", " hurt", " when", " you", " fell",  '?"', ' "', "You", " bet", '."']),
        ("« Oui, et pas qu'un peu. »", [' «', ' Oui', ',', ' et', " pas", " qu'un", " peu", ".", " »"]),
    ]  
    

@pytest.mark.parametrize(
    ("sentence", "words"), CASES
)
def test_reassemble(sentence: str, words: list[str]):
    a = "".join(words)
    assert a == " " + sentence


@pytest.mark.parametrize(
    ("s", "expected"), CASES
)
def test_basic_split(s: str, expected: list[str]):
    a = split_words(s)
    assert a == expected


def test_empty():
    a = split_words('')
    assert a == []
    
def test_punct_only():
    a = split_words('...')
    assert a == [" ..."]

@pytest.fixture(scope="module")
def training_sentences():
    curr_path = Path(__file__)
    root = curr_path.parent.parent
    path = os.path.join(root, "data/processed/smalltrain.tsv")
    print(f"path is {path}")
    with open(path, encoding="utf-8") as f:
        return [part for line in f for part in line.rstrip().split("\t") ]
        
@pytest.fixture(scope="module")
def training_words(training_sentences):
    return [word for line in training_sentences for word in split_words(line)]
    
@pytest.fixture(scope="module")
def bpe():
    tokenizer = BPETokenizer()
    fname = "trained_small_model.json"
    curr_path = Path(__file__)
    root = curr_path.parent.parent
    path = os.path.join(root, "data/processed/", fname)
    tokenizer.load(path)
    return tokenizer
    
        
def test_no_empty_strings(training_words):
    for w in training_words:
        assert w != ''

def test_no_spaces_in_word(training_words):
    for w in training_words:
        assert ' ' not in w[1:]
            
def test_all_single_digits(training_words):
    for w in training_words:
        w = w.removeprefix(' ')
        if all(ch in NUMERIC for ch in w):
             assert len(w) == 1

def test_invariant_types(training_words):
    
    for w in training_words:
        w = w.removeprefix(' ')
        if w in NUMERIC:
            continue
        
        is_alphanum = any(l.isalpha() or l == "'" for l in w)
            
        # alphanumeric strings must only contain letters and apostrophes
        if is_alphanum:
            assert all(l.isalpha() or l == "'" for l in w)
            
        # punctuation strings must not contain a number
        else:
            assert not any(l in NUMERIC for l in w)
                
            
def test_round_trip(training_sentences):

    for l in training_sentences:
        round_trip = ''.join(split_words(l))
        assert ' ' + l == round_trip
        
def test_encode_decode_round_trip(bpe):
    for line in CASES:
        s = line[0]
        enc = bpe.encode(s)
        print(enc)
        dec = bpe.decode(enc)
        assert dec == s
        
def test_encode_unknown(bpe):
    s = "Here's a sentence with 时间 some mandarin text"
    enc = bpe.encode(s)
    dec = bpe.decode(enc)
    assert dec == "Here's a sentence with <unk><unk> some mandarin text"

def test_duplicate_merge():
    merge_me = ('a', 'a')
    table = Counter({('a', 'a', 'a'): 12, ('a', 'a', 'a', 'a') :14})
    merged = apply_merge(table, merge_me)
    assert merged == Counter({('aa','aa'): 14, ('aa', 'a'): 12})
    

def test_basic_merge():
    merge_me = ('a', 'xo')
    table = Counter({('a', 'a', 'xo'): 12, ('a', 'a', 'a', 'a') :14})
    merged = apply_merge(table, merge_me)
    assert merged == Counter({('a','a', 'a', 'a'): 14, ('a', 'axo'): 12})
    
def test_collision_merge():
    p1 = ('a', 'bo')
    p2 = ('ab' , 'o')
    table = Counter({('ab', 'o'): 12, ('a', 'bo') :14})
    merged = apply_merge(table, p1)
    merged = apply_merge(merged, p2)
    assert merged == Counter({('abo',): 26})
    
def test_encode():
    tokenizer = BPETokenizer()
    
def test_bos(bpe):
    s = "here is a sentence"
    enc = bpe.encode(s)
    tokval = bpe.id_lookup[Tokens.START]
    enc.insert(0,tokval)
    dec = bpe.decode(enc)
    assert dec == s
    
def test_eos(bpe):
    s = "here is a sentence"
    enc = bpe.encode(s)
    tokval = bpe.id_lookup[Tokens.END]
    enc.insert(2,tokval)
    dec = bpe.decode(enc)
    assert dec == "here is"
    
def test_pad(bpe):
    s = "here is a sentence"
    enc = bpe.encode(s)
    tokval = bpe.id_lookup[Tokens.PADDING]
    enc.insert(2,tokval)
    dec = bpe.decode(enc)
    assert dec == s
    
def test_decode_empty(bpe):
    v = []
    dec = bpe.decode(v)
    assert dec == ''