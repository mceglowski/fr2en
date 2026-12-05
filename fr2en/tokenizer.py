from collections import Counter
import json 
from enum import StrEnum
from fr2en.config import VOCABULARY_SIZE


NUMERIC = "0123456789" # need to define explicitly since Python definition is too broad

class Tokens(StrEnum):
    UNKNOWN = "<unk>"
    PADDING = "<pad>"
    START   = "<bos>"
    END     = "<eos>"
        
class BPETokenizer:
    
    def __init__(self):
        self.merge_list = []
        self.ordered_vocab = []
        self.id_lookup = {}
        self.memoized_merge = {}
        self.vocab = set()
        
    def save(self, filename):
        # TODO check file already exists
        data = {
                'ordered_vocab' : self.ordered_vocab,
                'merge_list' : self.merge_list
                }
        
        with open(filename, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=4, ensure_ascii=False)
    
            
    def load(self, filename):
        data = {}
        self.reset()
        with open(filename, "r", encoding="utf-8") as f:
           data = json.load(f)
        
        # json stores a list, we want tuples
        ml = data['merge_list']
        for m in ml:
            self.merge_list.append(tuple(m))
        
        self.ordered_vocab = data['ordered_vocab']
        self.id_lookup = {}
        for index, tok in enumerate(self.ordered_vocab):
            self.id_lookup[tok] = index
     
    def pad_id(self):
        if not len(self.ordered_vocab):
            raise ValueError("tokenizer has no vocabulary loaded")
        return self.id_lookup[Tokens.PADDING]     
      
    def bos_id(self):
        if not len(self.ordered_vocab):
            raise ValueError("tokenizer has no vocabulary loaded")
        return self.id_lookup[Tokens.START]   
    
    def eos_id(self):
        if not len(self.ordered_vocab):
            raise ValueError("tokenizer has no vocabulary loaded")
        return self.id_lookup[Tokens.END]   
          
    def vocab_size(self):
        return len(self.ordered_vocab)  
        
    def train(self, wcounts: Counter, desired_size=VOCABULARY_SIZE):
        
        self.reset()
    
        for k in wcounts.keys():
            for letter in k:
                self.vocab.add(letter)
        
        # add special tokens 
        for t in Tokens:
            self.ordered_vocab.append(t)
        
        # add base vocabulary
        for k in sorted(self.vocab):
            self.ordered_vocab.append(k)
        
        print(len(self.vocab))
        while len(self.vocab) < desired_size:
        
            pairs   = count_pairs(wcounts)
            (pair, cnt) = top_result(pairs)
            
            #TODO stop if the count is one
            if cnt == 1:
                print(f"reached single tokens, ending")
                break
                
            if not len(self.vocab) % 200:
                print(f"what: <<{pair}>> {cnt} vocab: {len(self.vocab)}")
            wcounts = apply_merge(wcounts, pair)
            
            tok  = ''.join(pair)
            if tok not in self.vocab:
                self.vocab.add(tok)
                self.ordered_vocab.append(tok)
                
            self.merge_list.append(pair)

        for index, tok in enumerate(self.ordered_vocab):
            self.id_lookup[tok] = index
            
        return self.merge_list
    
    def reset(self):
        self.merge_list = []
        self.ordered_vocab = []
        self.id_lookup = {}
        self.memoized_merge = {}
        
    
    def decode(self, tokens):
        out = []
        for id in tokens:
            tok = self.ordered_vocab[id]
            if tok == Tokens.START or tok == Tokens.PADDING:    
                pass
            elif tok == Tokens.END:
                break
            else:
                out.append(tok)
            
        bak = ''.join(out)
        #assert bak[0] == ' '
        return bak[1:]
            
    def encode(self, text):
        words = split_words(text)
        encoded = []
        for w in words:
            nw = tuple(w)
            
            if w in self.memoized_merge:
                nw = self.memoized_merge[w]
            else:
                for pair in self.merge_list:
                    if pair[1] in nw: # pair[1] to avoid initial space, which matches many
                        nw = merge_word(nw, pair)                
            encoded.append([x for x in nw])
        
        out = []
        for merged in encoded:
            idlist = [self.get_id(tok) for tok in merged]
            for id in idlist:
                out.append(id)
        return out
        
    def get_id(self, tok):
        if tok in self.id_lookup:
            return self.id_lookup[tok]
        else: 
            return self.id_lookup[Tokens.UNKNOWN]
            

def split_words(sentence: str) -> list[str]:
    
    words = sentence.split()
    out = []
    
    # Il est ,, né en 1990.
    
    for tok in words:
        curr = ' '
        prevchar = 'null'
        for l in tok:
            
            # alpha/apostrophe case
            if l.isalpha() or l == "'":
                if prevchar not in ['alpha', 'null']:
                    out.append(curr)
                    curr = ''
                prevchar = 'alpha'
                curr += l
                
            elif l in NUMERIC:
            # numeric case
                if prevchar == 'null':
                    out.append(curr + l)
                else:
                    out.append(curr)
                    out.append(l)
                prevchar = 'number'
                curr = ''
                
            else:
                if (prevchar != 'other'):
                    if len(curr):
                        out.append(curr)
                    # prepend a space to punctuation runs if they are standalone
                    if (prevchar == 'null'):
                        curr = ' '
                    else:
                        curr = ''
                curr += l
                
                prevchar = 'other'
                
        out.append(curr)
    return list(filter(lambda x: x != ' ' and x != '', out))

def count_words(words):
    return Counter([tuple(x) for x in words])
    
def count_pairs(wcounts: Counter) -> Counter:
    pair_count = Counter()
    for word, weight in wcounts.items():
        pairs = list(zip(word, word[1:]))
        for p in pairs:
            pair_count[p] += weight
    return pair_count 

def apply_merge(table: Counter, pair):
    new_table = Counter()
    for word, count in table.items():
        merged = merge_word(word, pair)
        new_table[merged] += count
    return new_table
        
def merge_word(word, pair):

    new_word = []
    assert type(pair) is tuple
    
    # short circuit failures
    if pair[0] not in word:
        return word

    i = 0    
    while i < len(word):        
        if i+1 == len(word): 
            new_word.append(word[i])
            break
                    
        candidate = tuple([word[i] , word[i+1]])
        if candidate == pair:
            new_word.append(''.join(pair))
            i += 2
        else:
            new_word.append(word[i])
            i += 1
    return tuple(new_word)

    
def top_result(table):
    lowest = min(table.items(), key=lambda kv: (-kv[1], kv[0]))
    lstring = lowest[0]
    val     = lowest[1]
    return lstring, val
    
