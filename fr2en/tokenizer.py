import re
from collections import Counter

NUMERIC = "0123456789" # need to define explicitly since Python definition is too broad


class BPETokenizer:
    
    def train(self, wcounts: Counter, desired_size=8000):
        self.merge_list = []
        self.vocab = set()
        for k in wcounts.keys():
            for letter in k:
                self.vocab.add(letter)
                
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
            self.vocab.add(''.join(pair))
            self.merge_list.append(pair)

        #print(f"final vocab {self.vocab}")
        self.vocab_size = len(self.vocab)
        return self.merge_list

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
    
def vocab_size(table):
    c = Counter()
    for elem in table.keys():
        for letter in elem:
            c[letter] += 1
    return len(c.keys())