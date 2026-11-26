import re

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
                
            elif l.isnumeric():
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