# train a 
from collections import Counter
from fr2en.tokenizer import BPETokenizer
from fr2en.model import Transformer
from fr2en.config import DEFAULT
import torch    
from dataclasses import replace
from fr2en.train import compute_loss

def pad(ss, pad_id):
    longest = max(len(t) for t in ss)
    out = []
    for s in ss:
        padded = s + [pad_id] * (longest - len(s))
        out.append(padded)
    return out
    
def build():
    src, tgt_in, tgt_out = build_tiny_batch()
    tok = get_tokenizer()
    
    src = torch.tensor(src)
    tgt_in = torch.tensor(tgt_in)
    tgt_out = torch.tensor(tgt_out)
    
    model = Transformer(replace(DEFAULT, dropout=0.0), tok.vocab_size(), tok.pad_id())

    B = 9
    Tq = tgt_in.shape[1]

    assert Tq == 14
    logits = model(src, tgt_in)
    loss = compute_loss(logits, tgt_out, tok.pad_id())
    print(f"{loss=}")
    do_train_loop(model, src, tgt_in, tgt_out, tok.pad_id())
    
def get_tokenizer():
    tok = BPETokenizer()
    tok.load("data/processed/trained_full_model.json")
    return tok

def do_train_loop(model, src, tgt_in, tgt_out, pad_id):
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    for i in range(300):
        optimizer.zero_grad()
        logits = model(src, tgt_in)
        loss = compute_loss(logits, tgt_out, pad_id)
        loss.backward()
        optimizer.step()
        
        if not i % 20:
            print(f"step {i},\tloss={loss.item()}")
    

    
def build_tiny_batch():

    tok = get_tokenizer()
    
    pad_id = tok.pad_id()
    bos_id = tok.bos_id()
    eos_id = tok.eos_id()
    
    pairs = [
        "Vous êtes insaisissable.	You're elusive.",
        "Tu es insaisissable.	You're elusive.",
        "C'est notre dernier jour ici.	This is our last day here.",
        "Tom est l'un des amis d'enfance de Marie.	Tom is one of Mary's childhood friends.",
        "Je me couche vers 10 heures.	I go to bed about ten.",
        "Tu te trompes. Ce n'est pas ce que j'ai dit.	You're mistaken. That's not what I said.",
        "Vous vous trompez. Ce n'est pas ce que j'ai dit.	You're mistaken. That's not what I said.",
        "Tom a pris des mesures pour éviter que cela ne se reproduise.	Tom took some measures to prevent it from happening again.",
        "Tu as presque raison.	You're about right.",
    ]
    
    vocab = tok.vocab_size()
    print(f"vocabulary is {vocab} tokens")
    src     = []
    tgt_in  = []
    tgt_out = []
    for s in pairs:
        fr, eng = s.split("\t")
        
        fr_t = tok.encode(fr)
        en_t = tok.encode(eng)
        
        src.append(fr_t)
        tgt_in.append([bos_id] + en_t)
        tgt_out.append(en_t + [eos_id])
    
    
    src     = pad(src, pad_id)
    tgt_in  = pad(tgt_in, pad_id)
    tgt_out = pad(tgt_out, pad_id)
        
    return src, tgt_in, tgt_out

if __name__ == "__main__":
    build()
