from fr2en.layers import TokenEmbedding
import torch
import math
import statistics

def test_embedding_shape():
    
    B, T, vocab_size, d_model, pad_id = 10, 24, 1024, 11, 1
    
    te = TokenEmbedding(vocab_size, d_model)
    
    vec = torch.randint(0, vocab_size, (B,T))
    emb = te(vec)
    assert emb.shape == torch.Size([B, T, d_model])


def test_embedding_correct_lookup():
    B, T, vocab_size, d_model, pad_id = 10, 24, 1024, 11, 1
    
    te = TokenEmbedding(vocab_size, d_model)
    
    vec = torch.randint(0, vocab_size, (B,T))
    emb = te(vec)
   
    
    assert torch.allclose(emb, te.embedding.weight[vec] * math.sqrt(d_model))
    
   
def test_embedding_table_stddev():
    vocab_size, d_model = 1000, 1500
    
    te = TokenEmbedding(vocab_size, d_model)
    target = 1/math.sqrt(d_model)
    for row in te.embedding.weight:
        dev = statistics.stdev(row.tolist())
        assert abs(dev - target) < 0.005
        
def test_embedding_output_stddev():
    B, T, vocab_size, d_model = 10, 24, 10024, 1100
    
    vec = torch.randint(0, vocab_size, (B,T))

    te = TokenEmbedding(vocab_size, d_model)
    emb = te(vec)
    target = 1.0
    for row in emb[0,]:
        #print(row)
        dev = statistics.stdev(row.tolist())
        assert abs(dev - target) < 0.09