import torch

# mask convention = true means masked, false means unmasked
def padding_mask(id_tensor, pad_id):
    # return a mask of shape (num_entries, 1, 1, longest_sequence)
    return (id_tensor == pad_id)[:, None, None, :]
    

def causal_mask(id_tensor):
    pass
    