import torch

# mask convention = true means masked, false means unmasked
def padding_mask(id_tensor, pad_id):
    assert id_tensor.dim() == 2
    # return a mask of shape (num_entries, 1, 1, longest_sequence)
    return (id_tensor == pad_id)[:, None, None, :]
    

def causal_mask(N: int, device=None):    # need to return a triangular N x N matrix
    matrix = torch.ones((1, 1, N, N), dtype=torch.bool, device=device)
    
    # we return a matrix like this, where X is masked

    # . X X X
    # . . X X
    # . . . X
    # . . . . 
    
    return ~torch.tril(matrix, diagonal = 0)
    