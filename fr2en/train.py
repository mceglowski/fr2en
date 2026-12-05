import torch.nn.functional as F
import torch

def compute_loss(logits, labels, pad_id):
    flat_logits = logits.reshape(-1, logits.shape[-1])
    flat_labels = labels.reshape(-1)
    loss = F.cross_entropy(flat_logits, flat_labels, ignore_index=pad_id)
    return loss