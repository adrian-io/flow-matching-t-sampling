# rf/utils_grad.py
"""
Utilities to flatten parameters and stack per-sample gradients (BackPACK outputs).
We aim to produce an array G of shape (B, P) where P = total #params.
"""

import torch
import numpy as np

def flatten_param(param):
    return param.view(-1)

def stack_per_sample_grads(model):
    """
    Given a model extended by BackPACK and after a backward() under BatchGrad,
    collect param.grad_batch for each parameter and stack into a single tensor
    shape (B, P). Efficiently uses contiguous tensors when possible.

    Returns:
        G: Tensor (B, P) on CPU (float32)
        param_shapes: list of shapes per parameter (for reconstructing)
        param_names: list of parameter names (if model has attribute .named_parameters())
    """
    grads_list = []
    param_shapes = []
    for p in model.parameters():
        if not hasattr(p, 'grad_batch') or p.grad_batch is None:
            # If grad_batch is missing, create zeros of shape (B, p.numel())
            # But this is unlikely when BackPACK applied.
            continue
        gb = p.grad_batch  # shape (B, *p.shape)
        B = gb.shape[0]
        flat = gb.reshape(B, -1)  # (B, p.numel())
        grads_list.append(flat.detach().cpu())
        param_shapes.append(p.shape)
    if len(grads_list) == 0:
        return None, None
    G = torch.cat(grads_list, dim=1)  # (B, P)
    return G.numpy(), param_shapes
