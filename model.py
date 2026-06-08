"""
model.py

The model classes to implement the various parts of Band Split Roformer 
and other trained models.   

NOTES: 
    -> 
"""

import torch 
import torch.nn as nn

"""
RotaryEmbeddings

@brief: 
    A module to apply optimized rotary embeddings for use in RoFormer
    blocks. Stores a cache of sin and cos values to speed up forward 
    pass. 
@parameters: 
    max_seq_len: the maximum sequence length to be passed to the module
    dim: the dimension of vectors passed to the module
    base: the base for calculatting theta
@pre: 
    assumes dim is even 
@buffers: 
    theta: (self.dim//2) a buffer containing all theta values following the RoPE formula
    cache (max_seq_len, dim//2, 2): a buffer containing all sin and cos pairs of frequency values for 
    each possible index. cache[..., 0] = cos values, cache[..., 1] = sin values. 
"""
class RotaryEmbeddings(nn.Module): 
    def __init__(
        self, 
        max_seq_len: int, 
        dim: int, 
        base: int = 10000
    ) -> None: 
        super().__init__()
        self.max_seq_len = max_seq_len
        self.dim = dim
        self.base = base
        self.init_rope_cache()

    def build_theta(self) -> None: 
        indices = torch.arange(0, self.dim, 2).float()
        theta = 1.0 / (self.base ** (indices / self.dim))
        self.register_buffer("theta", theta, persistent=False)

    def init_rope_cache(self) -> None: 
        self.build_theta()
        seq_idx = torch.arange(self.max_seq_len, dtype=self.theta.dtype, device=self.theta.device)
        frequencies = torch.einsum("i, j -> ij", seq_idx, self.theta).float()
        cache = torch.stack([torch.cos(frequencies), torch.sin(frequencies)], dim=-1)
        self.register_buffer("cache", cache, persistent=False)

    """
    @brief: 
        This function takes input vectors and groups their elements 
        into sub vectors of size 2. These sub-matrices of dim (head_dim//2, 2) are then 
        used for their respective rope transformation after wich 
        they are returned to their normal vector state. The RoPE cache
        is grouped in a similar manner. 
    @args
        x has shape (B, seq_len, num_heads, head_dim)
    """
    def forward(self, x: torch.Tensor) -> torch.Tensor: 
        seq_len = x.shape[1]

        #(B, seq_len, num_heads, head_dim // 2, 2) -> group vectors in pairs
        x_reshaped = x.reshape(*x.shape[:-1], -1, 2)
        #(1, seq_len, 1, head_dim // 2, 2) -> group vectors in pairs
        rope_sliced = self.cache[:seq_len]
        rope_reshaped = rope_sliced.view(-1, seq_len, 1, x_reshaped.shape[3], 2)

        val1 = rope_reshaped[..., 0] * x_reshaped[..., 0] - rope_reshaped[..., 1] * x_reshaped[..., 1]
        val2 = rope_reshaped[..., 1] * x_reshaped[..., 0] + rope_reshaped[..., 0] * x_reshaped[..., 1]

        #(B, seq_len, num_heads, head_dim // 2, 2) -> (B, seq_len, num_heads, head_dim)
        out = torch.stack([val1, val2], dim=-1).reshape(x.shape)
        return out



class BSRoformer(nn.Module): 
    def __init__(self): 
        super().__init__()
        pass

    def forward(): 
        pass
