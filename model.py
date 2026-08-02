"""
model.py

The model classes to implement the various parts of Band Split Roformer 
and other trained models.   

"""

import torch 
import torch.nn as nn
import torch.nn.functional as fn
import torch.distributions as dist
from torch.utils.checkpoint import checkpoint
from typing import * 

"""
RotaryEmbedding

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
class RotaryEmbedding(nn.Module): 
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

"""
RoFormerLayer
"""
class RoFormerLayer(nn.Module): 
    def __init__(
        self, 
        num_heads: int, 
        d_model: int, 
        max_seq_len: int, 
        dropout: float = 0.1
    ) -> None: 
        super().__init__()
        self.num_heads = num_heads
        self.d_model = d_model
        self.max_seq_len = max_seq_len
        self.dropout = dropout

        assert(self.d_model % self.num_heads == 0)
        self.head_dim = self.d_model // self.num_heads

        self.rope_layer = RotaryEmbedding(max_seq_len, self.head_dim)
        self.qkv_proj = nn.Linear(in_features=d_model, out_features=3*d_model)
        self.rms_norm1 = nn.RMSNorm(d_model)
        self.rms_norm2 = nn.RMSNorm(d_model)

        #fully connect layers
        self.fc1 = nn.Sequential(
            nn.Linear(in_features=d_model, out_features=d_model), 
            nn.Dropout(self.dropout)
        )
        self.fc2 = nn.Sequential(
            nn.Linear(in_features=d_model, out_features=d_model), 
            nn.GELU(), 
            nn.Dropout(self.dropout)
        )
        self.fc3 = nn.Sequential(
            nn.Linear(in_features=d_model, out_features=d_model), 
            nn.Dropout(self.dropout)
        )


    """
    forward
        @parms: 
            x: (B, seq_len, d_model) for the application of the 
            BSRoformer use must collapse the unused dimension into the
            batch dimension. 
        @return: 
            torch.Tensor: (B, ..., seq_len, d_model)
    """
    def forward(self, x: torch.Tensor) -> torch.Tensor: 
        norm1 = self.rms_norm1(x)

        proj = self.qkv_proj(norm1)
        proj_q, proj_k, proj_v = torch.chunk(proj, 3, dim=-1)

        """
        (B, seq_len, d_model) 
        -> (B, seq_len, num_heads, d_head) 
        -> (B, num_heads, seq_len, d_head)
        """
        proj_q = proj_q.view((*x.shape[:2], self.num_heads, self.head_dim)).transpose(1, 2)
        proj_k = proj_k.view((*x.shape[:2], self.num_heads, self.head_dim)).transpose(1, 2)
        proj_v = proj_v.view((*x.shape[:2], self.num_heads, self.head_dim)).transpose(1, 2)

        rope_q, rope_k = self.rope_layer(proj_q), self.rope_layer(proj_k)

        attention = (
            fn.scaled_dot_product_attention(
                rope_q, rope_k, proj_v, dropout_p=self.dropout if self.training else 0
            )
        )

        attention = attention.transpose(1, 2).contiguous().view(x.shape)

        ff1 = self.fc1(attention)
        residual1 = ff1 + x

        norm2 = self.rms_norm2(residual1)
        ff2 = self.fc2(norm2)
        ff3 = self.fc3(ff2)
        residual2 = residual1 + ff3

        return residual2

"""
STFTModule

@brief: 
    a module to compute the STFT over multi-channel audio. 
    This module does not handle the necessary reshaping for
    passing to MLPs as this must be done after band splitting. 
"""
class STFTModule(nn.Module): 
    def __init__(
        self, 
        n_fft: int, 
        hop_length: int, 
        win_length: int, 
        channels: int = 1,
        window: str = "hann_window"
    ) -> None: 
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.channels = channels
        
        if window == "hann_window":
            window_fn = torch.hann_window(self.win_length)
        else:
            raise ValueError("unsupported window function")
        self.register_buffer("window_fn", window_fn, persistent=False)

    """
    @brief: 
        this operation takes a batch of audio with channels and computes
        the stft for each channel make a batch of channeled spectrograms
        for each input audio. 
    @params: 
        x: (B, channels, L)
    @return: 
        a real tensor where out[..., 0] is the real part and
        out[..., 1] is the imaginary part. (B, channels, F, L_fft, 2). 
        notice that F = n_fft/2 + 1 so the effective spectrogram 
        size is half n_fft. 
    """
    def forward(self, x: torch.Tensor) -> torch.Tensor: 
        B, C, L = x.shape
        x = x.contiguous()

        x = x.view(-1, L) #flatten into batches
        complex_fft = torch.stft(
            x, 
            self.n_fft, 
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window_fn.to(x.device), 
            center=True,
            return_complex=True
        )

        _, F, L_fft = complex_fft.shape
        rebatched = complex_fft.view(B, C, F, L_fft)
        return torch.view_as_real(rebatched)

"""
iSTFTModule

@brief: 
    a module to compute the iSTFT over multi-channel spectrograms.
    This module is meant to be an inverse of the STFTModule. 
"""
class iSTFTModule(nn.Module): 
    def __init__(
        self, 
        n_fft: int, 
        hop_length: int, 
        win_length: int, 
        channels: int = 1,
        window: str = "hann_window"
    ) -> None: 
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.channels = channels
        
        if window == "hann_window":
            window_fn = torch.hann_window(self.win_length)
        else:
            raise ValueError("unsupported window function")
        self.register_buffer("window_fn", window_fn, persistent=False)

    """
    @params: 
        x: (B, channels, F, L_fft) a complex valued ctensor where the last
        dimension is an imaginary number
    @return: 
        a batch of raw audio (B, channels, L)
    """
    def forward(self, x: torch.Tensor, length: int) -> torch.Tensor: 
        B, chan, F, L_fft = x.shape
        x = x.contiguous()
#         c_spectrogram = torch.view_as_complex(x)
        c_spectrogram = x.view(-1, F, L_fft)
        audio = torch.istft(
            c_spectrogram, 
            self.n_fft, 
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window_fn.to(x.device), 
            center=True,
            length=length
        )

        rebatched = audio.view(B, chan, -1)
        return rebatched

"""
BandSplitModule

@brief: 
    a module to split STFT input into subbands. The module splits
    out bands of frequencies based on the band_dims argument and 
    projects each band to an equivalent hidden_dim.
@pre: 
    assumes sum(band_dims) = fft_dim
@params: 
    hidden_dim: the latent dimension for projection
    band_dims: the list of band dimension
    channels: the number of channels
"""
class BandSplitModule(nn.Module): 
    def __init__(
        self, 
        hidden_dim: int,
        band_dims: list[int],
        channels: int = 1
    ) -> None: 
        super().__init__()

        self.hidden_dim = hidden_dim
        self.band_dims = band_dims
        self.channels = channels
        
        self.mlps = nn.ModuleList([
            nn.Sequential(
                nn.Linear(b_dim*2 *self.channels, self.hidden_dim), 
                nn.RMSNorm(self.hidden_dim)
            ) for b_dim in self.band_dims            
        ])

    """
    @params: 
        x: (B, channels, F, L_fft, 2) a tensor containing real and 
        imaginary components. 
    @returns: 
        (B, bands, L_fft, hidden_dim)
    """
    def forward(self, x: torch.Tensor) -> torch.Tensor: 
        #(B, L, F, chan*2)
        flat = x.permute((0, 3, 2, 1, 4)).flatten(start_dim=3)
        #(B, L, b_dim, chan*2) x num_bands
        splits = torch.split(flat, self.band_dims, dim=2)
        
        latent_bands = []
        for i, mlp in enumerate(self.mlps): 
            #(B, L, b_dim*chan*2)
            fft_flat = splits[i].flatten(start_dim=2)
            #(B, L, hidden_dim)
            latent_bands.append(mlp(fft_flat))

        #(B, bands, L, hidden_dim)
        return torch.stack(latent_bands, dim=1)

"""
MaskEstimationMLP

@brief: 
    a simple class to create the mlp for mask estimation
NOTE: 
    there is an extra factor of 2 in the final linear layer to 
    acount for GLU halving operation. 
"""
class MaskEstimationMLP(nn.Module): 
    def __init__(
        self, 
        band_dim: int, 
        hidden_dim: int, 
        fc_multiplier: int = 4, 
        channels: int = 1
    ) -> None: 
        super().__init__()
        self.band_dim = band_dim
        self.hidden_dim = hidden_dim
        self.channels = channels

        self.mlp = nn.Sequential(
            nn.RMSNorm(self.hidden_dim), 
            nn.Linear(self.hidden_dim, fc_multiplier*self.hidden_dim), 
            nn.Tanh(), 
            nn.Linear(fc_multiplier*self.hidden_dim, self.band_dim*4*self.channels), 
            nn.GLU()
        )

    """
    @params: 
        x = (B, L, hidden_dim)
    @returns: 
            (B, L, b_dim*2*channels)
    """
    def forward(self, x: torch.Tensor) -> torch.Tensor: 
        return self.mlp(x)

"""
MaskEstimationModule

@brief: 
    the module used for estimating masks from latent feature
    representations. 
"""
class MaskEstimationModule(nn.Module): 
    def __init__(
        self, 
        hidden_dim: int, 
        band_dims: list[int], 
        fc_multiplier: int = 4,
        channels: int = 1
    ) -> None: 
        super().__init__()
        self.hidden_dim = hidden_dim
        self.band_dims = band_dims
        self.channels = channels
        
        self.mlps = nn.ModuleList([
            nn.Sequential(
                MaskEstimationMLP(
                    b_dim, self.hidden_dim, fc_multiplier=fc_multiplier, channels=self.channels
                )
            ) for b_dim in self.band_dims            
        ])

    """
    @params: 
        x = (B, bands, L_fft, hidden_dim) 
    @return: 
        The estimated real valued cIRM tensor for multiplication with original spectrogram.
        (B, channels, F, L_fft, 2) NOTE: This is the shape of the original real valued spectrogram
    """
    def forward(self, x: torch.Tensor) -> torch.Tensor: 
        #(B, L, hidden_dim)
        B, _, L, _ = x.shape
        #(B, 1, L, b_dim) x num_bands
        latent_bands = torch.chunk(x, len(self.band_dims), dim=1)

        mask_bands = []
        for i, mlp in enumerate(self.mlps): 
            b_dim = self.band_dims[i]
            #(B, L, b_dim*2*channels)
            band_mask = mlp(latent_bands[i].squeeze(1))
            band_mask = band_mask.reshape((B, L, b_dim, -1, 2))
            #(B, C, b_dim, L, 2)
            band_mask = band_mask.permute((0, 3, 2, 1, 4))
            mask_bands.append(band_mask)

        mask = torch.cat(mask_bands, dim=2)
        return mask



"""
BSRoformer: 
    NOTE: cIRM is done with actual complex mutliplication
"""
class BSRoformer(nn.Module): 
    def __init__(
        self, 
        band_dims: list[int], 
        num_heads: int, 
        hidden_dim: int, 
        max_seq_len: int, 
        num_layers: int = 6,
        n_fft: int = 2048, 
        hop_length: int = 441, #10ms
        win_length: int = 2048, 
        fc_multiplier: int = 4, 
        channels: int = 1,
        window: str = "hann_window", 
        checkpointing: bool = False, 
        dropout: float = 0.1
    ) -> None: 
        super().__init__()
        self.num_layers = num_layers
        self.checkpointing = checkpointing

        self.stft_layer = STFTModule(n_fft, hop_length, win_length, channels, window)
        self.istft_layer = iSTFTModule(n_fft, hop_length, win_length, channels, window)
        self.band_splitter = BandSplitModule(hidden_dim, band_dims, channels)
        self.mask_estimator = MaskEstimationModule(
            hidden_dim, band_dims, fc_multiplier, channels
        )

        self.time_backbone = nn.ModuleList([
            RoFormerLayer(
                num_heads, hidden_dim, max_seq_len, dropout=dropout
            ) for _ in range(self.num_layers)
        ])

        self.band_backbone = nn.ModuleList([
            RoFormerLayer(
                num_heads, hidden_dim, max_seq_len, dropout=dropout
            ) for _ in range(self.num_layers)
        ])
    
    """
    @params: 
        x: (B, channels, L)
    @returns: 
        the mini batch of target stems (B, channels, L)
    """
    def forward(self, x: torch.Tensor) -> torch.Tensor: 
        l = x.shape[-1]
        #(B, channels, F, L_fft, 2)
        spectrograms = self.stft_layer(x)
        #(B, bands, L_fft, hidden_dim)
        latents = self.band_splitter(spectrograms)

        B, bands, L_fft, hidden_dim = latents.shape
        for t_layer, b_layer in zip(self.time_backbone, self.band_backbone):
            #Roformer over time
            latents = latents.view(B*bands, L_fft, hidden_dim)
            if self.training and self.checkpointing: 
                t_latents = checkpoint(t_layer, latents, use_reentrant=False)
            else: 
                t_latents = t_layer(latents)

            #Roformer over bands
            t_latents = t_latents.view(B, bands, L_fft, hidden_dim)
            t_latents = t_latents.transpose(1, 2).contiguous()
            t_latents = t_latents.view(-1, bands, hidden_dim)
            if self.training and self.checkpointing: 
                b_latents = checkpoint(b_layer, t_latents, use_reentrant=False)
            else:
                b_latents = b_layer(t_latents)
            
            #final latents reshape -> (B, bands, L_fft, hidden_dim)
            b_latents = b_latents.view(B, L_fft, bands, hidden_dim)
            latents = b_latents.transpose(1, 2).contiguous()

        #(B, channels, F, L_fft, 2)
        mask = self.mask_estimator(latents)
        #(B, channels, F, L_fft)
        mask = torch.view_as_complex(mask.to(torch.float32))
        spectrogram = torch.view_as_complex(spectrograms.to(torch.float32))

        predicted_spectrogram = mask * spectrogram
        predicted_audio = self.istft_layer(predicted_spectrogram, l)

        return predicted_audio

"""
MaskSampler

@brief: 
    a class to take in logits from a spectorgram transformer
    and predict magnitude and phase values. The module first clamps
    all logits within 0 to 1 using the sigmoid function. Then, the 
    module splits the 2 dimensional last dimension. The corresponding
    set of scalars are then used to parameterize beta distributions for
    sampling a magnitude scaler and phase position respectively. The batchwise
    density for these spectrograms is computed as the product of the density
    of each mask value. 
@param: 
    k: the hyperparameter that controls exploration amount
"""
class MaskSampler(nn.Module): 
    def __init__(
        self,
        k: int,
    ) -> None: 
        super().__init__()
        self.k = k

    def get_a_b(
        self, 
        x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]: 
        a = 1 + (self.k * x)
        b = 1 + (self.k * (1 - x))

        return a, b

    """
    @param: 
        x : (B, chan, F, L_fft, 2) a real valued tensor of shape 
        sample : tells the module whether or not to sample
        a potential mask
    @returns: 
        if training: both the deterministic mask and sampled / exploration 
        mask and their densities. 
        if infering: just the deterministic mask and its density

        densities: are in log space to avoid underflow

        masks : (B, chan, F, L_fft, 2), 
            -> mask[..., 0] is the rIRM
            -> mask[..., 1] is the predicted phase
    """
    def forward(
        self, 
        x: torch.Tensor, 
        sample: bool
    ) -> dict[str, torch.Tensor]: 
        #force between [0,1]
        input_dtype = x.dtype

        x_sigmoid = torch.sigmoid(x)
        param_mag, param_phase = torch.split(x_sigmoid, 1, dim=-1)
        a_mag, b_mag = self.get_a_b(param_mag)
        a_phase, b_phase = self.get_a_b(param_phase)

        #create distributions
        beta_dist_magnitude = dist.beta.Beta(a_mag.to(torch.float32), b_mag.to(torch.float32))
        beta_dist_phase = dist.beta.Beta(a_phase.to(torch.float32), b_phase.to(torch.float32))

        if sample:  
            #calculate sampled values
            sampled_magnitudes = beta_dist_magnitude.rsample()
            sampled_phases = beta_dist_phase.rsample()

            #caculate densities per beta distribution
            sampled_densities_mag = beta_dist_magnitude.log_prob(sampled_magnitudes)
            sampled_densities_phase = beta_dist_phase.log_prob(sampled_phases)
            sampled_densities = torch.concat((sampled_densities_mag, sampled_densities_phase), dim=-1)
            #operate in log space
            sampled_density = torch.sum(sampled_densities, dim=(1,2,3,4)).to(input_dtype)

            #scale sampled phases
            sampled_phases = sampled_phases * torch.pi * 2
            sampled_mask = torch.concat((sampled_magnitudes, sampled_phases), dim=-1).to(input_dtype)

        #calculate densities for deterministic masks
        deterministic_densities_mag = beta_dist_magnitude.log_prob(param_mag.to(torch.float32))
        deterministic_densities_phase = beta_dist_phase.log_prob(param_phase.to(torch.float32))
        deterministic_densities = (
            torch.concat((deterministic_densities_mag, deterministic_densities_phase), dim=-1)
        )
        #operate in log space
        deterministic_density = torch.sum(deterministic_densities, dim=(1,2,3,4)).to(input_dtype)

        param_phase = param_phase * 2 * torch.pi
        deterministic_mask = torch.concat((param_mag, param_phase), dim=-1).to(input_dtype)

        if sample: 
            return {
                'd_mask': deterministic_mask, 
                's_mask': sampled_mask, 
                'd_density': deterministic_density, 
                's_density': sampled_density
            }
        else:
            return {
                'd_mask': deterministic_mask, 
                'd_density': deterministic_density
            }

"""
StochasticBSRoformer: 

@brief: 
    A BSRoformer with a stochastic map adaptation at the 
    end to facilitate preference optimization. 
"""
class StochasticBSRoformer(nn.Module): 
    def __init__(
        self, 
        band_dims: list[int], 
        num_heads: int, 
        hidden_dim: int, 
        max_seq_len: int, 
        num_layers: int = 6,
        n_fft: int = 2048, 
        hop_length: int = 441, #10ms
        win_length: int = 2048, 
        fc_multiplier: int = 4, 
        k: int = 1, #a hyperparameter that controls exploration
        channels: int = 1,
        window: str = "hann_window", 
        checkpointing: bool = False, 
        dropout: float = 0.1
    ) -> None: 
        super().__init__()
        self.num_layers = num_layers
        self.checkpointing = checkpointing
        self.k = k

        self.stft_layer = STFTModule(n_fft, hop_length, win_length, channels, window)
        self.istft_layer = iSTFTModule(n_fft, hop_length, win_length, channels, window)
        self.band_splitter = BandSplitModule(hidden_dim, band_dims, channels)
        self.mask_estimator = MaskEstimationModule(
            hidden_dim, band_dims, fc_multiplier, channels
        )
        self.mask_sampler = MaskSampler(self.k)

        self.time_backbone = nn.ModuleList([
            RoFormerLayer(
                num_heads, hidden_dim, max_seq_len, dropout=dropout
            ) for _ in range(self.num_layers)
        ])

        self.band_backbone = nn.ModuleList([
            RoFormerLayer(
                num_heads, hidden_dim, max_seq_len, dropout=dropout
            ) for _ in range(self.num_layers)
        ])
    
    """
    @breif: 
        Instead of prediciting the real and imaginary 
        components of a cIRM, this model uses a bsroformer
        backbone to predict raw logits which are then sent to 
        a reparametrization masking layer. During training a deterministic
        and exploratory mask will be predicted. During inference only 
        the deterministic mask is predicted. 

        The math used to formalize this is formalized in the MARS-sep paper. 
        It is all beta distribution reparametrization sampling. 
    @params: 
        x: (B, channels, L)
        sample : tells the model whether or not to return a 
        deterministic and sampled mask
    @returns: 
        d_masks : (B, channels, L) : the batch of deterministic audio predictions
        d_densities : (B,) : the batch of deterministic densities
        if training : s_masks : (B, channels, L) : the batch of sampled masks from mask_sampler
        if training : s_densities : (B, channels, L) : the batch of sampled densities from mask_sampler
    """
    def forward(
        self, 
        x: torch.Tensor, 
        sample: bool = True
    ) -> dict[str, torch.Tensor]: 
        l = x.shape[-1]
        #(B, channels, F, L_fft, 2)
        spectrograms = self.stft_layer(x)
        #(B, bands, L_fft, hidden_dim)
        latents = self.band_splitter(spectrograms)

        B, bands, L_fft, hidden_dim = latents.shape
        for t_layer, b_layer in zip(self.time_backbone, self.band_backbone):
            #Roformer over time
            latents = latents.view(B*bands, L_fft, hidden_dim)
            if self.training and self.checkpointing: 
                t_latents = checkpoint(t_layer, latents, use_reentrant=False)
            else: 
                t_latents = t_layer(latents)

            #Roformer over bands
            t_latents = t_latents.view(B, bands, L_fft, hidden_dim)
            t_latents = t_latents.transpose(1, 2).contiguous()
            t_latents = t_latents.view(-1, bands, hidden_dim)
            if self.training and self.checkpointing: 
                b_latents = checkpoint(b_layer, t_latents, use_reentrant=False)
            else:
                b_latents = b_layer(t_latents)
            
            #final latents reshape -> (B, bands, L_fft, hidden_dim)
            b_latents = b_latents.view(B, L_fft, bands, hidden_dim)
            latents = b_latents.transpose(1, 2).contiguous()

        #(B, channels, F, L_fft, 2)
        mask_logits = self.mask_estimator(latents)
        masks = self.mask_sampler(mask_logits, sample)
        input_magnitude = torch.abs(torch.view_as_complex(spectrograms))

        #reconstruct deterministic audio
        d_mask = masks['d_mask']
        d_rIRM, d_phases = d_mask[..., 0], d_mask[..., 1]
        d_magnitudes = input_magnitude * d_rIRM
        d_spectrogram = torch.polar(d_magnitudes.to(torch.float32), d_phases.to(torch.float32))
        d_audio = self.istft_layer(d_spectrogram, l)

        #reconstruct sampled audio
        if sample: 
            s_mask = masks['s_mask']
            s_rIRM, s_phases = s_mask[..., 0], s_mask[..., 1]
            s_magnitudes = input_magnitude * s_rIRM
            s_spectrogram = torch.polar(s_magnitudes.to(torch.float32), s_phases.to(torch.float32))
            s_audio = self.istft_layer(s_spectrogram, l)
        

        if sample: 
            return {
                'd_audio': d_audio, 
                's_audio': s_audio, 
                'd_density': masks['d_density'], 
                's_density': masks['s_density']
            }
        else: 
            return {
                'd_audio': d_audio, 
                'd_density': masks['d_density']
            }

"""
MAELoss

@brief: 
    This module computes a multi resolution MAE loss between 
    predicted and target spectrograms. A fixed hop lenght is used
    to ensure matching sizes. This creates a trade off between overlap
    and fixed sizes. It could be worth while to explore an alternative
    loss function without this characteristic. 

    L1 norm has been selected as the norm to be used. 
NOTE: the window length and n_fft are the same in this context. 
"""
class MAELoss(nn.Module): 
    def __init__(
        self, 
        hop_length: int = 147, 
        resolutions: list[int] = [4096, 2048, 1024, 512, 256], 
        channels: int = 1, 
        window: str = "hann_window" 
    ) -> None: 
        super().__init__()

        self.transforms = nn.ModuleList([
            STFTModule(
                n_fft, 
                hop_length, 
                n_fft, 
                channels=channels, 
                window=window
            ) for n_fft in resolutions
        ])

    """
    @brief: 
        computes the average MAE loss over the batch. 
        NOTE: must ensure this actually uses the L1 norm and not L2 norm
    @params: 
        predicted_audio (B, channels, L), target_audio (B, channels, L)
    @returns
    NOTE: move to b and channel dimension as 1
    """
    def forward(
        self, 
        predicted_audio: torch.Tensor, 
        target_audio: torch.Tensor
    ) -> torch.Tensor: 
        #combine batch and channel Bc = B * channels
        L = predicted_audio.shape[-1]
        l2_pred_aud = predicted_audio.view(-1, L)
        l2_tar_aud = target_audio.view(-1, L)

        #(B*chan)
        wav_dif = l2_tar_aud - l2_pred_aud
        l2_wavform = torch.abs(wav_dif).mean(dim=1)

        spec_loss = []
        for transform in self.transforms: 
            #(B, channels, F, L)
            tar = torch.view_as_complex(transform(target_audio).to(torch.float32))
            pred = torch.view_as_complex(transform(predicted_audio).to(torch.float32))

            #(B, channels, F, L)
            spec_dif = tar - pred
            l2_spec = torch.abs(spec_dif).mean(dim=(2,3))
            spec_loss.append(l2_spec)
        
        #(S, B, channels)
        spec_loss = torch.stack(spec_loss, dim=0)
        l2_spectrogram = spec_loss.sum(dim=0).view(-1)

        loss = l2_wavform + l2_spectrogram
        return loss.mean()

class DPOLoss(nn.Module): 
    def __init__(self, beta: float = 1.0): 
        super().__init__()
        self.beta = beta

    """
    @param: 
        pi_theta_yw : (B,) : the accepted example trainable policy densities
        pi_ref_yw : (B,) : the accepted example reference policy densities
        pi_theta_yl : (B,) : the rejected example trainable policy densities
        pi_ref_yl : (B,) : the rejected example reference policy densities

        all inputs are log probabilities for numerical stability
    """
    def forward(
        self, 
        pi_theta_yw: torch.Tensor, 
        pi_ref_yw: torch.Tensor, 
        pi_theta_yl: torch.Tensor, 
        pi_ref_yl: torch.Tensor
    ) -> torch.Tensor: 
        yw_ratio = self.beta * (pi_theta_yw - pi_ref_yw)
        yl_ratio = self.beta * (pi_theta_yl - pi_ref_yl)

        difference = fn.logsigmoid(yw_ratio - yl_ratio)

        dpo_loss = -1 * difference.mean(dim=0)

        return dpo_loss

"""
ContinousDPOLoss

This module calculates the direct preference optimization (DPO) loss
between accepted and rejected spectrogams and reference / frozen and trained
models / policies. 

NOTE: 
    There is currently no bounding of the input. Investigate input Tanh bounding
    for loss stability. 
"""
class ContinousDPOLoss(nn.Module): 
    def __init__(self, alpha: float = 1.0): 
        super().__init__()
        self.alpha = alpha

    """
    @params: 
        pred_ref (B, L, F): the predicted spectrogram from the frozen reference model
        pred_train (B, L, F): the predicted spectrogram from the training model
        y_a (B, L, F): the accepted / prefered spectrogram example
        y_r (B, L, F): the rejected / dispreffered spectrogram example
    """
    def forward(
        self, 
        pred_ref: torch.Tensor, 
        pred_train: torch.Tensor, 
        y_a: torch.Tensor, 
        y_r: torch.Tensor
    ) -> torch.Tensor: 
        """
        calculate inside MSE terms
        each value becomes of shape (B,) as an average is taken over the
        inside two dimensions which are the length and frequency dimensions respectively. 
        """
        with torch.no_grad(): 
            se_accepted_ref = (y_a - pred_ref) ** 2
            mse_accepted_ref = se_accepted_ref.mean(dim=(1, 2))

            se_rejected_ref = (y_r - pred_ref) ** 2
            mse_rejected_ref = se_rejected_ref.mean(dim=(1,2))

        se_accepted_train = (y_a - pred_train) ** 2
        mse_accepted_train = se_accepted_train.mean(dim=(1,2))

        se_rejected_train = (y_r - pred_train) ** 2
        mse_rejected_train = se_rejected_train.mean(dim=(1,2))

        inside_term = (
            mse_accepted_ref - mse_accepted_train - mse_rejected_ref + mse_rejected_train
        )
        loss_per_batch = -1 * fn.logsigmoid(self.alpha * inside_term)

        batch_loss = loss_per_batch.mean(dim=0)

        return batch_loss

"""
PreferenceRank

@brief: 
    A class to use a score function to rank pairs of audio
    for use in DPO loss. The score function can be any function
    that returns a scaler value. 
"""
class PreferenceRank(nn.Module): 
    def __init__(
        self, 
        score_fn: Callable[[torch.Tensor], float]
    ) -> None: 
        super().__init__()
        self.score_fn = score_fn

    """
    rank_pairs : the dictionary returned from a StochasticBSRoformer
    with sample set to true. Must contain: 
        d_audio : (B, channels, L)
        s_audio : (B, channels, L)
        d_densities : (B,)
        s_densities : (B,)
    """
    def forward(
        self, 
        rank_pairs: dict[str, torch.Tensor], 
        target_audio: torch.Tensor
    ) -> dict[str, torch.Tensor]: 

        score_d = self.score_fn(rank_pairs['d_audio'], target_audio)
        score_s = self.score_fn(rank_pairs['s_audio'], target_audio)

        result = dict()

        result['yw'] = rank_pairs['d_audio'] if score_d > score_s else rank_pairs['s_audio']
        result['yl'] = rank_pairs['s_audio'] if score_d > score_s else rank_pairs['d_audio']
        result['yw_prob'] = rank_pairs['d_density'] if score_d > score_s else rank_pairs['s_density']
        result['yl_prob'] = rank_pairs['s_density'] if score_d > score_s else rank_pairs['d_density']

        return result
