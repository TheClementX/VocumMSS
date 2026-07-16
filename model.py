"""
model.py

The model classes to implement the various parts of Band Split Roformer 
and other trained models.   

"""

import torch 
import torch.nn as nn
import torch.nn.functional as fn
from torch.utils.checkpoint import checkpoint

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

class Backbone(nn.Module): 
    def __init__(
        self, 
        num_heads: int, 
        d_model: int, 
        num_layers: int, 
        max_seq_len: int,
        checkpointing: bool = False, 
        dropout: float = 0.1
    ) -> None: 
        super().__init__()
        self.checkpointing = checkpointing
        self.time_backbone = torch.nn.ModuleList([
            RoFormerLayer(num_heads, d_model, max_seq_len, dropout) for _ in range(num_layers)
        ])

        self.freq_backbone = torch.nn.ModuleList([
            RoFormerLayer(num_heads, d_model, max_seq_len, dropout) for _ in range(num_layers)
        ])

    """
    @params: 
        x: (B, bands, L_fft, hidden_dim)
    """
    def forward(
        self, 
        latents: torch.Tensor
    ) -> torch.Tensor: 
        B, bands, L_fft, hidden_dim = latents.shape
        for t_layer, b_layer in zip(self.time_backbone, self.freq_backbone): 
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

        return latents
"""
complex_mask_norm

@brief: a function that takes masks mask values
and normalizes them so they sum to 1. This 
ensures mixture consistency for the isolated stems. 
@params: 
    x: (B, channels, F, L_fft, masks)
"""
def complex_mask_norm_additive(x: torch.Tensor) -> torch.Tensor: 
    masks = x.shape[-1]
    individual_err = (1 - x.sum(dim=-1, keepdim=True)) / masks
    return x + individual_err

def complex_mask_norm_multiplicative(x: torch.Tensor) -> torch.Tensor: 
    pass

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

        self.backbone = Backbone(
            num_heads, 
            hidden_dim, 
            num_layers, 
            max_seq_len, 
            checkpointing=checkpointing, 
            dropout=dropout
        ) 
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
        latents = self.backbone(latents)


        #(B, channels, F, L_fft, 2)
        mask = self.mask_estimator(latents)
        #(B, channels, F, L_fft)
        mask = torch.view_as_complex(mask.to(torch.float32))
        spectrogram = torch.view_as_complex(spectrograms.to(torch.float32))

        predicted_spectrogram = mask * spectrogram
        predicted_audio = self.istft_layer(predicted_spectrogram, l)

        return predicted_audio

class MultiMask_SingleBackbone_BSRoformer(nn.Module): 
    def __init__(
        self, 
        band_dims: list[int], 
        num_heads: int, 
        hidden_dim: int, 
        max_seq_len: int, 
        num_layers: int = 6,
        num_masks: int = 4, 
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
        self.num_masks = num_masks
        self.checkpointing = checkpointing

        self.stft_layer = STFTModule(n_fft, hop_length, win_length, channels, window)
        self.istft_layer = iSTFTModule(n_fft, hop_length, win_length, channels, window)
        self.band_splitter = BandSplitModule(hidden_dim, band_dims, channels)

        self.mask_estimators = torch.nn.ModuleList([
            MaskEstimationModule(
                hidden_dim, band_dims, fc_multiplier, channels
            ) for _ in range(self.num_masks)
        ])

        self.backbone = Backbone(
            num_heads, 
            hidden_dim, 
            num_layers, 
            max_seq_len, 
            checkpointing=checkpointing, 
            dropout=dropout
        ) 

    """
    @params: 
        x: (B, channels, L)
    @returns: 
        the mini batch of target stems (B,  masks, channels, L)
    """
    def forward(self, x: torch.Tensor) -> torch.Tensor: 
        l = x.shape[-1]
        #(B, channels, F, L_fft, 2)
        spectrograms = self.stft_layer(x)
        #(B, bands, L_fft, hidden_dim)
        latents = self.band_splitter(spectrograms)
        latents = self.backbone(latents)


        masks = []
        #(B, channels, F, L_fft, 2)
        for estimator in self.mask_estimators: 
            mask = estimator(latents)
            #(B, channels, F, L_fft)
            mask = torch.view_as_complex(mask.to(torch.float32))
            masks.append(mask)

        #(B, channels, F, L_fft, masks)
        masks = torch.stack(masks, dim=-1)
        masks = complex_mask_norm_additive(masks)
        masks = torch.unbind(masks, dim=-1)

        #spectrogram of input audio
        #need to figure out the proper way to return and batch
        spectrogram = torch.view_as_complex(spectrograms.to(torch.float32))
        audio = []
        for mask in masks: 
            predicted_spectrogram = mask * spectrogram
            predicted_audio = self.istft_layer(predicted_spectrogram, l)
            audio.append(predicted_audio)

        #want (B, masks, channels, L)
        audio = torch.stack(audio, dim=1)
        return audio

class MultiMask_MultiBackbone_BSRoformer(nn.Module): 
    def __init__(
        self, 
        band_dims: list[int], 
        num_heads: int, 
        hidden_dim: int, 
        max_seq_len: int, 
        num_layers: int = 6,
        num_masks: int = 4, 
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
        self.num_masks = num_masks

        self.stft_layer = STFTModule(n_fft, hop_length, win_length, channels, window)
        self.istft_layer = iSTFTModule(n_fft, hop_length, win_length, channels, window)
        self.band_splitter = BandSplitModule(hidden_dim, band_dims, channels)

        self.mask_estimators = torch.nn.ModuleList([
            MaskEstimationModule(
                hidden_dim, band_dims, fc_multiplier, channels
            ) for _ in range(self.num_masks)
        ])

        self.backbones = torch.nn.ModuleList([
            Backbone(
                num_heads, 
                hidden_dim, 
                num_layers, 
                max_seq_len, 
                checkpointing=checkpointing, 
                dropout=dropout
            ) for _ in range(self.num_masks)
        ])
    
    """
    @params: 
        x: (B, channels, L)
    @returns: 
        the mini batch of target stems (B, mask, channels, L)
    """
    def forward(self, x: torch.Tensor) -> torch.Tensor: 
        l = x.shape[-1]
        #(B, channels, F, L_fft, 2)
        spectrograms = self.stft_layer(x)
        #(B, bands, L_fft, hidden_dim)
        latents = self.band_splitter(spectrograms)

        masks = []
        #compute a mask for each backbone
        #(B, channels, F, L_fft, 2)
        for backbone, estimator in zip(self.backbones, self.mask_estimators): 
            c_latents = backbone(latents)
            mask = estimator(c_latents)
            #(B, channels, F, L_fft)
            mask = torch.view_as_complex(mask.to(torch.float32))
            masks.append(mask)

        #(B, channels, F, L_fft, masks)
        masks = torch.stack(masks, dim=-1)
        masks = complex_mask_norm_additive(masks)
        masks = torch.unbind(masks, dim=-1)

        #spectrogram of input audio
        #need to figure out the proper way to return and batch
        spectrogram = torch.view_as_complex(spectrograms.to(torch.float32))
        audio = []
        for mask in masks: 
            predicted_spectrogram = mask * spectrogram
            predicted_audio = self.istft_layer(predicted_spectrogram, l)
            audio.append(predicted_audio)

        #want (B, masks, channels, L)
        audio = torch.stack(audio, dim=1)
        return audio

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

    @multimask: to use in multi mask mode, flatten the multi mask 
    audio prediction tensor and pass to the loss function. 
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
        del l2_pred_aud, l2_tar_aud
        l2_wavform = torch.abs(wav_dif).mean(dim=1)
        del wav_dif

        spec_loss = []
        for transform in self.transforms: 
            #(B, channels, F, L)
            tar_real = transform(target_audio).to(torch.float32)
            tar = torch.view_as_complex(tar_real)
            del tar_real
            pred_real = transform(predicted_audio).to(torch.float32)
            pred = torch.view_as_complex(pred_real)
            del pred_real

            #(B, channels, F, L)
            spec_dif = tar - pred
            del tar, pred
            l2_spec = torch.abs(spec_dif).mean(dim=(2,3))
            del spec_dif
            spec_loss.append(l2_spec)

            if not self.training: 
                torch.cuda.empty_cache()
        
        #(S, B, channels)
        spec_loss = torch.stack(spec_loss, dim=0)
        l2_spectrogram = spec_loss.sum(dim=0).view(-1)

        loss = l2_wavform + l2_spectrogram
        return loss.mean()

"""
ComplexDPOLoss

@breif: 
    This module calculates the direct preference optimization (DPO) loss
    between accepted and rejected spectrogams and reference / frozen and trained
    models / policies. This module is create for complex spectrograms. 
"""
class ComplexDPOLoss(nn.Module): 
    def __init__(self, alpha: float = 1.0): 
        super().__init__()
        self.alpha = alpha

    """
    @params: 
        pred_ref (B, L, F): the predicted spectrogram from the frozen reference model
        pred_train (B, L, F): the predicted spectrogram from the training model
        y_a (B, L, F): the accepted / prefered spectrogram example
        y_r (B, L, F): the rejected / dispreffered spectrogram example
    @returns 
        loss : (1)
    """
    def forward(
        self, 
        pred_ref: torch.Tensor, 
        pred_train: torch.Tensor, 
        y_a: torch.Tensor, 
        y_r: torch.Tensor
    ) -> torch.Tensor: 

        B, L, F = pred_ref.shape
        """
        Turn complex tensors into batches of real tensors for RealDPOLoss

        (B, L, F) -> (B, L, F, 2) -> (B, 2, L, F) -> (B*2, L, F)
        """
        pred_ref = torch.view_as_real(pred_ref).permute(0, 3, 1, 2).contiguous().view(-1, L, F)
        pred_train = torch.view_as_real(pred_train).permute(0, 3, 1, 2).contiguous().view(-1, L, F)
        y_a = torch.view_as_real(y_a).permute(0, 3, 1, 2).contiguous().view(-1, L, F)
        y_r = torch.view_as_real(y_r).permute(0, 3, 1, 2).contiguous().view(-1, L, F)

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

