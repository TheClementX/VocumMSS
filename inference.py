"""
inference.py

all the functions required for running inference with a given 
MSS model. 
"""

import torch
import torch.nn as nn
import torch.nn.functional as f
import os
from tqdm import tqdm
from torchcodec.decoders import AudioDecoder
from torchcodec.encoders import AudioEncoder

"""
run_inference_ola

@brief: 
    overlap and average function to demix an entire 
    mixed song. The function supports batching. 
@params: 
    mix: (B, chan, L)
@returns:  
    the target stem (B, chan, L)
"""
def run_inference_ola(
    model: nn.Module, 
    mix: torch.Tensor, 
    chunk_size: int = 441000, 
    hop_size: int = 220500, 
    batch_size: int = 8
) -> torch.Tensor: 
    B, channels, seq_len = mix.shape
    pad_len = chunk_size - (seq_len % hop_size)
    if pad_len > 0: 
        mix = f.pad(mix, (0, pad_len))

    #(B, channels, num_chunks, chunk_size)
    chunks = mix.unfold(dimension=-1, size=chunk_size, step=hop_size)
    #(num_chunks, B, channels, chunk_size)
    chunks = chunks.permute(2, 0, 1, 3)
    #num_mini_B x (mini_B, B, channels, chunk_size)
    mini_batches = torch.split(chunks, batch_size, dim=0)

    #window must be broadcastable
    window = torch.hann_window(chunk_size, device=mix.device).view(1, 1, -1)
    output_buffer = torch.zeros_like(mix)
    norm_buffer = torch.zeros_like(mix)

    chunk_idx = 0
    for batch in mini_batches: 
        mini_b = batch.shape[0]
        batch = batch.view(-1, channels, chunk_size) #squeeze out batch dim = 1
        processed = model(batch)
        processed = processed.view(mini_b, B, channels, chunk_size)
        windowed = processed * window

        for i in range(mini_b): 
            start_idx = chunk_idx * hop_size
            end_idx = start_idx + chunk_size

            output_buffer[..., start_idx:end_idx] += windowed[i]
            norm_buffer[..., start_idx:end_idx] += window.squeeze(0)
            chunk_idx += 1
    
    norm_buffer = torch.where(
        norm_buffer > 1e-8, 
        norm_buffer, 
        torch.ones_like(norm_buffer)
    )

    output = output_buffer / norm_buffer
    #final output has padding stripped. 
    return output[..., :seq_len]

"""
multi_mask_run_inference_ola

@brief: 
    runs multi mask overlap and add inference. This function
    supports batching.
@params
    mix : (B, chan, L)
    num_masks: the number of masks the model predicts
@returns
    the full length stem per mask (B, masks, chan, L)
"""
def run_inference_ola_multi_mask(
    model: nn.Module, 
    mix: torch.Tensor, 
    num_masks: int, 
    chunk_size: int = 441000, 
    hop_size: int = 220500, 
    batch_size: int = 8
) -> torch.Tensor: 
    B, channels, seq_len = mix.shape
    pad_len = chunk_size - (seq_len % hop_size)
    if pad_len > 0: 
        mix = f.pad(mix, (0, pad_len))
    pad_seq_len = mix.shape[-1]

    #(B, channels, num_chunks, chunk_size)
    chunks = mix.unfold(dimension=-1, size=chunk_size, step=hop_size)
    #(num_chunks, B, channels, chunk_size)
    chunks = chunks.permute(2, 0, 1, 3)
    #num_mini_B x (mini_B, B, channels, chunk_size)
    mini_batches = torch.split(chunks, batch_size, dim=0)

    #window must be broadcastable
    window = torch.hann_window(chunk_size, device=mix.device).view(1, 1, -1)
    buff_shape = (B, num_masks, channels, pad_seq_len)
    output_buffer = torch.zeros(buff_shape, device=mix.device)
    norm_buffer = torch.zeros(buff_shape, device=mix.device)

    chunk_idx = 0
    for batch in mini_batches: 
        mini_b = batch.shape[0]
        batch = batch.view(-1, channels, chunk_size) #squeeze out batch dim = 1
        #(B, num_masks, channels, L)
        processed = model(batch)
        processed = processed.view(mini_b, B, num_masks, channels, chunk_size)
        windowed = processed * window

        for i in range(mini_b): 
            start_idx = chunk_idx * hop_size
            end_idx = start_idx + chunk_size

            output_buffer[..., start_idx:end_idx] += windowed[i]
            norm_buffer[..., start_idx:end_idx] += window.squeeze(0)
            chunk_idx += 1
    
    norm_buffer = torch.where(
        norm_buffer > 1e-8, 
        norm_buffer, 
        torch.ones_like(norm_buffer)
    )

    output = output_buffer / norm_buffer
    #final output has padding stripped. 
    return output[..., :seq_len]

"""
infer_directory

@brief: 
    takes a directory in Musdb format and performs inference on 
    and saves each file with the given model. 

@pre: 
    directory structure: 
    | dir: 
    [---> song_name:
          | ----> mixture.wav
          | ----> vocals.wav
          | ----> other.wav
          | ----> drums.wav
          [ ----> bass.wav
"""
def infer_directory(
    model: nn.Module, 
    directory: str, 
    save_directory: str, 
    chunk_size: int, 
    hop_size: int, 
    sample_rate: int = 44100, 
    batch_size: int = 8,
    device: str = 'cuda'
) -> None: 
    os.makedirs(save_directory, exist_ok=True)
    song_dirs = os.listdir(directory)

    progress = tqdm(
        song_dirs, 
        leave=False, 
        desc="Inference Progress", 
        dynamic_ncols=True
    )

    for song_dir in progress: 
        audio_path = os.path.join(directory, song_dir, 'mixture.wav')
        decoder = AudioDecoder(audio_path)
        audio_tensor = decoder.get_all_samples().data
        audio_tensor = audio_tensor.to(device)
        #add batch dimension
        audio_tensor = audio_tensor.unsqueeze(0)

        #run inference
        with torch.inference_mode(): 
            audio = run_inference_ola(
                model, audio_tensor, 
                chunk_size=chunk_size,  
                hop_size=hop_size, 
                batch_size=batch_size
            )

        #remove batch dimension and encoder
        audio = audio.squeeze(0).to('cpu')
        encoder = AudioEncoder(audio, sample_rate=sample_rate)
        encoder.to_file(os.path.join(save_directory, song_dir + '_inf.wav'))
    
