"""
inference_script.py

The script that is meant to run inference for our model. This script is not
meant for production use. It is only meant to verify experimentation a provide
a tangible metric for validation

Note: 
    run before starting: 
    export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
"""

import torch
import torch.nn as nn 
from train import * 
from model import BSRoformer
from torchcodec.decoders import AudioDecoder
from torchcodec.encoders import AudioEncoder
import os
from inference import *

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

AUDIO_LOAD_PATH = "/home/clem3nti/projects/vocum/trial_songs"
AUDIO_SAVE_PATH = "/home/clem3nti/projects/vocum/trial_songs" 
MODEL_PATH = "/home/clem3nti/projects/vocum/model_weights/vocals_single_mask/best_sdr_model.pth"
INF_TAG = '_vocals_inf.wav'
FILE_NAME = "im_alright"
SINGLE_INFERENCE = False

if __name__ == "__main__": 
    config = {
        'num_heads': 8, 
        'hidden_dim': 384, 
        'num_layers': 6, 
        'n_fft': 2048, 
        'hop_length': 441, 
        'win_length': 2048, 
        'channels': 2, 
        'window': 'hann_window', 
        'dropout': 0.1, 
        'fc_multiplier': 4, 
        'checkpointing': True, 
        'sample_rate': 44100, 
        'max_seq_len': 441000, 

        #inference parameters
        'chunk_size': 176400, 
        'hop_size': 88200, 
        'batch_size': 8
    }
    config['band_dims'] = get_bins(config['sample_rate'], config['n_fft'])


    model = BSRoformer(
        config['band_dims'], 
        config['num_heads'], 
        config['hidden_dim'], 
        config['max_seq_len'], 
        config['num_layers'], 
        config['n_fft'], 
        config['hop_length'], 
        config['win_length'], 
        config['fc_multiplier'], 
        config['channels'], 
        config['window'], 
        config['checkpointing'], 
        config['dropout']
    ).to(DEVICE)

    #load model
    load_model_state(model, MODEL_PATH)

    if SINGLE_INFERENCE: 
        #load audio tensor
        decoder = AudioDecoder(os.path.join(AUDIO_LOAD_PATH, 'mixture.wav'))
        audio_tensor = decoder.get_all_samples().data
        audio_tensor = audio_tensor.to(DEVICE)
        #add batch dimension
        audio_tensor = audio_tensor.unsqueeze(0)

        #run inference
        with torch.inference_mode(): 
            audio = run_inference_ola(
                model, audio_tensor, 
                chunk_size = config['chunk_size'], 
                hop_size = config['hop_size']
            )

        #remove batch dimension and encoder
        audio = audio.squeeze(0).to('cpu')
        encoder = AudioEncoder(audio, sample_rate=config['sample_rate'])
        encoder.to_file(os.path.join(AUDIO_SAVE_PATH, FILE_NAME + '_inf.wav'))

    else: 
        infer_directory(
            model, 
            AUDIO_LOAD_PATH, 
            AUDIO_SAVE_PATH, 
            config['chunk_size'], 
            config['hop_size'], 
            INF_TAG, 
            config['sample_rate'], 
            batch_size = config['batch_size'], 
            device=DEVICE
        )

