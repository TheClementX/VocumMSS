"""
This script takes an already downloaded MUSDB18-hq and 
preprocess the audio to save spectrograms as np arrays. 
"""

import os
from tqdm import tqdm
import librosa
import numpy as np 

MUSDB_DIR = ""
PREPROCESS_OUT_DIR = "" 

def preprocess_musdb(): 
    for dir in tqdm(os.listdir(MUSDB_DIR)): 
        mixture = librosa.load(os.path.join(MUSDB_DIR, dir, 'mixture.wav'))



