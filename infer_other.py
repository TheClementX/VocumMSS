import os 
import librosa
import soundfile as sf
import numpy as np
from tqdm import tqdm

FILE_PATH = '/home/clem3nti/projects/vocum/trial_songs' 


def create_infered_mixture(): 

    songs_dirs = os.listdir(FILE_PATH)
    bar = tqdm(
        songs_dirs, 
        leave=False, 
        desc="Creating Inference Mixtures", 
        dynamic_ncols=True
    )

    for dir in bar: 
        inf_vocals_path = os.path.join(FILE_PATH, dir, dir + '_vocals_inf.wav')
        # inf_bass_path = os.path.join(FILE_PATH, dir, dir + '_bass_inf.wav')
        # inf_drums_path = os.path.join(FILE_PATH, dir, dir + '_drums_inf.wav')
        mix_path = os.path.join(FILE_PATH, dir, 'mixture.wav')

        inf_vocals_audio, _ = librosa.load(inf_vocals_path, sr=None, mono=False)
        # inf_bass_audio, _ = librosa.load(inf_bass_path, sr=None, mono=False)
        # inf_drums_audio, _ = librosa.load(inf_drums_path, sr=None, mono=False)

        mix_audio, m_sr = librosa.load(mix_path, sr=None, mono=False)

        no_stem_audio = mix_audio - inf_vocals_audio #- inf_bass_audio - inf_drums_audio
        no_stem_audio = no_stem_audio.T

        write_path = os.path.join(FILE_PATH, dir, 'other_inf.wav')
        print(write_path)
        sf.write(write_path, no_stem_audio, m_sr)

if __name__ == "__main__": 
    create_infered_mixture()
