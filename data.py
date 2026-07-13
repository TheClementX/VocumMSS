"""
data.py

the Dataset classes for trainging and validating a MSS model. 
Two datasets are provided, DynamicStemDataset and StaticStemDataset. 

DynamicStemDataset: Used to create random windowed mixes of various stems in 
the dataset for demixing. One pass over the data is considered as having exactly
one random sampled window from each of the present songs.

StaticStemDataset: Used to load mix stem pairs for validation.

NOTES: 
    -> dataloaders could need a min length check
    -> StaticStemDataset is not batchable, will need some sort of 
    masking for this to increase speed. 
    -> could be some rounding errors with lengths that can lead to off 
    by one sizes. 

    -> Beware sampling mismatches in datasets that are not Musdb. These dataset 
    classes may have to be refactored to handle this if / when other datasets are 
    used. 

"""

import torch
from torch.utils.data import Dataset, DataLoader
import os 
from torchcodec.decoders import AudioDecoder
from tqdm import tqdm
import random
from typing import * 
import math

"""
load_info: 
    @brief: 
        parses the metadata info from the decoder object of a file. 
    @return: 
        a dictionary of info containing: sample_rate, channels, samples, duration
"""
def load_info(
    path: str
) -> dict: 
    
    info = dict()
    decoder = AudioDecoder(path)
    metadata = decoder.metadata

    info['sample_rate'] = metadata.sample_rate
    info['channels'] = metadata.num_channels
    info['duration'] = metadata.duration_seconds
    info['samples'] = info['duration'] * info['sample_rate']

    return info

"""
DynamicStemDataset:
    @brief:
        A dataset that supports random track and chunk mixing augmentations
    @pre: 
        This Dataset assumes that the provided root folder contains only 
        folders of songs. Each folder only contains: bass.wav, drums.wav
        vocals.wav, other.wav, mix.wav. 
    @references
        Open-Unmix reference: 
        https://github.com/sigsep/open-unmix-pytorch/blob/master/openunmix/data.py
"""
class DynamicStemDataset(Dataset): 
    def __init__(
        self, 
        root: str, 
        target_file: str = "vocals.wav",
        interference_files: list[str] = ["bass.wav", "drums.wav", "other.wav"], 
        duration: Optional[float] = 8.0, 
        random_chunks: bool = False, 
        random_tracks: bool = False, 
        sample_rate: float = 44100.0, 
        epoch_scale: int = 100
    ) -> None: 

        #save arguments 
        self.root = root
        self.target_file = target_file
        self.interference_files = interference_files
        self.duration = duration
        self.random_chunks = random_chunks
        self.random_tracks = random_tracks
        self.sample_rate = sample_rate
        self.epoch_scale = epoch_scale

        #get tracks
        self.get_tracks()


    def __len__(self) -> int: 
        return len(self.track_paths) * self.epoch_scale

    """
    __getitem__: 
        @breif:
            A function to return either random mixed stems or deterministic stems. 
            If self.random_chunks a random window in the selected stem will be 
            selected for mixing. If self.random_tracks a random track will be selected
            for all but the target track.
        @return: 
            returns a tuple including the mixed stems and target stem
            shape = (1,sample_rate * sec), (1,sample_rate * sec) = (mix, target)
        @notes: 
            could potentially have out of bound issues with durations
            that are too wide and overflow past the edge. 
    """
    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]: 
        #create mix of files
        idx = idx % len(self.track_paths)

        #get target stem only use random_tracks for interference clips
        target_path = self.track_paths[idx]
        target_decoder = AudioDecoder(os.path.join(self.root, target_path, self.target_file))
        if self.random_chunks: 
            start = random.uniform(0, self.min_durations[target_path]-self.duration)
        else: 
            start = 0
        end = start + self.duration
        target_audio = target_decoder.get_samples_played_in_range(start_seconds=start, stop_seconds=end).data

        mix = [target_audio]

        #get interference stems
        for file in self.interference_files: 
            if self.random_tracks:
                file_idx = random.randint(0, len(self.track_paths)-1)
            else: 
                file_idx = idx
            file_path = self.track_paths[file_idx]

            if self.random_chunks: 
                start = random.uniform(0, self.min_durations[file_path]-self.duration)
            else: 
                start = 0
            end = start+self.duration

            file_path = os.path.join(self.root, self.track_paths[file_idx], file)
            file_decoder = AudioDecoder(file_path)
            mix.append(file_decoder.get_samples_played_in_range(start_seconds=start, stop_seconds=end).data)
            
        mix_audio = torch.stack(mix)
        mix_audio = mix_audio.sum(dim=0)

        #normalize audio
        eps = 1e-8
        audio_peak = torch.max(torch.abs(mix_audio))
        scale = 1 / (audio_peak + eps)
        mix_audio = mix_audio * scale
        target_audio = target_audio * scale


        return target_audio, mix_audio


    """
    get_tracks: 
        @brief: 
            create a list of all the song directories and maintain
            a dictionary of the minimum length of each stem. This is 
            used ensure reads and writes are within the bounds of 
            any given set of audiofiles.
    """
    def get_tracks(self): 
        self.track_paths = os.listdir(self.root)
        self.min_durations = dict()

        progress = tqdm(self.track_paths, desc="DynamicDataSet Loading", leave=False)
        for dir in progress: 
            song_path = os.path.join(self.root, dir)
            sources = [os.path.join(song_path, source) for source in os.listdir(song_path)]
            min_duration = min([info['duration'] for info in map(load_info, sources)])
            self.min_durations[dir] = min_duration

        self.max_seq_len = max([dur for dur in self.min_durations.values()])

"""
StaticStemDataset
    @brief:
        a Dataset specifically for loading mix and stem pairs 
    @pre: 
        This Dataset assumes that the provided root folder contains only 
        folders of songs. Each folder only contains: bass.wav, drums.wav
        vocals.wav, other.wav, mix.wav. 
    @return
        returns a stem and mix pair
        shape = (1, L), (1, L) = (target, mix)
"""
class StaticStemDataset(Dataset): 
    def __init__(
        self, 
        root: str, 
        target_file: str = "vocals.wav", 
        interference_files: list[str] = ["bass.wav", "drums.wav", "other.wav"]

    ):  
        self.root = root 
        self.target_file = target_file
        self.interference_files = interference_files
        self.track_paths = [os.path.join(self.root, p) for p in tqdm(os.listdir(self.root), leave=False)]

    def __len__(self) -> int: 
        return len(self.track_paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]: 
        cur_path = self.track_paths[idx]
        target_decoder = AudioDecoder(os.path.join(cur_path, self.target_file))
        target_audio = target_decoder.get_all_samples().data

        mix = [target_audio]
        for file in self.interference_files: 
            file_decoder = AudioDecoder(os.path.join(cur_path, file))
            mix.append(file_decoder.get_all_samples().data)

        mix_audio = torch.stack(mix)
        mix_audio = mix_audio.sum(dim=0)

        return target_audio, mix_audio

"""
MultiMaskDynamicStemDataset:
    @brief:
        A dataset that supports random track and chunk mixing augmentations. 
        It is intended to return multiple target stems at the same time. 
        This version is icreated specifically for multi-mask models.
    @pre: 
        This Dataset assumes that the provided root folder contains only 
        folders of songs. Each folder only contains: bass.wav, drums.wav
        vocals.wav, other.wav, mix.wav. 
    @return 
        target_stems : (stems, chan, dur*sample_rate), mix_audio : (chan, dur*sample_rate)
"""
class MultiMaskDynamicStemDataset(Dataset): 
    def __init__(
        self, 
        root: str, 
        target_files: list[str] = ["vocals.wav", "bass.wav", "drums.wav", "other.wav"], 
        interference_files: list[str] = [], 
        duration: Optional[float] = 8.0, 
        random_chunks: bool = False, 
        random_tracks: bool = False, 
        sample_rate: float = 44100.0, 
        epoch_scale: int = 100
    ) -> None: 

        #save arguments 
        self.root = root
        self.target_files = target_files
        self.interference_files = interference_files
        self.duration = duration
        self.random_chunks = random_chunks
        self.random_tracks = random_tracks
        self.sample_rate = sample_rate
        self.epoch_scale = epoch_scale

        #get tracks
        self.get_tracks()


    def __len__(self) -> int: 
        return len(self.track_paths) * self.epoch_scale

    """
    __getitem__: 
        @breif:
            A function to return either random mixed stems or deterministic stems. 
            If self.random_chunks a random window in the selected stem will be 
            selected for mixing. If self.random_tracks a random track will be selected
            for all but the target track.
        @return: 
            returns a tuple including the mixed stems and target stem
            shape = (stems, chan, sample_rate * dur), (chan, sample_rate * dur) = (target, mix)
        @notes: 
            could potentially have out of bound issues with durations
            that are too wide and overflow past the edge. 
    """
    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]: 
        #create mix of files
        #get first target file
        idx = idx % len(self.track_paths)
        target_path = self.track_paths[idx]
        target_decoder = AudioDecoder(os.path.join(self.root, target_path, self.target_files[0]))
        if self.random_chunks: 
            start = random.uniform(0, self.min_durations[target_path]-self.duration)
        else: 
            start = 0
        end = start + self.duration
        target_audio = target_decoder.get_samples_played_in_range(start_seconds=start, stop_seconds=end).data

        target_mix = [target_audio]

        for i in range(1, len(self.target_files)): 
            file = self.target_files[i]
            #random indexing 
            if self.random_tracks:
                file_idx = random.randint(0, len(self.track_paths)-1)
            else: 
                file_idx = idx
            file_path = self.track_paths[file_idx]

            #random chunking
            if self.random_chunks: 
                start = random.uniform(0, self.min_durations[file_path]-self.duration)
            else: 
                start = 0
            end = start+self.duration
            
            file_path = os.path.join(self.root, self.track_paths[file_idx], file)
            file_decoder = AudioDecoder(file_path)
            target_mix.append(
                file_decoder.get_samples_played_in_range(start_seconds=start, stop_seconds=end).data
            )
        #(stems, chans, sample_rate * sec)
        target_stems = torch.stack(target_mix, dim=0)

        #get interference stems
        if self.interference_files: 
            interference_mix = []
            for file in self.interference_files: 
                if self.random_tracks:
                    file_idx = random.randint(0, len(self.track_paths)-1)
                else: 
                    file_idx = idx
                file_path = self.track_paths[file_idx]

                if self.random_chunks: 
                    start = random.uniform(0, self.min_durations[file_path]-self.duration)
                else: 
                    start = 0
                end = start+self.duration

                file_path = os.path.join(self.root, self.track_paths[file_idx], file)
                file_decoder = AudioDecoder(file_path)
                interference_mix.append(
                    file_decoder.get_samples_played_in_range(start_seconds=start, stop_seconds=end).data
                )
                
            interference_mix = torch.stack(interference_mix, dim=0)
            interference_mix = interference_mix.sum(dim=0)
            mix_audio = interference_mix + target_stems.sum(dim=0)
        else: 
            mix_audio = target_stems.sum(dim=0)

        #normalize audio
        eps = 1e-8
        audio_peak = torch.max(torch.abs(mix_audio))
        scale = 1 / (audio_peak + eps)
        mix_audio = mix_audio * scale
        target_stems = target_stems * scale

        return target_stems, mix_audio


    """
    get_tracks: 
        @brief: 
            create a list of all the song directories and maintain
            a dictionary of the minimum length of each stem. This is 
            used ensure reads and writes are within the bounds of 
            any given set of audiofiles.
    """
    def get_tracks(self): 
        self.track_paths = os.listdir(self.root)
        self.min_durations = dict()

        progress = tqdm(self.track_paths, desc="DynamicDataSet Loading", leave=False)
        for dir in progress: 
            song_path = os.path.join(self.root, dir)
            sources = [os.path.join(song_path, source) for source in os.listdir(song_path)]
            min_duration = min([info['duration'] for info in map(load_info, sources)])
            self.min_durations[dir] = min_duration

        self.max_seq_len = max([dur for dur in self.min_durations.values()])

"""
MultiMaskStaticStemDataset
    @brief:
        a Dataset specifically for loading mix and stem pairs in the context
        of multimask predicting models. 
    @pre: 
        This Dataset assumes that the provided root folder contains only 
        folders of songs. Each folder only contains: bass.wav, drums.wav
        vocals.wav, other.wav, mix.wav. 
    @return
        target_stems : (stems, chan, dur), mix_audio : (chan, dur)
"""
class MultiMaskStaticStemDataset(Dataset): 
    def __init__(
        self, 
        root: str, 
        target_files: list[str] = ["vocals.wav", "bass.wav", "drums.wav", "other.wav"], 
        interference_files: list[str] = []

    ):  
        self.root = root 
        self.target_files = target_files
        self.interference_files = interference_files
        self.track_paths = [os.path.join(self.root, p) for p in tqdm(os.listdir(self.root), leave=False)]

    def __len__(self) -> int: 
        return len(self.track_paths)

    """
    @returns: 
        target_stems: (stems, chans, sample_rate * sec)
        mix_audio: (chans, sample_rate * sec)
    """
    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]: 
        cur_path = self.track_paths[idx]

        target_mix = []
        for file in self.target_files: 
            target_decoder = AudioDecoder(os.path.join(cur_path, file))
            target_mix.append(target_decoder.get_all_samples().data)
        target_stems = torch.stack(target_mix, dim=0)

        if self.interference_files: 
            interference_mix = []
            for file in self.interference_files: 
                file_decoder = AudioDecoder(os.path.join(cur_path, file))
                interference_mix.append(file_decoder.get_all_samples().data)

            interference_mix = torch.stack(interference_mix, dim=0).sum(dim=0)
            mix_audio = interference_mix + torch.sum(target_stems, dim=0)
        else: 
            mix_audio = torch.sum(target_stems, dim=0)

        return target_stems, mix_audio

"""
PreferenceDataset

    @breif: 
        a dataset that is meant for DPO loss. This current implementation
        is simply a skeleton meant for use with the scramble phase function to make 
        a randomly scrambled phase dataset. Correct implementations will likely differ
        for each type of preference dataset.
    @return 
        yw : (chan, sr * dur), yl : (chan, sr * dur), x : (chan, sr * dur)
"""
class PreferenceDataset(Dataset): 
    def __init__(
        self, 
        root: str, 
        target_file: str = "vocals.wav",
        interference_files: list[str] = ["bass.wav", "drums.wav", "other.wav"], 
        duration: Optional[float] = 8.0, 
        random_chunks: bool = False, 
        random_tracks: bool = False, 
        sample_rate: float = 44100.0, 
        epoch_scale: int = 100
    ): 
        #save arguments 
        self.root = root
        self.target_file = target_file
        self.interference_files = interference_files
        self.duration = duration
        self.random_chunks = random_chunks
        self.random_tracks = random_tracks
        self.sample_rate = sample_rate
        self.epoch_scale = epoch_scale

        #get tracks
        self.get_tracks()

    def __len__(self): 
        return len(self.track_paths) * self.epoch_scale

    """
    @returns: 
        returns yw, yl, x
        shape = (1, L), (1, L), (1, L) = (yw, yl, mix)
    """
    def __getitem__(
        self, idx: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        #create mix of files
        idx = idx % len(self.track_paths)

        #get target stem only use random_tracks for interference clips
        target_path = self.track_paths[idx]
        target_decoder = AudioDecoder(os.path.join(self.root, target_path, self.target_file))
        if self.random_chunks: 
            start = random.uniform(0, self.min_durations[target_path]-self.duration)
        else: 
            start = 0
        end = start + self.duration
        target_audio = target_decoder.get_samples_played_in_range(start_seconds=start, stop_seconds=end).data

        mix = [target_audio]

        #get interference stems
        for file in self.interference_files: 
            if self.random_tracks:
                file_idx = random.randint(0, len(self.track_paths)-1)
            else: 
                file_idx = idx
            file_path = self.track_paths[file_idx]

            if self.random_chunks: 
                start = random.uniform(0, self.min_durations[file_path]-self.duration)
            else: 
                start = 0
            end = start+self.duration

            file_path = os.path.join(self.root, self.track_paths[file_idx], file)
            file_decoder = AudioDecoder(file_path)
            mix.append(file_decoder.get_samples_played_in_range(start_seconds=start, stop_seconds=end).data)
            
        mix_audio = torch.stack(mix)
        mix_audio = mix_audio.sum(dim=0)

        #normalize audio
        eps = 1e-8
        audio_peak = torch.max(torch.abs(mix_audio))
        scale = 1 / (audio_peak + eps)
        mix_audio = mix_audio * scale
        target_audio = target_audio * scale


        return target_audio, target_audio, mix_audio

    """
    get_tracks: 
        @brief: 
            create a list of all the song directories and maintain
            a dictionary of the minimum length of each stem. This is 
            used ensure reads and writes are within the bounds of 
            any given set of audiofiles.
    """
    def get_tracks(self): 
        self.track_paths = os.listdir(self.root)
        self.min_durations = dict()

        progress = tqdm(self.track_paths, desc="PreferenceDataset Loading", leave=False)
        for dir in progress: 
            song_path = os.path.join(self.root, dir)
            sources = [os.path.join(song_path, source) for source in os.listdir(song_path)]
            min_duration = min([info['duration'] for info in map(load_info, sources)])
            self.min_durations[dir] = min_duration

        self.max_seq_len = max([dur for dur in self.min_durations.values()])

"""
phase_scramble
@brief: 
    scrambles the phase by adding a subtracting a small amount
    pulled from a uniform(-delta, +delta). 
@params: 
    x: a complex valued tensor of audio wavs of shape (B, chan, L)
@returns: 
"""
def phase_scramble(
    x: torch.Tensor, 
    n_fft: int, 
    hop_length: int, 
    win_length: int, 
    delta: float = 2 * math.pi, 
) -> torch.Tensor: 
    B, chan, L = x.shape
    x = x.view(-1, L)

    window_fn = torch.hann_window(win_length, device=x.device)
    spectrograms = torch.stft(
        x, 
        n_fft, 
        hop_length=hop_length,
        win_length=win_length,
        window=window_fn, 
        center=True,
        return_complex=True
    )

    magnitudes = torch.abs(spectrograms)
    phase = torch.angle(spectrograms)
    phase_delta = torch.empty(spectrograms.shape, device=x.device).uniform_(-delta, delta)
    phase = phase + phase_delta

    scrambled_spec = torch.polar(magnitudes, phase)

    scrambled_audio = torch.istft(
        scrambled_spec, 
        n_fft, 
        hop_length=hop_length,
        win_length=win_length,
        window=window_fn, 
        center=True,
        length=L
    )

    return scrambled_audio.reshape(B, chan, L)

"""
"""
def verify_dynamic_dataset(test_dataset: DynamicStemDataset, break_length: int = 10) -> None: 
    test_dataloader = DataLoader(
        dataset=test_dataset, 
        batch_size=6
    )

    print("================== Verifying single mask dynamic dataset =================")
    for i, b in enumerate(test_dataloader): 
        x, y = b
        print(f"target has shape {x.shape}, stems have shape {y.shape}")
        if i > break_length: break
    print("================================ Verified ================================\n\n")


"""
"""
def verify_static_dataset(test_dataset: StaticStemDataset, break_length: int = 10) -> None: 
    test_dataloader = DataLoader(
        dataset=test_dataset, 
        batch_size=1
    )

    print("================== Verifying single mask static dataset =================")
    for i, b in enumerate(test_dataloader): 
        x, y = b
        print(f"target has shape {x.shape}, stems have shape {y.shape}")
        if i > break_length: break
    print("================================ Verified ================================\n\n")

"""
"""
def verify_multi_mask_dynamic_dataset(
    test_dataset: MultiMaskDynamicStemDataset, break_length: int = 10
) -> None: 
    test_dataloader = DataLoader(
        dataset=test_dataset, 
        batch_size=1
    )

    print("================== Verifying multi mask dyamic dataset ==================")
    for i, b in enumerate(test_dataloader): 
        x, y = b
        print(f"target has shape {x.shape}, stems have shape {y.shape}")
        if i > break_length: break
    print("================================ Verified ================================\n\n")

"""
"""
def verify_multi_mask_static_dataset(
    test_dataset: MultiMaskStaticStemDataset, break_length: int = 10
) -> None: 
    test_dataloader = DataLoader(
        dataset=test_dataset, 
        batch_size=1
    )

    print("================== Verifying multi mask static dataset ==================")
    for i, b in enumerate(test_dataloader): 
        x, y = b
        print(f"target has shape {x.shape}, stems have shape {y.shape}")
        if i > break_length: break
    print("================================ Verified ================================\n\n")

"""
"""
def verify_preference_dataset(test_dataset: PreferenceDataset, break_length: int = 10) -> None: 
    test_dataloader = DataLoader(
        dataset=test_dataset, 
        batch_size=1
    )

    print("================== Verifying preference dataset ==========================")
    for i, b in enumerate(test_dataloader): 
        yw, yl, x = b
        print(f"yw shape: {yw.shape}, yl shape: {yl.shape}, x shape: {x.shape}")
        if i > break_length: break
    print("================================ Verified ================================\n\n")

def main(): 
    test_path = '/ocean/projects/cis260059p/lundgren/Vocum/musdb18-hq/train'
    test_dynamic_dataset = DynamicStemDataset(
        test_path,
        random_chunks=True, 
        random_tracks=True
    )

    test_static_dataset = StaticStemDataset(
        test_path
    )

    test_multi_mask_dynamic_dataset = MultiMaskDynamicStemDataset(
        test_path, 
        random_chunks=True, 
        random_tracks=True
    )

    test_multi_mask_static_dataset = MultiMaskStaticStemDataset(
        test_path
    )

    test_preference_dataset = PreferenceDataset(
        test_path, 
        random_chunks=True, 
        random_tracks=True
    )

    verify_dynamic_dataset(test_dynamic_dataset, break_length=1)
    verify_static_dataset(test_static_dataset, break_length=1)
    verify_multi_mask_dynamic_dataset(test_multi_mask_dynamic_dataset, break_length=1)
    verify_multi_mask_static_dataset(test_multi_mask_static_dataset, break_length=1)
    verify_preference_dataset(test_preference_dataset, break_length=1)

if __name__ == "__main__": 
    main()



