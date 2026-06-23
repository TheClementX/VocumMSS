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

"""

import torch
from torch.utils.data import Dataset, DataLoader
import os 
from torchcodec.decoders import AudioDecoder
from tqdm import tqdm
import random
from typing import * 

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
        shape = (1, L), (1, L) = (mix, target)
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
"""
def verify_dynamic_dataset(test_dataset: DynamicStemDataset, break_length: int = 10): 
    test_dataloader = DataLoader(
        dataset=test_dataset, 
        batch_size=6
    )

    for i, b in enumerate(test_dataloader): 
        x, y = b
        print(f"target has shape {x.shape}, stems have shape {y.shape}")
        if i > break_length: break


"""
"""
def verify_static_dataset(test_dataset: StaticStemDataset, break_length: int = 10): 
    test_dataloader = DataLoader(
        dataset=test_dataset, 
        batch_size=1
    )

    for i, b in enumerate(test_dataloader): 
        x, y = b
        print(f"target has shape {x.shape}, stems have shape {y.shape}")
        if i > break_length: break


def main(): 
    test_dynamic_dataset = DynamicStemDataset(
        '/home/clem3nti/projects/vocum/musdb18hq/train',
        random_chunks=True, 
        random_tracks=True
    )

    test_static_dataset = StaticStemDataset(
        '/home/clem3nti/projects/vocum/musdb18hq/train'
    )

    verify_dynamic_dataset(test_dynamic_dataset)
    verify_static_dataset(test_static_dataset)

if __name__ == "__main__": 
    main()



