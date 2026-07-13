"""
train.py

The functions for training and validating one epoch of a 
BSRoformer. Validation uses signal distortion ratio implemented
in torch metrics. We could possibly SISDR as well or independently. 
"""

import torch
import torch.nn as nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.data import DataLoader
from torch.amp import GradScaler
from tqdm import tqdm
from torchmetrics.audio import SignalDistortionRatio
import os
import torch.nn.functional as f
from inference import * 

"""
AverageMeter

@brief: 
    Tracks and computes the running average of a scalar metric.
"""
class AverageMeter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0.0
        self.avg = 0.0
        self.sum = 0.0
        self.count = 0

    def update(self, val, n: int = 1):
        self.val = float(val)
        self.sum += val * n
        self.count += n
        self.avg = self.sum / max(self.count, 1)


class TensorAverageMeter:
    def __init__(
        self, 
        dims: tuple[int], 
        device: str = 'cuda'
    ) -> None:
        self.dims = dims
        self.reset()

    def reset(self) -> None:
        self.val = torch.zeros(self.dims)
        self.avg = torch.zeros(self.dims)
        self.sum = torch.zeros(self.dims)
        self.count = 0

    def update(self, val: torch.Tensor, n: int = 1) -> None:
        self.val = val
        self.sum = self.sum + val * n
        self.count += n
        self.avg = self.sum / max(self.count, 1)

"""
Metrics

@brief: 
    a class to estimate metrics over a batch. 

    Supported Metrics: 
        -> SDR
        -> average absolute inverted phase summation
        -> phase coherence
"""
class Metrics(): 
    def __init__(
        self, 
        n_fft: int = 2048, 
        hop_length: int = 512, 
        win_length: int = 2048, 
        device: str = "cuda"
    ) -> None: 
        self.n_fft = n_fft
        self.bins = (n_fft//2) + 1
        self.hop_length = hop_length
        self.win_length = win_length
        self.device = device
        self.metrics = dict()
        self.window_fn = torch.hann_window(self.win_length, device=self.device)

        self.sdr_calc = SignalDistortionRatio().to(device)
        self.aaips_meter = AverageMeter()
        self.per_bin_pc_meter = TensorAverageMeter((self.bins), device=self.device)
        self.pc_meter = AverageMeter()

    """
    @params 
        @pre: mask dimension must be combined with batch dimension
        real valued audio waveform
        preds : (B, chan, L), targets : (B, chan, L)
    """
    def signal_distortion_ratio(
        self, 
        preds: torch.Tensor, 
        targets: torch.Tensor
    ) -> float: 
        cur_sdr = self.sdr_calc(preds, targets).item()
        return cur_sdr

    """
    @params: 
        @pre: mask dimension must be combined with batch dimension
        real valued audio waveform
        preds : (B, chan, L), targets : (B, chan, L)
    """
    def average_abs_inverted_phase_summation(
        self, 
        preds: torch.Tensor, 
        targets: torch.Tensor
    ) -> float: 
        aaips = torch.abs(targets - preds).mean(dim=(0,1,2)).item()
        self.aaips_meter.update(aaips)
        return aaips

    """
    @params: 
        @pre: mask dimension must be combined with batch dimension
        complex spectrograms
        preds : (B, chan, F, L), targets : (B, chan, F, L)
    """
    def per_bin_phase_coherence(
        self, 
        preds: torch.Tensor, 
        targets: torch.Tensor
    ) -> torch.Tensor: 
        pred_phase = torch.angle(preds)
        tar_phase = torch.angle(targets)
        cos_dif = torch.cos(tar_phase - pred_phase)
        coherence_vector = cos_dif.mean(dim=(0, 1, 3))
        self.per_bin_pc_meter.update(coherence_vector)

        return coherence_vector
        

    """
    @params: 
        @pre: mask dimension must be combined with batch dimension
        complex spectrograms
        preds : (B, chan, F, L), targets : (B, chan, F, L)
    """
    def avg_phase_coherence(
        self, 
        preds: torch.Tensor, 
        targets: torch.Tensor
    ) -> float: 
        pred_phase = torch.angle(preds)
        tar_phase = torch.angle(targets)

        cos_dif = torch.cos(tar_phase - pred_phase)
        phase_coherence = cos_dif.mean(dim=(0, 1, 2, 3)).item()
        self.pc_meter.update(phase_coherence)

        return phase_coherence

    def get_batch_metrics(
        self, preds: torch.Tensor, targets: torch.Tensor
    ) -> dict: 
        #get spectrograms
        epoch_metrics = dict()
        with torch.no_grad(): 
            p_spec = torch.stft(
                preds, 
                self.n_fft, 
                hop_length=self.hop_length,
                win_length=self.win_length,
                window=self.window_fn, 
                center=True,
                return_complex=True
            )

            t_spec = torch.stft(
                targets, 
                self.n_fft, 
                hop_length=self.hop_length,
                win_length=self.win_length,
                window=self.window_fn, 
                center=True,
                return_complex=True
            )

            epoch_metrics["sdr"]  = self.signal_distortion_ratio(preds, targets)
            epoch_metrics["absolute_inverted_phase_sum"] = (
                self.average_abs_inverted_phase_summation(preds, targets)
            )
            epoch_metrics["phase_coherence"] = (
                self.avg_phase_coherence(p_spec, t_spec)
            )
            epoch_metrics["per_bin_phase_coherence"] = (
                self.per_bin_phase_coherence(p_spec, t_spec)
            )

        return epoch_metrics

    """
    @pre: 
        In order to increase efficiency, collapse multi mask tensors of
        shape (B, masks, chan, L) -> (B*masks, chan, L)
    """
    def get_avg_metrics(self) -> dict: 
        self.metrics["avg_sdr"]  = self.sdr_calc.compute().item()
        self.metrics["avg_absolute_inverted_phase_sum"] = (
            self.aaips_meter.avg
        )
        self.metrics["avg_phase_coherence"] = (
            self.pc_meter.avg
        )
        self.metrics["avg_per_bin_phase_coherence"] = (
            self.per_bin_pc_meter.avg.tolist()
        )

        return self.metrics

    def reset_metrics(self) -> None: 
        self.sdr_calc.reset()
        self.metrics = dict()
        self.aaips_meter.reset()
        self.per_bin_pc_meter.reset()
        self.pc_meter.reset()

"""
save_train_state

@brief: 
    Used for checkpointing training state after
    each epoch. Requires a save directory
"""
def save_train_state(
    model: nn.Module,  
    optimizer: Optimizer, 
    scheduler: LRScheduler, 
    metric: dict, 
    epoch: int, 
    path: str, 
    name: str = "train_state.pth"
) -> None: 
    torch.save({
        "model_state_dict" : model.state_dict(), 
        "optimizer_state_dict" : optimizer.state_dict(), 
        "scheduler_state_dict" : scheduler.state_dict(), 
        "metric" : metric, 
        "epoch" : epoch, 
    }, os.path.join(path, name))

"""
load_train_state

@breif: 
    loads a saved training checkpoint and returns the current 
    epoch. Requires a save file in .pth format
@return: 
    the epoch and the metric dictionary
"""
def load_train_state(
    model: nn.Module, 
    optimizer: Optimizer, 
    scheduler: LRScheduler, 
    path: str, 
) -> tuple: 
    state = torch.load(path)
    model.load_state_dict(state["model_state_dict"])
    optimizer.load_state_dict(state["optimizer_state_dict"])
    scheduler.load_state_dict(state["scheduler_state_dict"])

    return state["epoch"], state["metric"]

def save_model_state(
    model: nn.Module, 
    name: str, 
    path: str
) -> None:
    torch.save(model.state_dict(), os.path.join(path, name))

def load_model_state(
    model: nn.Module, 
    path: str
) -> None:
    state = torch.load(path)
    model.load_state_dict(state)

"""
train_epoch

@breif: 
    Trains one epoch utilizing autocasting and gradscaling. 
@returns 
    A dictionary containingn the final lr (lr), the average epoch loss
    (train_avg_loss), and the peak memory usage (train_peak_mem)
"""
def train_epoch(
    model: nn.Module, 
    multi_mask: bool, 
    dataloader: DataLoader,
    optimizer: Optimizer, 
    scheduler: LRScheduler, 
    criterion: nn.Module, 
    scaler: GradScaler, 
    grad_acum: bool = False, 
    acum_steps: int = 8, 
    device: str = "cuda", 
    batch_scheduler: bool = True
) -> dict:
    model.train()
    optimizer.zero_grad()
    loss_meter = AverageMeter()
    batch_loss = 0

    progress = tqdm(
        enumerate(dataloader), 
        desc="Training Loop", 
        dynamic_ncols=True, 
        leave=False, 
        total=len(dataloader)
    )

    current_mem = 0
    peak_mem = 0
    total_norm=None
    for i, example in progress: 
        targets, mix = example
        targets, mix = targets.to(device), mix.to(device)

        #mixed precision calculate loss
        with torch.amp.autocast(device_type=device, dtype=torch.bfloat16):
            predictions = model(mix)
            #combine batch and mask dimensions
            if multi_mask: 
                _, _, chan, L = targets.shape
                targets = targets.view(-1, chan, L)
                predictions = predictions.view(-1, chan, L)
            loss = criterion(predictions, targets)

            if grad_acum: 
                loss /= acum_steps

        #set batch loss based on gradient accumulation
        if grad_acum: batch_loss += loss.item()
        else: batch_loss = loss.item()

        #backward pass
        scaler.scale(loss).backward()

        #gradient descent step 
        if (
            grad_acum and (i+1) % acum_steps == 0 or 
            grad_acum and (i+1) == len(dataloader) or
            not grad_acum
        ): 
            loss_meter.update(batch_loss)
            #gradient clipping
            scaler.unscale_(optimizer)
            total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

            #update step
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

            if batch_scheduler: scheduler.step()
            batch_loss = 0

        #track memory usage
        if device == "cuda":
            current_mem = torch.cuda.memory_allocated() / (1024 ** 3)
            peak_mem = torch.cuda.max_memory_allocated() / (1024 ** 3)

        progress.set_postfix(
            loss=f"{loss_meter.val:.2f}", 
            avg_loss=f"{loss_meter.avg:.2f}", 
            lr=f"{optimizer.param_groups[0]['lr']:.6f}", 
            cur_mem=f"{current_mem:.2f}GB", 
            max_mem=f"{peak_mem:.2f}GB", 
            total_norm=f"{total_norm}"
        )


    if not batch_scheduler: scheduler.step()

    metrics = {
        "train_avg_loss": loss_meter.avg, 
        "train_peak_mem": peak_mem, 
        "lr": optimizer.param_groups[0]['lr'], 
        "total_norm": total_norm
    }

    return metrics

"""
single_mask_validate_epoch

@breif: 
    Validates one epoch of a single mask model
@returns 
    A dictionary containingn the average validation loss (val_avg_loss), 
    the average SDR (avg_sdr), and the peak memory usage (val_peak_mem)
"""
def single_mask_validate_epoch(
    model: nn.Module, 
    dataloader: DataLoader,
    criterion: nn.Module, 
    scaler: GradScaler, 
    device: str = "cuda"
) -> dict: 
    model.eval()
    metrics_meter = Metrics()
    loss_meter = AverageMeter()

    progress = tqdm(
        dataloader, 
        desc="Validation Loop", 
        dynamic_ncols=True, 
        leave=False, 
    )

    current_mem = 0
    peak_mem = 0
    for example in progress: 
        target, mix = example
        target, mix = target.to(device), mix.to(device)

        #mixed precision calculate loss
        with torch.amp.autocast(device_type=device):
            with torch.inference_mode(): 
                prediction = run_inference_ola(
                    model,  
                    mix, 
                    chunk_size = 6*44100, 
                    hop_size = 3*44100, 
                    batch_size = 4
                )

                loss = criterion(prediction, target)

        cur_metrics = metrics_meter.get_batch_metrics(prediction, target)
        avg_metrics = metrics_meter.get_avg_metrics()
        #calculate validation loss
        batch_loss = loss.item()
        loss_meter.update(batch_loss)

        #track memory usage
        if device == "cuda":
            current_mem = torch.cuda.memory_allocated() / (1024 ** 3)
            peak_mem = torch.cuda.max_memory_allocated() / (1024 ** 3)

        progress.set_postfix(
            loss=f"{batch_loss:.4f}", 
            avg_loss=f"{loss_meter.avg:.4f}", 
            cur_sdr=f"{cur_metrics['sdr']:.4f}", 
            avg_sdr=f"{avg_metrics['avg_sdr']:.4f}", 
            aaips=f"{cur_metrics['absolute_inverted_phase_sum']:.4f}", 
            phase_coherence=f"{cur_metrics['phase_coherence']:.4f}", 
            cur_mem=f"{current_mem}GB", 
            max_mem=f"{peak_mem}GB"
        )


    metrics = {
        "val_avg_loss": loss_meter.avg, 
        "avg_sdr": metrics_meter.get_metrics()["avg_sdr"], 
        "val_peak_mem": peak_mem, 
    }

    metrics.update(metrics_meter.get_avg_metrics())

    return metrics

"""
multi_mask_validate_epoch

@breif: 
    Validates one epoch of a multi mask model
@returns 
    A dictionary containingn the average validation loss (val_avg_loss), 
    the average SDR (avg_sdr), and the peak memory usage (val_peak_mem)
"""
def multi_mask_validate_epoch(
    model: nn.Module, 
    dataloader: DataLoader,
    criterion: nn.Module, 
    scaler: GradScaler, 
    device: str = "cuda"
) -> dict: 
    model.eval()
    metrics_meter = Metrics()
    loss_meter = AverageMeter()

    progress = tqdm(
        dataloader, 
        desc="Validation Loop", 
        dynamic_ncols=True, 
        leave=False, 
    )

    current_mem = 0
    peak_mem = 0
    for example in progress: 
        target, mix = example
        target, mix = target.to(device), mix.to(device)

        #mixed precision calculate loss
        with torch.amp.autocast(device_type=device):
            with torch.inference_mode(): 
                prediction = run_inference_ola_multi_mask(
                    model,  
                    mix, 
                    chunk_size = 6*44100, 
                    hop_size = 3*44100, 
                    batch_size = 4
                )

                _, _, chan, L = targets.shape
                targets = targets.view(-1, chan, L)
                predictions = predictions.view(-1, chan, L)
                loss = criterion(prediction, target)

        cur_metrics = metrics_meter.get_batch_metrics(prediction, target)
        avg_metrics = metrics_meter.get_avg_metrics()
        #calculate validation loss
        batch_loss = loss.item()
        loss_meter.update(batch_loss)

        #track memory usage
        if device == "cuda":
            current_mem = torch.cuda.memory_allocated() / (1024 ** 3)
            peak_mem = torch.cuda.max_memory_allocated() / (1024 ** 3)

        progress.set_postfix(
            loss=f"{batch_loss:.4f}", 
            avg_loss=f"{loss_meter.avg:.4f}", 
            cur_sdr=f"{cur_metrics['sdr']:.4f}", 
            avg_sdr=f"{avg_metrics['avg_sdr']:.4f}", 
            aaips=f"{cur_metrics['absolute_inverted_phase_sum']:.4f}", 
            phase_coherence=f"{cur_metrics['phase_coherence']:.4f}", 
            cur_mem=f"{current_mem}GB", 
            max_mem=f"{peak_mem}GB"
        )


    metrics = {
        "val_avg_loss": loss_meter.avg, 
        "avg_sdr": metrics_meter.get_metrics()["avg_sdr"], 
        "val_peak_mem": peak_mem, 
    }

    metrics.update(metrics_meter.get_avg_metrics())

    return metrics

"""
get_bins 

@brief: 
    a function to construct the bins necessary for a BSRoformer. 
    edit the cutoffs and bin numbers to create a different mapping. 
    Theres probably a smarter way to make this function. 
@params: 
    sr: the sample_rate of the BSRoformer
    n_fft: the n_fft for your spectrograms
"""
def get_bins(sr: float, n_fft: int, verbose: bool = False) -> list[int]: 
    bins = []
    freq_per_bin = sr / n_fft
    num_bins = n_fft // 2 + 1
    stop_idx = None
    cur_freq, cur_bin = 0, 0

    while cur_bin < num_bins: 
        cur_freq = cur_bin * freq_per_bin
        if verbose: 
            print(f"Bin {cur_bin}: {cur_freq}hz")
        if cur_freq < 1000: 
            bins.append(2)
            cur_bin += 2
        elif 1000 <= cur_freq and cur_freq < 2000: 
            bins.append(4)
            cur_bin += 4
        elif 2000 <= cur_freq and cur_freq < 4000: 
            bins.append(12)
            cur_bin += 12
        elif 4000 <= cur_freq and cur_freq < 8000: 
            bins.append(24)
            cur_bin += 24
        elif 8000 <= cur_freq and cur_freq < 16000: 
            bins.append(48)
            cur_bin += 48
        elif cur_freq >= 16000: 
            stop_idx = cur_bin
            break

    final_bins = (num_bins - stop_idx) // 2
    bins.extend([final_bins, final_bins])
    if sum(bins) == num_bins-1: bins[-1] += 1

    return bins
