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

"""
Metrics

@brief: 
    a class to estimate metrics over a batch. 
    At the moment the only relevant metric used is the
    signal distortion ratio (SDR). 
"""
class Metrics(): 
    def __init__(self, device: str = "cuda") -> None: 
        self.metrics = dict()
        self.sdr_calc = SignalDistortionRatio().to(device)

    def signal_distortion_ratio(
        self, 
        preds: torch.Tensor, 
        targets: torch.Tensor
    ) -> float: 
        cur_sdr = self.sdr_calc(preds, targets).item()
        return cur_sdr

    def get_metrics(self) -> dict: 
        self.metrics["avg_sdr"]  = self.sdr_calc.compute().item()
        return self.metrics

    def reset_metrics(self) -> None: 
        self.sdr_calc.reset()
        self.metrics = dict()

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
run_inference_ola

@brief: 
    overlap and average function to demix an entire 
    mixed song. use pytorches fold and unfold functionality
    to perform this operation. This operation is not batched
    and only happens on 1 example at a time. 
@params: 
    mix: (B, chan, L)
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
        batch = batch.squeeze(1) #squeeze out batch dim = 1
        processed = model(batch)
        windowed = processed * window

        for i in range(batch.shape[0]): 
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
validate_epoch

@breif: 
    Validates one epoch using SDR. 
@returns 
    A dictionary containingn the average validation loss (val_avg_loss), 
    the average SDR (avg_sdr), and the peak memory usage (val_peak_mem)
"""
def validate_epoch(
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

        cur_sdr = metrics_meter.signal_distortion_ratio(prediction, target)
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
            cur_sdr=f"{cur_sdr:.4f}", 
            avg_sdr=f"{metrics_meter.get_metrics()['avg_sdr']:.4f}", 
            cur_mem=f"{current_mem}GB", 
            max_mem=f"{peak_mem}GB"
        )


    metrics = {
        "val_avg_loss": loss_meter.avg, 
        "avg_sdr": metrics_meter.get_metrics()["avg_sdr"], 
        "val_peak_mem": peak_mem, 
    }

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
