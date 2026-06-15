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
    def __init__(self) -> None: 
        self.metrics = dict()
        self.sdr_calc = SignalDistortionRatio()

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
    each epoch. 
"""
def save_train_state(
    model: nn.Module,  
    optimizer: Optimizer, 
    scheduler: LRScheduler, 
    metric: dict, 
    epoch: int, 
    path: str
) -> None: 
    torch.save({
        "model_state_dict" : model.state_dict(), 
        "optimizer_state_dict" : optimizer.state_dict(), 
        "scheduler_state_dict" : scheduler.state_dict(), 
        "metric" : metric, 
        "epoch" : epoch, 
    }, path)

"""
load_train_state

@breif: 
    loads a saved training checkpoint and returns the current 
    epoch.
@return: 
    the epoch and the metric dictionary
"""
def load_train_state(
    model: nn.Module, 
    optimizer: Optimizer, 
    scheduler: LRScheduler, 
    path: str
) -> tuple: 
    state = torch.load(path)
    model.load_state_dict(state["model_state_dict"])
    optimizer.load_state_dict(state["optimizer_state_dict"])
    scheduler.load_state_dict(state["scheduler_state_dict"])

    return state["epoch"], state["metric"]

def save_model_state(
    model: nn.Module, 
    path: str
) -> None:
    torch.save(model.state_dict(), path)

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
    (avg_loss), and the peak memory usage (peak_mem)
"""
def train_epoch(
    model: nn.Module, 
    dataloader: DataLoader,
    optimizer: Optimizer, 
    scheduler: LRScheduler, 
    criterion: nn.Module, 
    scaler: GradScaler, 
    device: str = "cuda", 
    batch_scheduler: bool = True
) -> dict:
    model.train()
    loss_meter = AverageMeter()

    progress = tqdm(
        dataloader, 
        desc="Training Loop", 
        dynamic_ncols=True, 
        leave=False, 
    )

    current_mem = 0
    peak_mem = 0
    for example in progress: 
        optimizer.zero_grad()
        targets, mix = example
        targets, mix = targets.to(device), mix.to(device)

        #mixed precision calculate loss
        with torch.amp.autocast(device_type=device):
            predictions = model(mix)
            loss = criterion(predictions, targets)

        batch_loss = loss.item()
        loss_meter.update(batch_loss)

        #backward pass
        scaler.scale(loss).backward()

        #gradient clipping
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

        #gradient descent step 
        scaler.step(optimizer)
        scaler.update()

        #track memory usage
        if device == "cuda":
            current_mem = torch.cuda.memory_allocated() / (1024 ** 3)
            peak_mem = torch.cuda.max_memory_allocated() / (1024 ** 3)

        progress.set_postfix(
            loss=f"{batch_loss:.4f}", 
            avg_loss=f"{loss_meter.avg:.4f}", 
            lr=f"{optimizer.param_groups[0]['lr']:.6f}", 
            cur_mem=f"{current_mem}GB", 
            max_mem=f"{peak_mem}GB"
        )

        if batch_scheduler: scheduler.step()

    if not batch_scheduler: scheduler.step()

    metrics = {
        "avg_loss": loss_meter.avg, 
        "peak_mem": peak_mem, 
        "lr": optimizer.param_groups[0]['lr'], 
    }

    return metrics

"""
validate_epoch

@breif: 
    Validates one epoch using SDR
@returns 
    A dictionary containingn the average validation loss (avg_loss), 
    the average SDR (avg_sdr), and the peak memory usage (peak_mem)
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
        targets, mix = example
        targets, mix = targets.to(device), mix.to(device)

        #mixed precision calculate loss
        with torch.amp.autocast(device_type=device):
            with torch.inference_mode(): 
                predictions = model(mix)
                loss = criterion(predictions, targets)

        cur_sdr = metrics_meter.signal_distortion_ratio(predictions, targets)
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
        "avg_loss": loss_meter.avg, 
        "avg_sdr": metrics_meter.get_metrics()["avg_sdr"], 
        "peak_mem": peak_mem, 
    }

    return metrics
