"""
train_script.py

the sript used for training a BSRoformer

Note: 
    run before starting: 
    export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
"""

import torch
from model import *
from data import *
from torch.utils.data import DataLoader
import wandb
from train import * 
import os
from torchinfo import summary

#device and seeding setup
ABLATION_NAME = "MutliMask-BSRoformer-Test:1"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 0
RESUME = False
SAVE_PATH = "/ocean/projects/cis260059p/lundgren/Vocum/checkpoints/multi_mask"
LOAD_PATH = "/ocean/projects/cis260059p/lundgren/Vocum/checkpoints/train_state.pth"

torch.manual_seed(SEED) 
torch.cuda.manual_seed_all(SEED)
print(f"Device: {DEVICE}, Seed: {SEED}")

#ablation config
config ={
    #model parms
    'num_heads': 8, 
    'num_masks': 4, 
    'multi_mask': True,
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

    #hyperparams
    'lr': 5e-4, 
    'batch_size': 16, 
    'sample_rate': 44100.0,
    'epochs': 300, 
    'warmup_epochs': 10, 
    'grad_acum': True, 
    'grad_acum_steps': 4, 

    #dataset_params
    'root': "/ocean/projects/cis260059p/lundgren/Vocum/musdb18-hq", 
    'target_files': ['vocals.wav', 'bass.wav', 'drums.wav', 'other.wav'], 
    'interference_files': [], 
    'duration': 6.0, 
    'random_chunks': True, 
    'random_tracks': True, 

    #dataloader params
    'num_workers': 12, 
    'pin_memory': True,
    'persistent_workers': False, 
    'prefetch_factor': 4,

    #util params
    'use_wandb': False
}

#sum(band_dims) = n_fft/2 + 1
config['band_dims'] = get_bins(config['sample_rate'], config['n_fft'])

#data setup
train_dataset = MultiMaskDynamicStemDataset(
    os.path.join(config['root'], 'train'), 
    config['target_files'], 
    config['interference_files'], 
    config['duration'], 
    config['random_chunks'], 
    config['random_tracks'], 
    config['sample_rate']
)
#config['max_seq_len'] = train_dataset.max_seq_len (true max lenght)
config['max_seq_len'] = int(config['duration'] * config['sample_rate'])
print(f"train_dataset: num examples = {len(train_dataset)}")

val_dataset = MultiMaskStaticStemDataset(
    os.path.join(config['root'], 'test'), 
    config['target_files'], 
    config['interference_files']
)
print(f"val_dataset: num examples = {len(val_dataset)}")

train_loader = DataLoader(
    dataset = train_dataset,
    batch_size=config['batch_size'],
    num_workers=config['num_workers'], 
    persistent_workers=config['persistent_workers'], 
    pin_memory=config['pin_memory'], 
    prefetch_factor=config['prefetch_factor'], 
    shuffle=True
)

val_loader = DataLoader(
    dataset = val_dataset,
    batch_size=1,
    num_workers=config['num_workers'], 
    persistent_workers=config['persistent_workers'], 
    pin_memory=config['pin_memory'], 
    prefetch_factor=config['prefetch_factor'], 
    shuffle=False
)

model = MultiMask_SingleBackbone_BSRoformer(
    config['band_dims'], 
    config['num_heads'], 
    config['hidden_dim'], 
    config['max_seq_len'], 
    config['num_layers'], 
    config['num_masks'], 
    config['n_fft'], 
    config['hop_length'], 
    config['win_length'], 
    config['fc_multiplier'], 
    config['channels'], 
    config['window'], 
    config['checkpointing'], 
    config['dropout']
).to(DEVICE)

optimizer = torch.optim.AdamW(model.parameters(), lr=config['lr'])
criterion = MAELoss() #default parameters

#lr scheduler
#warmup
warmup_sched = torch.optim.lr_scheduler.LinearLR(
    optimizer, start_factor=0.1, end_factor=1.0, total_iters=config['warmup_epochs']
)
#decay 
decay_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer, T_max=config['epochs'] - config['warmup_epochs']
)
#compound scheduler
scheduler = torch.optim.lr_scheduler.SequentialLR(
    optimizer, 
    schedulers=[warmup_sched, decay_sched], 
    milestones=[config['warmup_epochs']]
)

scaler = torch.amp.GradScaler(DEVICE, enabled=True)

#wandb
if config['use_wandb']: 
    #wandb setup
    wandb.login(
        key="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"
    )
    #fill in 
    run = wandb.init(
        name=ABLATION_NAME, 
        entity="glundgre-carnegie-mellon-university", 
        project="VocumMSS",
        config=config
    )
    wandb.watch(model, log="gradients", log_freq=20)

#print model info
print("============== BEGINNING TRAINING =================")
seq_len = int(config['duration'] * config['sample_rate'])
summary(model, input_size=(config['batch_size'], config['channels'], seq_len))

#main training loop
if RESUME: 
    epoch, _ = load_train_state(model, optimizer, scheduler, LOAD_PATH)
else: 
    epoch = 0

best_sdr, best_val_loss = None, None
for i in range(epoch, config['epochs']): 
    print(f"============== EPOCH : {i} =================")
    metrics_and_data = {}
    
    train_metrics = train_epoch(
        model, config['multi_mask'], train_loader, 
        optimizer, scheduler, criterion, scaler, 
        grad_acum=config['grad_acum'], acum_steps=config['grad_acum_steps'], 
        device=DEVICE, batch_scheduler=False
    )
    val_metrics = validate_epoch(
        model, config['multi_mask'], config['num_masks'], val_loader, 
        criterion, device=DEVICE
    )

    metrics_and_data.update(train_metrics)
    metrics_and_data.update(val_metrics)

    #higher is better
    if best_sdr is None or metrics_and_data['avg_sdr'] > best_sdr: 
        save_model_state(model, 'best_sdr_model.pth', SAVE_PATH) 
        save_train_state(
            model, optimizer, scheduler, metrics_and_data, i, 
            path=SAVE_PATH, 
            name='best_sdr_train_state.pth'
        )
        best_sdr = metrics_and_data['avg_sdr']

    #lower is better
    if best_val_loss is None or metrics_and_data['val_avg_loss'] < best_val_loss: 
        save_model_state(model, 'best_val_loss_model.pth', SAVE_PATH) 
        save_train_state(
            model, optimizer, scheduler, metrics_and_data, i, 
            path=SAVE_PATH, 
            name='best_val_loss_train_state.pth'
        )
        best_val_loss = metrics_and_data['val_avg_loss']

    #save checkpoint
    save_train_state(
        model, optimizer, scheduler, metrics_and_data, i, SAVE_PATH
    )

    print(metrics_and_data)

    #wandb logging

    if config['use_wandb']: run.log(metrics_and_data)

if config['use_wandb']: run.finish()
