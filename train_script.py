"""
train_script.py

the sript used for training a BSRoformer

Note: 
    run before starting: 
    export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
"""

import torch
from model import StochasticBSRoformer, MAELoss, DPOLoss, PreferenceRank
from data import DynamicStemDataset, StaticStemDataset
from torch.utils.data import DataLoader
import wandb
from train import * 
from torchinfo import summary
import copy

#device and seeding setup
ABLATION_NAME = "BSRoformer-Train:Drum:1"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 0
RESUME = False
SAVE_PATH = "/ocean/projects/cis260059p/lundgren/Vocum/checkpoints/drum_single_mask"
LOAD_PATH = "/ocean/projects/cis260059p/lundgren/Vocum/checkpoints/drum_single_mask/train_state.pth"

torch.manual_seed(SEED) 
print(f"Device: {DEVICE}, Seed: {SEED}")

#ablation config
config ={
    #model parms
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
    'k': 1, 

    #hyperparams
    'lr': 5e-4, 
    'batch_size': 16, 
    'sample_rate': 44100.0,
    'epochs': 300, 
    'warmup_epochs': 10, 
    'grad_acum': True, 
    'grad_acum_steps': 4, 
    'beta': 0.1, 

    #dataset_params
    'root': "/ocean/projects/cis260059p/lundgren/Vocum/musdb18-hq", 
    'target_file': 'drums.wav', 
    'interference_files': ['bass.wav', 'vocals.wav', 'other.wav'], 
    'duration': 8.0, 
    'random_chunks': True, 
    'random_tracks': True, 

    #dataloader params
    'num_workers': 12, 
    'pin_memory': True,
    'persistent_workers': False, 
    'prefetch_factor': 4
}

#sum(band_dims) = n_fft/2 + 1
config['band_dims'] = get_bins(config['sample_rate'], config['n_fft'])

#data setup
train_dataset = DynamicStemDataset(
    os.path.join(config['root'], 'train'), 
    config['target_file'], 
    config['interference_files'], 
    config['duration'], 
    config['random_chunks'], 
    config['random_tracks'], 
    config['sample_rate']
)
config['max_seq_len'] = train_dataset.max_seq_len
print(f"train_dataset: num examples = {len(train_dataset)}")

val_dataset = StaticStemDataset(
    os.path.join(config['root'], 'test'), 
    config['target_file'], 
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

#create train model
train_model = StochasticBSRoformer(
    config['band_dims'], 
    config['num_heads'], 
    config['hidden_dim'], 
    config['max_seq_len'], 
    config['num_layers'], 
    config['n_fft'], 
    config['hop_length'], 
    config['win_length'], 
    config['fc_multiplier'], 
    config['k'], 
    config['channels'], 
    config['window'], 
    config['checkpointing'], 
    config['dropout']
).to(DEVICE)

# create reference model
ref_model = copy.deepcopy(train_model)
freeze_model(ref_model)

optimizer = torch.optim.AdamW(train_model.parameters(), lr=config['lr'])
distance_fn = MAELoss()
preference_rank = PreferenceRank(distance_fn)
criterion = DPOLoss(config['beta']) #default parameters

#lr scheduler
#warmup
warmup_sched = torch.optim.lr_scheduler.LinearLR(
    optimizer, start_factor=0.1, end_factor=1.0, total_iters=config['warmup_epochs']
)
#decay 
decay_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer, T_max=config['epochs'] - config['warmup_epochs']
)
#compount scheduler
scheduler = torch.optim.lr_scheduler.SequentialLR(
    optimizer, 
    schedulers=[warmup_sched, decay_sched], 
    milestones=[config['warmup_epochs']]
)

scaler = torch.amp.GradScaler(DEVICE, enabled=True)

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
wandb.watch(train_model, log="gradients", log_freq=20)

#print model info
print("============== BEGINNING TRAININGE =================")
seq_len = int(config['duration'] * config['sample_rate'])
summary(train_model, input_size=(config['batch_size'], config['channels'], seq_len))

#main training loop
if RESUME: 
    epoch, _ = load_train_state(train_model, ref_model, optimizer, scheduler, LOAD_PATH)
else: 
    epoch = 0

best_sdr, best_val_loss = None, None
for i in range(epoch, config['epochs']): 
    print(f"============== EPOCH : {i} =================")
    metrics_and_data = {}
    
    train_metrics = train_epoch(
        train_model, ref_model, 
        train_loader, optimizer, scheduler, criterion, distance_fn, 
        preference_rank, scaler, 
        grad_acum=config['grad_acum'], acum_steps=config['grad_acum_steps'], 
        device=DEVICE, batch_scheduler=False
    )
    val_metrics = validate_epoch(
        train_model, val_loader, distance_fn, device=DEVICE
    )

    metrics_and_data.update(train_metrics)
    metrics_and_data.update(val_metrics)

    #higher is better
    if not best_sdr or metrics_and_data['avg_si_sdr'] > best_sdr: 
        save_model_state(train_model, 'best_sdr_model.pth', SAVE_PATH) 
        save_train_state(
            train_model, optimizer, scheduler, metrics_and_data, i, 
            path=SAVE_PATH, 
            name='best_sdr_train_state.pth'
        )
        best_sdr = metrics_and_data['avg_si_sdr']

    #lower is better
    if not best_val_loss or metrics_and_data['val_avg_loss'] < best_val_loss: 
        save_model_state(train_model, 'best_val_loss_model.pth', SAVE_PATH) 
        save_train_state(
            train_model, optimizer, scheduler, metrics_and_data, i, 
            path=SAVE_PATH, 
            name='best_val_loss_train_state.pth'
        )
        best_val_loss = metrics_and_data['val_avg_loss']

    #save checkpoint
    save_train_state(
        train_model, optimizer, scheduler, metrics_and_data, i, SAVE_PATH
    )

    print(metrics_and_data)

    #wandb logging
    run.log(metrics_and_data)

    #copy current model into frozen model for iterative DPO
    ref_model.load_state_dict(train_model.state_dict())

run.finish()
