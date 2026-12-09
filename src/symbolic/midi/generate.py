import os
import json
import random
import logging

from tqdm import tqdm
import numpy as np

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.utils.data import DataLoader, DistributedSampler

from any2music.text.decoders.textgen import TextGenTransformer, TextGenSize
from src.dataset.snes_datasets import NESMidiDataset

PADDING_TKN = 0
BOS_TKN = 1
EOS_TKN = 2

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

DATASET_ROOT = "/home/es119256/dados/datasets/nes_dataset"

def set_seed(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)


def collate(batch):
    input_tokens_batch = []
    target_tokens_batch = []
    txt_tokens_batch = []
    txt_tokens_mask_batch = []
    file_name_prefix_batch = []

    max_seq_len = 0
    for example in batch:
        seq_len = example['target_tokens'].shape[-1]
        if seq_len > max_seq_len:
            max_seq_len = seq_len

    for example in batch:
        # pad input tokens
        input_tokens:torch.Tensor = example['input_tokens']
        pad_size = max_seq_len - input_tokens.shape[-1]
        padding = torch.zeros(pad_size, dtype=torch.long)
        input_tokens = torch.cat([input_tokens, padding])
        input_tokens_batch.append(input_tokens)

        # Pad target tokens
        target_tokens = example['target_tokens']
        padding = torch.zeros(pad_size, dtype=torch.long)
        target_tokens = torch.cat([target_tokens, padding])
        target_tokens_batch.append(target_tokens)

        # Other batch info
        txt_tokens_batch.append(example['txt_tokens'])
        txt_tokens_mask_batch.append(example['txt_tokens_mask'])
        file_name_prefix_batch.append(example['file_name_prefix'])

    input_tokens_batch = torch.stack(input_tokens_batch)
    target_tokens_batch = torch.stack(target_tokens_batch)
    txt_tokens_batch = torch.stack(txt_tokens_batch)
    txt_tokens_mask_batch = torch.stack(txt_tokens_mask_batch)

    return file_name_prefix_batch, input_tokens_batch, target_tokens_batch, txt_tokens_batch, txt_tokens_mask_batch


def run_generation(rank, test_dataloader, model, generation_folder, temp, cfg, top_k, top_p):
    model.eval()
    
    # Only show progress bar on the first GPU to prevent terminal clutter
    iterator = tqdm(test_dataloader, disable=rank != 0)

    for batch in iterator:
        file_name_prefix, _, _, txt_tokens, txt_tokens_mask = batch

        # Move tensors to the specific GPU for this process
        conditioners = txt_tokens.to(rank)
        conditioner_mask = txt_tokens_mask.to(rank)
        
        temp = float(temp)
        cfg = float(cfg)
        top_k = int(top_k)
        top_p = float(top_p)

        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            tokens, valid_lengths = model.generate(
                max_new_tokens=model.max_seq_len,
                src=conditioners,
                src_mask=conditioner_mask,
                temperature=temp,
                cfg_scale=cfg,
                top_k=top_k,
                top_p=top_p
            )

            tokens = tokens.detach().cpu()

            B = tokens.shape[0]
            for b in range(B):
                valid_len = valid_lengths[b]
                tokens_b = tokens[b][:valid_len]

                path = os.path.join(generation_folder, f"{file_name_prefix[b]}.json")
                with open(path, 'w') as f:
                    json.dump(tokens_b.tolist(), f)


def pre_comp_grid_search(rank, world_size, dataset_root, decoder_size, generation_folder, checkpoint_path):
    # Setup Distributed Process Group
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12355'
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)

    model = TextGenTransformer(
        vocab_size=565,
        pad_token_id=PADDING_TKN,
        bos_token_id=BOS_TKN,
        eos_token_id=EOS_TKN,
        max_seq_len=4_000,
        conditioner_d_model=768,
        model_size=decoder_size,
        dtype=torch.float32
    ).to(rank) # Load to specific GPU

    if rank == 0:
        logger.info(f"Loading checkpoint from {checkpoint_path}")
        
    ckpt = torch.load(checkpoint_path, map_location=f"cuda:{rank}", weights_only=False)
    model.load_state_dict(ckpt["model"], strict=True)
    
    if rank == 0:
        logger.info(f"Loaded checkpoint from {checkpoint_path}")

    test_dataset = NESMidiDataset(
        dataset_root=dataset_root, 
        split="test"
    )
    
    # Use DistributedSampler to shard data across the 4 GPUs automatically
    sampler = DistributedSampler(test_dataset, num_replicas=world_size, rank=rank, shuffle=False)
    
    test_dataloader = DataLoader(
        test_dataset,
        batch_size=32,
        shuffle=False, # Must be False when using a sampler
        sampler=sampler,
        num_workers=4,
        pin_memory=True,
        collate_fn=collate
    )

    temp = 1.5
    cfg = 1.5
    top_k = 200 
    top_p = 0.7

    if rank == 0 and not os.path.isdir(generation_folder):
        os.makedirs(generation_folder, exist_ok=True)
    
    # Ensure folder is created before other ranks try to write to it
    dist.barrier() 

    run_generation(rank, test_dataloader, model, generation_folder, temp, cfg, top_k, top_p)
    dist.destroy_process_group()


if __name__ == "__main__":
    set_seed()
    
    WORLD_SIZE = 4
    
    mp.spawn(
        pre_comp_grid_search,
        args=(
            WORLD_SIZE,
            DATASET_ROOT,
            TextGenSize.SMALL,
            '/home/es119256/dados/repos/nes-music-gen/test_inference/midi',
            '/home/es119256/dados/repos/nes-music-gen/xp_midi_nes_dset_v0dot8/checkpoints/checkpoint_best.pth'
        ),
        nprocs=WORLD_SIZE,
        join=True
    )