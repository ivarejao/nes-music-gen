import os
import gc
import argparse
import warnings
import random

from tqdm import tqdm

import torch
import torchaudio
import torch.nn.functional as F

from torch.utils.data import DataLoader, Dataset
from src.dataset.snes_datasets import NESMusicGenBaseDataset

from any2music.metrics.fad import FADMetric
from any2music.metrics.kld import KLDMetric
from any2music.metrics.clap_score import ClapScoreMetric

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# Maps each metric to its factory and the key returned by compute().
METRIC_KEYS = {
    "kld": "kld",
    "fad": "fad_score",
    "clap": "clap_score",
}


def parse_args():
    parser = argparse.ArgumentParser(description="Music Generation Benchmark (NESMDB)")

    parser.add_argument("--dataset_root", type=str, required=True, 
                        help="Directory containing the dataset.")
    parser.add_argument("--pred_wavs", type=str, default=None, 
                        help="Directory containing only generated .wav files.")
    
    # Batching and Sampling Arguments
    parser.add_argument("--batch_size", type=int, default=2, 
                        help="Batch size for metric evaluation.")
    parser.add_argument("--num_workers", type=int, default=2, 
                        help="Number of CPU workers for dataloading.")
    parser.add_argument("--num_samples", type=int, default=8, 
                        help="Number of random samples to evaluate to speed up testing (set to 0 for all).")
    parser.add_argument("--seed", type=int, default=42, 
                        help="Random seed for reproducibility when sampling.")
    
    return parser.parse_args()


def free_gpu(*objs):
    """Drop metric objects and clear the CUDA cache so the GPU is free."""
    for o in objs:
        del o
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def load_wav(path):
    """Load a wav as [1, Channels, Time], plus its sample rate."""
    wav, sr = torchaudio.load(path)

    # 10 seconds at target sample rate guarantees enough spectrogram frames for PaSST.
    min_samples = sr * 10 
    if wav.shape[-1] < min_samples:
        wav = F.pad(wav, (0, min_samples - wav.shape[-1]))

    return wav.unsqueeze(0), sr


def collect_triplets(dataset_root, pred_dir):
    """Match ground-truth and predicted wavs by file name. And load caption."""
    dset = NESMusicGenBaseDataset(dataset_root, "test")

    triplets = []
    for index in range(len(dset)):
        row = dset.df.loc[index].to_dict()
        file_name_prefix = row["file_name_prefix"]
        gt_wav_path = os.path.join(dataset_root, row["file_path_wav"])
        pred_wav_path = os.path.join(pred_dir, file_name_prefix + '.wav')

        if not os.path.exists(pred_wav_path):
            continue

        desc_file_path = os.path.join(dataset_root, row["file_path_music_track_description"])
        
        with open(desc_file_path, 'r') as f:
            desc_file_txt = f.read()

        triplets.append((file_name_prefix, gt_wav_path, pred_wav_path, desc_file_txt))

    return triplets


class AudioTripletDataset(Dataset):
    def __init__(self, triplets):
        self.triplets = triplets

    def __len__(self):
        return len(self.triplets)

    def __getitem__(self, idx):
        name, gt_path, pred_path, text = self.triplets[idx]
        
        preds, sr_p = load_wav(pred_path)
        targets, sr_t = load_wav(gt_path)

        if sr_p != sr_t:
            preds = torchaudio.functional.resample(preds, sr_p, sr_t)
            sr_p = sr_t

        return preds, targets, text, sr_p, name


def collate_audio_batch(batch):
    """Pads audio tensors in the batch to the maximum length within that batch."""
    preds, targets, texts, srs, names = zip(*batch)
    
    sr = srs[0]

    # Find max length in this specific batch
    max_pred_len = max(p.shape[-1] for p in preds)
    max_tgt_len = max(t.shape[-1] for t in targets)

    # Pad everything to match the max length in the batch
    preds_padded = [F.pad(p, (0, max_pred_len - p.shape[-1])) for p in preds]
    targets_padded = [F.pad(t, (0, max_tgt_len - t.shape[-1])) for t in targets]

    # Stack along batch dimension
    batched_preds = torch.cat(preds_padded, dim=0)
    batched_targets = torch.cat(targets_padded, dim=0)

    return batched_preds, batched_targets, list(texts), sr, list(names)


def run_metric(metric_name, metric_factory, dataloader, needs_text=False):
    """Compute the overall score processing audio in batches."""
    score_key = METRIC_KEYS[metric_name]
    overall_metric = metric_factory()
    used = 0

    for batched_preds, batched_targets, texts, sr, names in tqdm(dataloader, desc=metric_name):
        if needs_text:
            overall_metric.update(batched_preds, batched_targets, current_sr=sr, texts=texts)
        else:
            overall_metric.update(batched_preds, batched_targets, current_sr=sr)
        
        used += len(names)

    overall = overall_metric.compute()[score_key] if used > 0 else float("nan")
    free_gpu(overall_metric)

    return {"overall": overall, "n": used}


def benchmark(dataset_root, pred_dir, batch_size, num_workers, num_samples, seed):
    print("=== Music Generation Benchmark (KLD → FAD → CLAPScore) ===")
    triplets = collect_triplets(dataset_root, pred_dir)

    # --- SAMPLING LOGIC ---
    if num_samples > 0 and len(triplets) > num_samples:
        print(f"Sampling {num_samples} out of {len(triplets)} available files (Seed: {seed})...")
        random.seed(seed)
        triplets = random.sample(triplets, num_samples)
    else:
        print(f"Evaluating all {len(triplets)} matched files...")

    # Setup the DataLoader
    dataset = AudioTripletDataset(triplets)
    dataloader = DataLoader(
        dataset, 
        batch_size=batch_size, 
        shuffle=False, 
        collate_fn=collate_audio_batch, 
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False
    )

    print("Computing KLD...")
    kld_res = run_metric("kld", KLDMetric, dataloader)

    print("Computing FAD...")
    fad_res = run_metric("fad", FADMetric, dataloader)

    print("Computing CLAPScore...")
    clap_res = run_metric("clap", ClapScoreMetric, dataloader, needs_text=True)

    print("\n==== RESULTS (overall) ====")
    for label, res in [("KLD ", kld_res), ("FAD ", fad_res), ("CLAP", clap_res)]:
        print(f"{label}: {res['overall']:.6f}  (n={res['n']})")

    return {"kld": kld_res, "fad": fad_res, "clap": clap_res}


def generate_latex_table(all_results):
    def fmt(metric_res):
        if not metric_res or metric_res.get("overall") is None:
            return "---"
        return f"${metric_res['overall']:.4f}$"

    lines = [
        "\\begin{table}[h!]\\centering\\begin{tabular}{l*3c}\\toprule",
        "Format & KLD $\\downarrow$ & FAD $\\downarrow$ & CLAPScore $\\uparrow$ \\\\\\midrule"
    ]

    for format_name in ["Audio", "MIDI", "NLM"]:
        if format_name in all_results:
            res = all_results[format_name]
            kld_str = fmt(res.get("kld"))
            fad_str = fmt(res.get("fad"))
            clap_str = fmt(res.get("clap"))
            lines.append(f"{format_name} & {kld_str} & {fad_str} & {clap_str} \\\\")

    lines.append("\\bottomrule\\end{tabular}")
    lines.append("\\caption{Performance Evaluation across multiple formats}\\label{tab:results_generation}\\end{table}")

    return "\n".join(lines)


def main():
    args = parse_args()
    all_results = {}
    
    if args.pred_wavs:
        print(f"Evaluating direct WAV predictions... (Batch Size: {args.batch_size})")
        all_results["NLM"] = benchmark(
            args.dataset_root, 
            args.pred_wavs, 
            args.batch_size, 
            args.num_workers,
            args.num_samples,
            args.seed
        )

    if all_results:
        print("\n\n============================")
        print(generate_latex_table(all_results))
        print("============================\n")


if __name__ == "__main__":
    main()