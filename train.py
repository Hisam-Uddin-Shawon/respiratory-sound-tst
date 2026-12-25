"""Train RespiratoryTST and evaluate it on the test patients.

Usage:
    python train.py --patch-ms 25 --features logmel
"""
import argparse
import copy
import json
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score
from torch import nn
from torch.utils.data import DataLoader

from dataset import (SAMPLE_RATE, CycleDataset, collate, load_cycles, make_features,
                     split_by_patient)
from model import RespiratoryTST

CLASSES = ["normal", "wheeze", "crackle", "both"]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    targets, predictions = [], []
    for x, y, mask in loader:
        logits = model(x.to(device), mask.to(device))
        predictions.append(logits.argmax(dim=1).cpu().numpy())
        targets.append(y.numpy())
    return np.concatenate(targets), np.concatenate(predictions)


def macro_f1(targets, predictions):
    return float(f1_score(targets, predictions, labels=range(4), average="macro", zero_division=0))


def evaluate(targets, predictions):
    """Accuracy, macro F1 and the ICBHI challenge metrics."""
    cm = confusion_matrix(targets, predictions, labels=range(4))
    # specificity: normal cycles predicted as normal
    specificity = cm[0, 0] / cm[0].sum()
    # sensitivity: abnormal cycles predicted with the exact class
    sensitivity = (cm[1, 1] + cm[2, 2] + cm[3, 3]) / cm[1:].sum()
    return {
        "accuracy": float(np.mean(targets == predictions)),
        "macro_f1": macro_f1(targets, predictions),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "icbhi_score": float((sensitivity + specificity) / 2),
        "confusion_matrix": cm.tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out-dir", type=Path, default=Path("runs"))
    parser.add_argument("--patch-ms", type=int, choices=[25, 125], default=25)
    parser.add_argument("--features", choices=["raw", "logmel"], default="logmel")
    parser.add_argument("--seed", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    # data: load, filter, normalize, split by patient
    signals, labels, patients = load_cycles(args.data_dir)
    splits = split_by_patient(labels, patients)
    print("Train / validation / test cycles:", *[len(s) for s in splits])

    # patches and features
    patch_size = args.patch_ms * SAMPLE_RATE // 1000
    feature_sets = make_features(signals, splits, patch_size, args.features)
    train_loader, val_loader, test_loader = [
        DataLoader(CycleDataset(patches, labels[index]), batch_size=args.batch_size,
                   shuffle=(i == 0), collate_fn=collate)
        for i, (patches, index) in enumerate(zip(feature_sets, splits))
    ]

    # model
    set_seed(args.seed)
    device = torch.device(args.device)
    model = RespiratoryTST(input_dim=feature_sets[0][0].shape[1]).to(device)
    print("Learnable parameters:", sum(p.numel() for p in model.parameters()))

    # class weights N / (4 * N_c), "both" and wheeze are rare
    counts = np.bincount(labels[splits[0]], minlength=4)
    weights = torch.tensor(counts.sum() / (4 * counts), dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    # training with early stopping on validation macro F1
    best_f1, best_state, best_epoch = -1.0, None, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for x, y, mask in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(x.to(device), mask.to(device)), y.to(device))
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(y)
        val_f1 = macro_f1(*predict(model, val_loader, device))
        print(f"Epoch {epoch:2d} | train loss {total_loss / len(splits[0]):.4f} "
              f"| val macro F1 {val_f1:.4f}", flush=True)
        if val_f1 > best_f1:
            best_f1, best_epoch = val_f1, epoch
            best_state = copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= args.patience:
            print("Early stopping")
            break

    # test once with the best epoch
    model.load_state_dict(best_state)
    results = evaluate(*predict(model, test_loader, device))
    results.update(patch_ms=args.patch_ms, features=args.features, seed=args.seed,
                   best_epoch=best_epoch, val_macro_f1=best_f1)

    # save weights and metrics
    run_dir = args.out_dir / f"{args.features}_{args.patch_ms}ms_seed{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, run_dir / "model.pt")
    (run_dir / "metrics.json").write_text(json.dumps(results, indent=2))

    print(f"\nTest results (best epoch {best_epoch})")
    for name in ["accuracy", "macro_f1", "sensitivity", "specificity", "icbhi_score"]:
        print(f"  {name:12s} {results[name]:.4f}")
    print("Confusion matrix, rows = true class:", ", ".join(CLASSES))
    print(np.array(results["confusion_matrix"]))
    print("Saved to", run_dir)


if __name__ == "__main__":
    main()
