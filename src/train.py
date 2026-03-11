import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import get_args
from dataset import PneumoniaDataset, get_transforms
from model import PneumoniaClassifier
from evaluate import evaluate_binary
from utils import set_seed, ensure_dir

def train_one_epoch(model, loader, device, optimizer, criterion):
    model.train()
    running = 0.0
    for x, y in tqdm(loader, desc="train", leave=False):
        x = x.to(device)
        y = y.to(device).float().unsqueeze(1)  # [B,1]

        optimizer.zero_grad()
        logits = model(x)  # [B,1]
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        running += loss.item()
    return running / max(len(loader), 1)

def main():
    args = get_args()
    set_seed(args.seed)
    ensure_dir("checkpoints")

    device = torch.device(args.device)
    print("device:", device)

    train_tf, val_tf = get_transforms(args.img_size)
    train_ds = PneumoniaDataset(args.data_dir, "train", train_tf)
    val_ds   = PneumoniaDataset(args.data_dir, "val", val_tf)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader   = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    model = PneumoniaClassifier().to(device)

    # imbalance handling: pos_weight = neg/pos (neg=NORMAL count, pos=PNEUMONIA count)
    pos_weight = torch.tensor([args.normal_count / args.pneumonia_count], dtype=torch.float32).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    print("pos_weight:", pos_weight.item())

    best_acc = -1.0

    # Phase 1: freeze
    print(f"\nPhase 1: freeze backbone for {args.freeze_epochs} epochs")
    model.freeze_backbone()
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr_head)

    for epoch in range(1, args.freeze_epochs + 1):
        loss = train_one_epoch(model, train_loader, device, optimizer, criterion)
        metrics = evaluate_binary(model, val_loader, device)
        print(f"[freeze {epoch}/{args.freeze_epochs}] loss={loss:.4f} acc={metrics['acc']:.4f} "
              f"sen={metrics['sensitivity']:.4f} spe={metrics['specificity']:.4f}")

        if metrics["acc"] > best_acc:
            best_acc = metrics["acc"]
            torch.save(model.state_dict(), args.ckpt_path)
            print("saved:", args.ckpt_path)

    # Phase 2: unfreeze
    print(f"\nPhase 2: unfreeze all for {args.epochs} epochs")
    model.unfreeze_all()
    optimizer = optim.Adam(model.parameters(), lr=args.lr_all)

    for epoch in range(1, args.epochs + 1):
        loss = train_one_epoch(model, train_loader, device, optimizer, criterion)
        metrics = evaluate_binary(model, val_loader, device)
        print(f"[finetune {epoch}/{args.epochs}] loss={loss:.4f} acc={metrics['acc']:.4f} "
              f"sen={metrics['sensitivity']:.4f} spe={metrics['specificity']:.4f}")

        if metrics["acc"] > best_acc:
            best_acc = metrics["acc"]
            torch.save(model.state_dict(), args.ckpt_path)
            print("saved:", args.ckpt_path)

    print("\nDone. Best val acc:", best_acc)

if __name__ == "__main__":
    main()