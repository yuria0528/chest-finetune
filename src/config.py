import argparse
import torch

def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--img_size", type=int, default=224)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=2)

    # training
    parser.add_argument("--freeze_epochs", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=10)  # unfreeze epochs
    parser.add_argument("--lr_head", type=float, default=1e-3)
    parser.add_argument("--lr_all", type=float, default=1e-4)

    # misc
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--ckpt_path", type=str, default="checkpoints/best_model.pth")

    # imbalance handling (your counts: normal=1341, pneumonia=3875)
    parser.add_argument("--normal_count", type=int, default=1341)
    parser.add_argument("--pneumonia_count", type=int, default=3875)

    return parser.parse_args()