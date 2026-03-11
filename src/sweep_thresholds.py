import torch
from torch.utils.data import DataLoader

from config import get_args
from dataset import PneumoniaDataset, get_transforms
from model import PneumoniaClassifier
from evaluate import evaluate_binary


def main():
    args = get_args()
    device = torch.device(args.device)
    print("device:", device)
    print("ckpt:", args.ckpt_path)

    # use val/test transform
    _, val_tf = get_transforms(args.img_size)
    test_ds = PneumoniaDataset(args.data_dir, "test", val_tf)
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )
    print("test size:", len(test_ds))

    # build + load model
    model = PneumoniaClassifier().to(device)
    state = torch.load(args.ckpt_path, map_location=device)
    model.load_state_dict(state)

    thresholds = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    print("\nthreshold\tacc\tsen\tspe\tTP\tTN\tFP\tFN")
    for t in thresholds:
        m = evaluate_binary(model, test_loader, device, threshold=t)
        print(
            f"{t:.1f}\t\t{m['acc']:.4f}\t{m['sensitivity']:.4f}\t{m['specificity']:.4f}\t"
            f"{m['tp']}\t{m['tn']}\t{m['fp']}\t{m['fn']}"
        )


if __name__ == "__main__":
    main()