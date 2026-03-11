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

    # test transform (use val_tf)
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

    # evaluate
    metrics = evaluate_binary(model, test_loader, device, threshold=0.5)
    print("\n=== Test Metrics (threshold=0.5) ===")
    print(f"acc:         {metrics['acc']:.4f}")
    print(f"sensitivity: {metrics['sensitivity']:.4f}  (pneumonia recall)")
    print(f"specificity: {metrics['specificity']:.4f}  (normal recall)")
    print(f"TP={metrics['tp']} TN={metrics['tn']} FP={metrics['fp']} FN={metrics['fn']}")


if __name__ == "__main__":
    main()