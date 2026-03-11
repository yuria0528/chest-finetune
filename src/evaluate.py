import torch

@torch.no_grad()
def evaluate_binary(model, loader, device, threshold: float = 0.5):
    model.eval()
    tp = tn = fp = fn = 0
    total_loss_dummy = 0.0  # 需要 loss 的話可擴充

    for x, y in loader:
        x = x.to(device)
        y = y.to(device)

        logits = model(x).squeeze(1)  # [B]
        probs = torch.sigmoid(logits)
        preds = (probs > threshold).long()

        tp += ((preds == 1) & (y == 1)).sum().item()
        tn += ((preds == 0) & (y == 0)).sum().item()
        fp += ((preds == 1) & (y == 0)).sum().item()
        fn += ((preds == 0) & (y == 1)).sum().item()

    acc = (tp + tn) / max(tp + tn + fp + fn, 1)
    sensitivity = tp / max(tp + fn, 1)  # pneumonia recall
    specificity = tn / max(tn + fp, 1)  # normal recall

    return {
        "acc": acc,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
    }