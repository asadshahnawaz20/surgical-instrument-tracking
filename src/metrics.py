import torch


def compute_metrics(logits, targets, threshold=0.5):
    """Compute IoU, Dice, Precision, Recall from logits."""
    preds   = (torch.sigmoid(logits) > threshold).float()
    p = preds.view(-1);  t = targets.float().view(-1)
    tp = (p * t).sum().item()
    fp = (p * (1-t)).sum().item()
    fn = ((1-p) * t).sum().item()
    s  = 1e-6
    return {
        'iou'      : (tp+s) / (tp+fp+fn+s),
        'dice'     : (2*tp+s) / (2*tp+fp+fn+s),
        'precision': (tp+s) / (tp+fp+s),
        'recall'   : (tp+s) / (tp+fn+s),
    }