import torch


def mse(prediction, target):
    return ((prediction - target) ** 2).mean().item()


def mae(prediction, target):
    return (prediction - target).abs().mean().item()


def pcc(prediction, target):
    """Mean column-wise Pearson correlation over non-constant columns."""
    prediction = prediction - prediction.mean(0, keepdim=True)
    target = target - target.mean(0, keepdim=True)
    prediction_var = prediction.square().mean(0)
    target_var = target.square().mean(0)
    correlation = (prediction * target).mean(0) / (
        prediction_var.clamp_min(1e-8).sqrt()
        * target_var.clamp_min(1e-8).sqrt()
        + 1e-8
    )
    valid = (prediction_var > 1e-8) & (target_var > 1e-8)
    return correlation[valid].mean().item() if valid.any() else 0.0


def accuracy(logits, labels):
    return (logits.argmax(-1) == labels).float().mean().item()


def macro_f1(logits, labels, n_classes):
    predictions = logits.argmax(-1)
    scores = torch.zeros(n_classes, device=labels.device)
    for class_id in range(n_classes):
        true_positive = (
            (predictions == class_id) & (labels == class_id)
        ).sum().float()
        false_positive = (
            (predictions == class_id) & (labels != class_id)
        ).sum().float()
        false_negative = (
            (predictions != class_id) & (labels == class_id)
        ).sum().float()
        denominator = 2 * true_positive + false_positive + false_negative
        if denominator > 0:
            scores[class_id] = 2 * true_positive / denominator
    return scores.mean().item()
