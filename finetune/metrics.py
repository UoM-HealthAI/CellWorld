import torch
import torch.nn.functional as F


def accuracy(outputs, targets):
    return (outputs.argmax(-1) == targets).float().mean().item()


def macro_f1(outputs, targets, num_classes):
    predictions = outputs.argmax(-1)
    scores = []
    for class_index in range(num_classes):
        support = (targets == class_index).sum()
        if support == 0:
            continue
        true_positive = (
            (predictions == class_index) & (targets == class_index)
        ).sum()
        false_positive = (
            (predictions == class_index) & (targets != class_index)
        ).sum()
        false_negative = (
            (predictions != class_index) & (targets == class_index)
        ).sum()
        denominator = 2 * true_positive + false_positive + false_negative
        scores.append(
            2 * true_positive.float() / denominator
            if denominator > 0
            else outputs.new_zeros(())
        )
    return torch.stack(scores).mean().item() if scores else 0.0


def mse(predictions, targets):
    return F.mse_loss(predictions, targets).item()


def mae(predictions, targets):
    return F.l1_loss(predictions, targets).item()


def pcc(predictions, targets):
    predictions = predictions - predictions.mean(0)
    targets = targets - targets.mean(0)
    prediction_var = predictions.square().mean(0)
    target_var = targets.square().mean(0)
    valid = (prediction_var > 1e-8) & (target_var > 1e-8)
    correlations = (predictions * targets).mean(0)[valid] / torch.sqrt(
        prediction_var[valid] * target_var[valid]
    )
    return correlations.mean().item() if valid.any() else 0.0
