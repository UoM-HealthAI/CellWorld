import math

import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR


def seed_probe(seed):
    torch.default_generator.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)


def fit_probe(
    model,
    train_features,
    train_labels,
    val_features,
    val_labels,
    *,
    lr,
    weight_decay,
    batch_size,
    max_epochs,
    patience,
    seed,
    evaluate,
    loss_fn,
    monitor,
    mode,
):
    seed_probe(seed)
    generator = torch.Generator().manual_seed(seed)
    model = model.to(train_features.device)
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    steps_per_epoch = math.ceil(len(train_features) / batch_size)
    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=steps_per_epoch * max_epochs,
        eta_min=1e-6,
    )
    better = (lambda new, old: new < old) if mode == "min" else (
        lambda new, old: new > old
    )
    best_metrics = None
    best_extras = None
    best_epoch = -1
    bad_epochs = 0

    for epoch in range(max_epochs):
        model.train()
        permutation = torch.randperm(len(train_features), generator=generator)
        for start in range(0, len(train_features), batch_size):
            indices = permutation[start : start + batch_size]
            predictions = model(train_features[indices])
            loss = loss_fn(predictions, train_labels[indices])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()

        model.eval()
        with torch.no_grad():
            metrics, extras = evaluate(model, val_features, val_labels)
        print(
            f"epoch {epoch:3d}  "
            + "  ".join(f"{key} {value:.4f}" for key, value in metrics.items())
        )
        if best_metrics is None or better(
            metrics[monitor], best_metrics[monitor]
        ):
            best_metrics = metrics
            best_extras = extras
            best_epoch = epoch
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    print(
        f"best@{best_epoch}: "
        + "  ".join(
            f"{key} {value:.4f}" for key, value in best_metrics.items()
        )
    )
    return best_metrics, best_extras
