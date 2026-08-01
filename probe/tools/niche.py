import numpy as np


def extract_niche_labels(adatas, niche_key):
    """Return row-normalized niche labels and their center cell types."""
    labels = []
    center_types = []
    cell_type_names = None
    cell_type_column = None

    for index, adata in enumerate(adatas):
        counts = adata.obsm[niche_key]
        if hasattr(counts, "toarray"):
            counts = counts.toarray()
        counts = np.asarray(counts, dtype=np.float32)
        row_sums = counts.sum(axis=1, keepdims=True)
        labels.append(counts / np.where(row_sums == 0, 1.0, row_sums))

        niche_info = adata.uns.get("niche_info", {})
        names = list(niche_info.get("columns", []))
        if cell_type_names is None:
            cell_type_names = names
            cell_type_column = niche_info.get("cell_type_col")
        elif names and names != cell_type_names:
            raise ValueError(
                f"adata[{index}] niche column order mismatch: "
                f"{names} vs {cell_type_names}"
            )
        center_types.append(np.asarray(adata.obs[cell_type_column]))

    return np.concatenate(labels), np.concatenate(center_types)


def center_grouped_mae(predictions, targets, center_types):
    results = {}
    center_types = np.asarray(center_types)
    for cell_type in np.unique(center_types):
        mask = center_types == cell_type
        results[cell_type] = np.abs(
            predictions[mask] - targets[mask]
        ).mean()
    return results
