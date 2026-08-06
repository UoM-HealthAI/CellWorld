"""Load CellWorld checkpoints and cache downstream embeddings."""

import fcntl
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import scanpy as sc
import torch
from hilbertcurve.hilbertcurve import HilbertCurve
from tqdm import tqdm

from data.dataset import pack_gene_inputs, select_topk_genes
from data.tokenizer import Tokenizer
from model.cellworld import CellWorld
from probe.config import PROJECT_ROOT


EMBEDDING_CACHE_VERSION = 2


def hilbert_order(coords: np.ndarray, grid_size: int = 512) -> np.ndarray:
    """Order cells spatially so large slides can be encoded in local patches."""
    epsilon = 1e-6
    x = coords[:, 0].astype(np.float32)
    y = coords[:, 1].astype(np.float32)
    x_min, y_min = float(x.min()), float(y.min())
    x_scale = max(float(x.max()) - x_min, epsilon)
    y_scale = max(float(y.max()) - y_min, epsilon)
    quantized_x = np.clip(
        np.round((x - x_min) / x_scale * (grid_size - 1)),
        0,
        grid_size - 1,
    ).astype(np.uint32)
    quantized_y = np.clip(
        np.round((y - y_min) / y_scale * (grid_size - 1)),
        0,
        grid_size - 1,
    ).astype(np.uint32)
    curve = HilbertCurve(int(np.log2(grid_size)), 2)
    distances = np.array(
        [
            curve.distance_from_point([int(x_value), int(y_value)])
            for x_value, y_value in zip(quantized_x, quantized_y)
        ],
        dtype=np.uint64,
    )
    return np.argsort(distances, kind="mergesort")


def normalize_coordinates(coordinates):
    coordinates = np.asarray(coordinates, dtype=np.float32).copy()
    coordinates -= coordinates.min(axis=0, keepdims=True)
    scale = coordinates.max()
    if scale > 0:
        coordinates /= scale
    return coordinates * 100


def _h5ad_paths(data_dir: Path) -> list[Path]:
    paths = sorted(data_dir.rglob("*.h5ad"))
    if not paths:
        raise FileNotFoundError(f"No h5ad files in {data_dir}")
    return paths


def _resolve_dataset_root(cfg):
    root = Path(cfg.data_path).expanduser()
    candidates = (
        root,
        root / cfg.data_variant / "downstream" / cfg.dataset_name,
        root / cfg.dataset_name,
    )
    for candidate in candidates:
        if (candidate / "train").is_dir() and (candidate / "val").is_dir():
            return candidate
    raise FileNotFoundError(
        f"could not resolve train/ and val/ below {root} "
        f"for {cfg.dataset_name}"
    )


def _read_adatas(paths):
    return [sc.read_h5ad(path) for path in paths]


def _file_manifest(paths) -> list[dict]:
    manifest = []
    for path in paths:
        resolved = path.resolve()
        stat = resolved.stat()
        manifest.append(
            {
                "path": str(resolved),
                "size": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
            }
        )
    return manifest


def _cache_spec(cfg, train_paths, val_paths) -> dict:
    checkpoint = Path(cfg.pretrained_ckpt).expanduser().resolve()
    checkpoint_stat = checkpoint.stat()
    return {
        "version": EMBEDDING_CACHE_VERSION,
        "checkpoint": {
            "path": str(checkpoint),
            "size": checkpoint_stat.st_size,
            "mtime_ns": checkpoint_stat.st_mtime_ns,
        },
        "data_path": str(Path(cfg.data_path).expanduser().resolve()),
        "dataset_name": cfg.dataset_name,
        "spatial_key": cfg.spatial_key,
        "patch_size": cfg.patch_size,
        "train_files": _file_manifest(train_paths),
        "val_files": _file_manifest(val_paths),
    }


def _cache_path(cfg, train_paths, val_paths):
    spec = _cache_spec(cfg, train_paths, val_paths)
    encoded = json.dumps(spec, sort_keys=True, separators=(",", ":")).encode()
    digest = hashlib.sha256(encoded).hexdigest()[:20]
    cache_root = Path(cfg.embedding_cache_dir).expanduser()
    if not cache_root.is_absolute():
        cache_root = PROJECT_ROOT / cache_root
    filename = f"{Path(cfg.pretrained_ckpt).stem}-{digest}.pt"
    return cache_root / cfg.dataset_name / filename, spec


def _load_cache(path: Path, spec: dict) -> dict:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload["spec"] != spec:
        raise ValueError(f"Embedding cache metadata mismatch: {path}")
    return payload


def _save_cache(path: Path, payload: dict):
    temporary_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    torch.save(payload, temporary_path)
    os.replace(temporary_path, path)


def load_encoder(checkpoint: str, device: str):
    blob = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = CellWorld(blob["config"])
    model.load_state_dict(blob["model"])
    model = model.to(device).eval()
    model_config = blob["config"]["model"]
    return (
        model,
        Tokenizer(),
        int(model_config["embed_dim"]),
        int(model_config["gene_encoder"]["max_len"]),
    )


@torch.no_grad()
def encode_adata(
    model,
    tokenizer,
    adata,
    spatial_key: str,
    patch_size: int,
    max_len: int,
    device: str,
) -> torch.Tensor:
    coords = normalize_coordinates(adata.obsm[spatial_key])
    gene_ids = np.array(
        [tokenizer.encode_gene(str(gene)) for gene in adata.var_names],
        dtype=np.int64,
    )
    organ_id = torch.tensor(
        [tokenizer.encode_metadata("organ", adata.uns.get("organ", "unknown"))],
        dtype=torch.long,
        device=device,
    )
    platform_id = torch.tensor(
        [
            tokenizer.encode_metadata(
                "platform", adata.uns.get("platform", "unknown")
            )
        ],
        dtype=torch.long,
        device=device,
    )
    expression = (
        adata.X.toarray() if hasattr(adata.X, "toarray") else np.asarray(adata.X)
    ).astype(np.float32)
    order = hilbert_order(coords)
    outputs = []

    for start in range(0, len(coords), patch_size):
        indices = order[start : start + patch_size]
        selected_genes, selected_values = select_topk_genes(
            expression[indices], max_len
        )
        packed_ids, packed_values, offsets = pack_gene_inputs(
            gene_ids,
            selected_genes,
            selected_values,
        )
        batch = {
            "gene_ids": torch.from_numpy(packed_ids).to(device),
            "values": torch.from_numpy(packed_values).to(device),
            "gene_offsets": torch.from_numpy(offsets).to(device),
            "coordinates": torch.from_numpy(coords[indices]).to(device).unsqueeze(0),
            "organ_id": organ_id,
            "platform_id": platform_id,
        }
        outputs.append(model.encode(batch).squeeze(0).float())

    encoded = torch.cat(outputs, dim=0)
    inverse_order = np.empty_like(order)
    inverse_order[order] = np.arange(len(order))
    return encoded[torch.from_numpy(inverse_order).to(encoded.device)]


def _encode_adatas(model, tokenizer, adatas, description, cfg, max_len):
    return torch.cat(
        [
            encode_adata(
                model,
                tokenizer,
                adata,
                cfg.spatial_key,
                cfg.patch_size,
                max_len,
                cfg.device,
            )
            for adata in tqdm(adatas, desc=description)
        ],
        dim=0,
    )


def _encode_splits(cfg, train_paths, val_paths):
    model, tokenizer, d_model, max_len = load_encoder(
        cfg.pretrained_ckpt,
        cfg.device,
    )
    train_adatas = _read_adatas(train_paths)
    val_adatas = _read_adatas(val_paths)
    train_features = _encode_adatas(
        model, tokenizer, train_adatas, "Embedding train", cfg, max_len
    )
    val_features = _encode_adatas(
        model, tokenizer, val_adatas, "Embedding val", cfg, max_len
    )
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return train_features, val_features, train_adatas, val_adatas, d_model


def embed_splits(cfg):
    """Return train/val embeddings, optionally backed by a CPU cache."""
    data_dir = _resolve_dataset_root(cfg)
    train_paths = _h5ad_paths(data_dir / "train")
    val_paths = _h5ad_paths(data_dir / "val")
    if not cfg.embedding_cache_dir:
        return _encode_splits(cfg, train_paths, val_paths)

    cache_path, spec = _cache_path(cfg, train_paths, val_paths)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = cache_path.with_suffix(f"{cache_path.suffix}.lock")
    cache_hit = False
    with open(lock_path, "a+") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        if cache_path.exists():
            print(f"Embedding cache hit: {cache_path}")
            payload = _load_cache(cache_path, spec)
            cache_hit = True
        else:
            print(f"Embedding cache miss: {cache_path}")
            result = _encode_splits(cfg, train_paths, val_paths)
            train_features, val_features, train_adatas, val_adatas, d_model = result
            payload = {
                "spec": spec,
                "d_model": d_model,
                "train_features": train_features.detach().cpu().contiguous(),
                "val_features": val_features.detach().cpu().contiguous(),
            }
            _save_cache(cache_path, payload)

    if not cache_hit:
        return train_features, val_features, train_adatas, val_adatas, d_model
    return (
        payload["train_features"].to(cfg.device),
        payload["val_features"].to(cfg.device),
        _read_adatas(train_paths),
        _read_adatas(val_paths),
        payload["d_model"],
    )
