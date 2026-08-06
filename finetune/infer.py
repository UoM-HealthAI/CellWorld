import argparse
from pathlib import Path

import numpy as np
import scanpy as sc
import torch
from torch.utils.data import DataLoader

from data.tokenizer import Tokenizer
from finetune.checkpoint import load_finetuned_checkpoint
from finetune.data import H5ADHilbertDataset, collate_finetune


@torch.no_grad()
def predict_h5ad(
    checkpoint_path,
    input_path,
    output_path,
    *,
    device="cuda",
    num_workers=0,
):
    model, task, config, payload = load_finetuned_checkpoint(
        checkpoint_path, device
    )
    max_len = int(
        payload["architecture"]["model"]["gene_encoder"]["max_len"]
    )
    dataset = H5ADHilbertDataset(
        [Path(input_path)],
        Tokenizer(),
        task,
        patch_size=config.patch_size,
        max_len=max_len,
        spatial_key=config.spatial_key,
        with_targets=False,
    )
    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_finetune,
    )
    adata = sc.read_h5ad(input_path)
    raw_outputs = np.empty((adata.n_obs, task.output_dim), dtype=np.float32)
    device_object = torch.device(device)
    amp_dtype = {
        "fp32": torch.float32,
        "bf16": torch.bfloat16,
    }[config.precision]

    for sample in loader:
        model_batch = {
            key: value.to(device_object)
            for key, value in sample["model_batch"].items()
        }
        with torch.autocast(
            device_type=device_object.type,
            dtype=amp_dtype,
            enabled=amp_dtype != torch.float32,
        ):
            patch_outputs = model(model_batch)
        raw_outputs[sample["cell_indices"][0].numpy()] = (
            patch_outputs[0].float().cpu().numpy()
        )

    task.write_predictions(adata, torch.from_numpy(raw_outputs))
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(output)
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()
    output = predict_h5ad(
        args.ckpt,
        args.input,
        args.output,
        device=args.device,
        num_workers=args.num_workers,
    )
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
