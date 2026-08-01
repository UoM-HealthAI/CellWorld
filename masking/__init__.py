from masking.random import RandomMask


def build(cfg):
    return RandomMask(mask_ratio=cfg.mask_ratio)
