import sys
from pathlib import Path
from omegaconf import OmegaConf
from configs.config import Config


def resolve_config(cfg_path, overrides):
    schema = OmegaConf.structured(Config)
    cli_cfg = OmegaConf.from_dotlist(overrides)
    resume = OmegaConf.select(cli_cfg, "training.resume")
    yaml_path = Path(resume).resolve().parent.parent / "config.yaml" if resume else cfg_path
    yaml_cfg = OmegaConf.load(yaml_path)
    cfg = OmegaConf.merge(schema, yaml_cfg, cli_cfg)
    return cfg, yaml_path


def main():
    args = sys.argv[1:]
    validate_config = args[0] == "--validate-config"
    if validate_config:
        args = args[1:]

    cfg_path, *overrides = args
    cfg, _ = resolve_config(cfg_path, overrides)

    if validate_config:
        print(OmegaConf.to_yaml(cfg, resolve=True))
        return

    from engines import Trainer

    Trainer(cfg).train()


if __name__ == "__main__":
    main()
