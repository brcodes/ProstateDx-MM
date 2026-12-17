"""``python -m prostatedx.train +experiment=<name> [overrides]`` (Hydra).

Experiments live in ``configs/experiment/``. ``scratch`` runs on synthetic data and is the only
experiment allowed from a dirty git tree (its results are never cited).
"""

from __future__ import annotations

from hydra import main as hydra_main
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig

from prostatedx.train.run import CONFIG_DIR, train


@hydra_main(config_path=str(CONFIG_DIR), config_name="train", version_base="1.3")
def main(cfg: DictConfig) -> None:
    """Hydra entry point; the experiment name is the chosen ``experiment`` config."""
    experiment = HydraConfig.get().runtime.choices.get("experiment")
    if not experiment:
        raise SystemExit("choose an experiment: python -m prostatedx.train +experiment=<name>")
    train(cfg, str(experiment))


if __name__ == "__main__":
    main()
