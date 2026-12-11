"""Write the composed training config of a model (needed by run.py and the stride planner when the
checkpoint directory has no config.yaml, as with the published checkpoints).

Usage (from h_jepa/): python adaptive_stride/dump_train_config.py fourroom_hjepa_l3 OUT/config.yaml
"""
import sys
from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

if __name__ == '__main__':
    name, out = sys.argv[1], Path(sys.argv[2])
    with initialize_config_dir(config_dir=str(Path(__file__).resolve().parents[1] / 'config' / 'train'), version_base=None):
        cfg = compose(config_name=name)
    out.parent.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, out)
    print('wrote', out)
