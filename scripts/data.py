import argparse
import sys
from pathlib import Path
from typing import Tuple

_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from src.dataset import load_split
from src.config import load_config

def main()->Tuple:
    parser = argparse.ArgumentParser(description="Trash detection data split")
    parser.add_argument(
        "--config",
        type=str,
        default="config/config.yaml",
        help="Path to YAML configuration file (default: config/config.yaml)",
    )
    args = parser.parse_args()
    config = load_config(args.config)

    train_dataset, val_dataset = load_split(config=config)
    return train_dataset, val_dataset



if __name__ == "__main__":
    main()