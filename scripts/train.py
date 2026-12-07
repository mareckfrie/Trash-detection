import argparse
import sys
from pathlib import Path
from typing import Any

_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from src.training import train_yolo
from src.config import load_config, load_data_config


def main()->Any:
    parser = argparse.ArgumentParser(description="Trash detection data split")
    parser.add_argument(
        "--config",
        type=str,
        default="config/config.yaml",
        help="Path to YAML configuration file (default: config/config.yaml)",
    )

    parser.add_argument(
        "--data",
        type=str,
        default="config/data.yaml",
        help="Path to dataset configuration file",
    )
    
    # Load args
    args = parser.parse_args()
    config = load_config(args.config)
    data_config = load_data_config(args.data)
    # Model training
    results = train_yolo(config=config,data_config=data_config)
    return results




if __name__ == "__main__":
    main()





