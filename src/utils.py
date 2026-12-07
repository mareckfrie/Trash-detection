import shutil

from pathlib import Path
from typing import Union

from ultralytics import YOLO 
from src.model import YOLOv8Detector

def get_best(checkpoint_path: Union[str, Path]) -> YOLO:
   
    ckpt_file = Path(checkpoint_path)
    if not ckpt_file.exists():
        raise FileNotFoundError(f"Checkpoint cannot be found : {ckpt_file}")
    return YOLOv8Detector(str(ckpt_file))


def export_onnx(model: YOLOv8Detector, export_onnx_path: Union[str, Path], imgsz: int = 256) -> Path:
    
    exported_file = Path(model.export(format="onnx", imgsz=imgsz))
    target_dir = Path(export_onnx_path)
    target_dir.mkdir(parents=True, exist_ok=True)

    target_path = target_dir / exported_file.name
    shutil.move(str(exported_file), str(target_path))
    return target_path

