from pathlib import Path
from typing import Any, Dict

from src.model import YOLOv8Detector
from src.dataset import load_tensor
from src.utils import get_best, export_onnx


def train_yolo(config: Dict[str, Any], data_config: Dict[str,Any]) -> Dict[str, Any]:
    
    # Get config
    yolo_cfg = config.get("model", {}).get("yolov8", {})
    train_cfg = config.get("training", {})
    data_yaml = data_config["config_path"]
    # Training config
    optimizer_name = train_cfg.get("optimizer", "Adamw")
    phase = train_cfg.get("phase","training")
    epochs = int(train_cfg.get("epochs", 15))
    batch = int(train_cfg.get("batch_size", 16))
    lr0 = float(train_cfg.get("lr0",0.001))

    

    # Export config
    onnx_path = config.get("export_onnx_path")
    
    # Initialize model
    detector = YOLOv8Detector(
        model_name=yolo_cfg.get("model_name", "yolov8n.pt"),
    )

    #train_dataset, val_dataset = load_tensor(config=config)
    #data = train_dataset if phase =="training" else val_dataset
    results = detector.train(
        data_yaml=data_yaml,
        epochs=epochs,
        batch=batch,
        optimizer=optimizer_name,
        lr0=lr0,
    )
    
    # Get Best
    best_weights = Path(results.save_dir) / "weights" / "best.pt"
    best_model = get_best(best_weights)
    # Export onnx
    onnx_file = export_onnx(model=best_model, opset_version = 12,export_onnx_path=onnx_path, imgsz=256)



    return {"results": results, "Onnx Export Path": onnx_file}