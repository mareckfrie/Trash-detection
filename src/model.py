
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import torch
import torch.nn as nn






# ==============================================================================
# 1. YOLOv8 Trash Detector
# ==============================================================================

class YOLOv8Detector:
    """Ultralytics YOLOv8 wrapper for vehicle and large-vehicle detection.

    Provides a clean, unified API for training, validation, inference,
    and TensorRT/ONNX export for NVIDIA Jetson deployment.
    """

    def __init__(
        self,
        model_name: str = "yolov8n.pt",
        task: str = "detect",
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        target_classes: Optional[List[str]] = None,
    ) -> None:
        """Initialize the YOLOv8 Detector.

        Args:
            model_name: Base weights ('yolov8n.pt', 'yolov8s.pt') or YAML config.
            task: Task type ('detect').
            conf_threshold: Default confidence threshold for detection.
            iou_threshold: Default NMS IoU threshold.
            target_classes: Filter class names (e.g., ['large-vehicle', 'small-vehicle']).
        """
        from ultralytics import YOLO

        self.model_name = model_name
        self.task = task
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.target_classes = target_classes or ["large-vehicle", "small-vehicle"]

        self.model = YOLO(model_name, task=task)

    def train(
        self,
        data_yaml: Union[str, Path],
        epochs: int = 50,
        imgsz: int = 512,
        batch: int = 16,
        device: str = "0",
        project: str = "outputs/yolo",
        name: str = "yolov8_vehicle_experiment",
        **kwargs: Any,
    ) -> Any:
        """Train the YOLOv8 model on a prepared dataset.

        Args:
            data_yaml: Path to data.yaml containing train/val paths and class names.
            epochs: Total training epochs.
            imgsz: Input image dimensions.
            batch: Batch size.
            device: CUDA device index or 'cpu'.
            project: Directory to save run results.
            name: Subdirectory name for the experiment.
            **kwargs: Extra arguments passed to ultralytics.YOLO.train.

        Returns:
            Any: Ultralytics training results summary.
        """
        results = self.model.train(
            data=str(data_yaml),
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            device=device,
            project=project,
            name=name,
            **kwargs,
        )
        return results

    def predict(
        self,
        source: Any,
        conf: Optional[float] = None,
        iou: Optional[float] = None,
        imgsz: int = 512,
        save: bool = False,
        **kwargs: Any,
    ) -> List[Any]:
        """Run object detection on an image, numpy array, or directory.

        Args:
            source: Image path, numpy array, PIL Image, or directory.
            conf: Confidence threshold override.
            iou: NMS IoU threshold override.
            imgsz: Input resolution.
            save: Whether to save annotated prediction images.
            **kwargs: Additional prediction parameters.

        Returns:
            List[ultralytics.engine.results.Results]: Detection results.
        """
        return self.model.predict(
            source=source,
            conf=conf or self.conf_threshold,
            iou=iou or self.iou_threshold,
            imgsz=imgsz,
            save=save,
            **kwargs,
        )

    def validate(self, data_yaml: Union[str, Path], imgsz: int = 512) -> Any:
        """Run validation on the dataset to compute mAP50, mAP50-95.

        Args:
            data_yaml: Path to data.yaml.
            imgsz: Input image resolution.

        Returns:
            Any: Validation metrics object.
        """
        return self.model.val(data=str(data_yaml), imgsz=imgsz)

    def export(self, format: str = "onnx", **kwargs: Any) -> str:
        """Export the model for production / Jetson deployment.

        Args:
            format: Target export format ('onnx', 'engine', 'torchscript').
            **kwargs: Additional export arguments (e.g. half=True, dynamic=True).

        Returns:
            str: Path to the exported model file.
        """
        return str(self.model.export(format=format, **kwargs))