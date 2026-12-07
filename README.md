# Trash Detection

Trash Detection is an object detection project for locating and classifying litter in images. It uses a YOLO detector trained on a TACO-derived dataset and includes an exported ONNX model for image inference.

## Labels

The dataset has 18 classes. The class ID is the position in this list, starting at 0:

| ID | Label |
|---:|---|
| 0 | Aluminium foil |
| 1 | Bottle cap |
| 2 | Bottle |
| 3 | Broken glass |
| 4 | Can |
| 5 | Carton |
| 6 | Cigarette |
| 7 | Cup |
| 8 | Lid |
| 9 | Other litter |
| 10 | Other plastic |
| 11 | Paper |
| 12 | Plastic bag - wrapper |
| 13 | Plastic container |
| 14 | Pop tab |
| 15 | Straw |
| 16 | Styrofoam piece |
| 17 | Unlabeled litter |

Labels use the YOLO bounding-box format: `class_id x_center y_center width height`, with coordinates normalized to the image dimensions.

## Example labels and predictions

The following are saved validation visualizations from a training run. The labels view shows dataset ground truth boxes; the predictions view shows the model's predicted classes, confidence scores, and boxes. These images are useful examples, not a claim of current benchmark performance.

| Ground-truth labels | Model predictions |
|---|---|
| ![Ground truth labels for validation images](scripts/runs/detect/outputs/yolo/yolov8_vehicle_experiment/val_batch0_labels.jpg) | ![Predictions for validation images](scripts/runs/detect/outputs/yolo/yolov8_vehicle_experiment/val_batch0_pred.jpg) |

For example, predictions include classes such as **Bottle cap**, **Cup**, and **Plastic bag - wrapper**. Each prediction is drawn as a bounding box and labeled with its confidence score. The saved example also shows missed and overlapping detections, so review results on your own images before relying on them.

## Run inference

The repository includes `export_onnx/best.onnx`. Install the Python project and its dependencies in an environment that supports Ultralytics, OpenCV, and ONNX Runtime, then run:

```bash
python scripts/infer_onnx.py path/to/image.jpg
```

The script prints each detected class and confidence, saves an annotated image next to the input as `image_detection.jpg`, and attempts to display it. Set a confidence threshold or model path with:

```bash
python scripts/infer_onnx.py path/to/image.jpg --confidence 0.4
python scripts/infer_onnx.py path/to/image.jpg --model export_onnx/best.onnx --device cpu
```

Use `--device auto` (the default) to select CUDA when the installed ONNX Runtime exposes the CUDA provider, or `--device cpu` to force CPU inference. CUDA support depends on the ONNX Runtime build installed for your platform.

## Dataset and training

Dataset split paths and class names are defined in [`config/data.yaml`](config/data.yaml). The dataset is based on TACO v3, exported in YOLO format through Roboflow; see [`archive/README.dataset.txt`](archive/README.dataset.txt) for the export notes and license. The training entry point is:

```bash
python scripts/train.py
```

Training configuration is in [`config/config.yaml`](config/config.yaml). The YAML files currently contain machine-specific absolute dataset and output paths, so update those paths for your checkout before training.

## Repository layout

- `config/` — dataset and training configuration
- `archive/` — train, validation, and test images and YOLO labels
- `scripts/infer_onnx.py` — single-image ONNX inference
- `scripts/train.py` — YOLO training entry point
- `export_onnx/best.onnx` — exported detector used by the inference script
- `scripts/runs/detect/outputs/` — saved training and validation visualizations
