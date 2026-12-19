# Trash Detection

Trash Detection is an object detection project for locating and classifying litter in images. It uses a YOLO detector trained on a TACO-derived dataset and includes an exported ONNX model for image inference.

## Run inference on Jetson

The repository includes the file `export_onnx/`. It runs on NVIDIA JETSON NANO with CPU, ONNXRuntime, TensorRT
Launch inference on the card like this:
```bash
# Tensor RT
python3 infer_onnx_ort.py 0 --model best_fp16.engine

# ONNXRuntime
python3 infer_onnx_ort.py 0 --model best.onnx --device 0

# CPU
python3 infer_onnx_ort.py 0 --model best.onnx --device cpu

```

Inference configuration is in [`export_onnx/config.yaml`](export_onnx/config.yaml).

### Jetson Nano Inference Benchmark

| Backend / Device | Model | FPS |
|---|---|---:|
| CPU (`--device cpu`) | `best.onnx` | 1.5 |
| ONNX Runtime CUDA (`--device 0`) | `best.onnx` | 7 |
| TensorRT FP16 | `best_fp16.engine` | 13 |

## Model Performance & Training Curves

| Checkpoint | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| Best (Epoch 290) | 0.678 | 0.355 | 0.383 | 0.293 |
| Final (Epoch 300) | 0.641 | 0.363 | 0.383 | 0.293 |

| Training Metrics | Precision-Recall Curve |
|---|---|
| ![Training results](scripts/runs/detect/outputs/yolo/yolov8_vehicle_experiment/results.png) | ![Box PR curve](scripts/runs/detect/outputs/yolo/yolov8_vehicle_experiment/BoxPR_curve.png) |

| F1-Confidence Curve | Confusion Matrix |
|---|---|
| ![Box F1 curve](scripts/runs/detect/outputs/yolo/yolov8_vehicle_experiment/BoxF1_curve.png) | ![Confusion matrix](scripts/runs/detect/outputs/yolo/yolov8_vehicle_experiment/confusion_matrix_normalized.png) |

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



## Repository layout

- `config/` — dataset and training configuration
- `archive/` — train, validation, and test images and YOLO labels
- `scripts/infer_onnx.py` — single-image ONNX inference
- `scripts/train.py` — YOLO training entry point
- `export_onnx/best.onnx` — exported detector used by the inference script
- `scripts/runs/detect/outputs/` — saved training and validation visualizations
