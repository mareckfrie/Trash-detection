"""Run object detection on one image with the exported ONNX model."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import onnxruntime as ort
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "export_onnx" / "best.onnx"
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run best.onnx on an image, save and display the detections."
    )
    parser.add_argument("image", type=Path, help="Path to the input image")
    parser.add_argument(
        "--model", type=Path, default=DEFAULT_MODEL, help="Path to best.onnx"
    )
    parser.add_argument(
        "--confidence", type=float, default=0.25, help="Minimum confidence (default: 0.25)"
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "0"),
        default="auto",
        help="Inference device: auto selects CUDA when ONNX Runtime provides it (default: auto)",
    )
    args = parser.parse_args()

    if not args.image.is_file():
        parser.error(f"Image not found: {args.image}")
    if not args.model.is_file():
        parser.error(f"ONNX model not found: {args.model}")

    image = cv2.imread(str(args.image))
    if image is None:
        parser.error(f"Could not read image: {args.image}")

    # ONNX Runtime on Jetson must be installed with the providers supported by
    # that JetPack release. Prefer CUDA when present; CPU remains a fallback.
    available_providers = ort.get_available_providers()
    use_cuda = "CUDAExecutionProvider" in available_providers
    if args.device == "0" and not use_cuda:
        parser.error(
            "CUDAExecutionProvider is unavailable. Install the ONNX Runtime build "
            "matching your JetPack, or use --device cpu."
        )
    device = "0" if args.device == "0" or (args.device == "auto" and use_cuda) else "cpu"

    # Use the fixed dimensions recorded in the ONNX model. Keeping the original
    # image here lets Ultralytics map the predicted boxes back to its dimensions.
    session = ort.InferenceSession(str(args.model), providers=available_providers)
    input_shape = session.get_inputs()[0].shape
    if len(input_shape) != 4 or not isinstance(input_shape[2], int) or not isinstance(input_shape[3], int):
        parser.error(f"Unsupported ONNX input shape: {input_shape}")
    model_size = max(input_shape[2], input_shape[3])

    model = YOLO(str(args.model), task="detect")
    result = model.predict(
        source=image,
        imgsz=model_size,
        conf=args.confidence,
        device=device,
        verbose=False,
    )[0]

    if result.boxes is None or len(result.boxes) == 0:
        print("Aucun objet détecté.")
    else:
        for box in result.boxes:
            class_id = int(box.cls.item())
            class_name = result.names[class_id]
            confidence = float(box.conf.item())
            print(f"{class_name} ({confidence:.2%})")

    annotated = result.plot()
    output_path = args.image.with_name(f"{args.image.stem}_detection.jpg")
    if not cv2.imwrite(str(output_path), annotated):
        parser.error(f"Could not save annotated image: {output_path}")
    print(f"Image avec détections : {output_path}")

    # Show a window on a Jetson desktop; saving above still works in headless SSH.
    try:
        cv2.imwrite("output.jpg", annotated)
        cv2.imshow("Trash detection", annotated)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    except cv2.error:
        print("Affichage indisponible dans ce terminal ; l’image annotée est enregistrée.")


if __name__ == "__main__":
    main()
