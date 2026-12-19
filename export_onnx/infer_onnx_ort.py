#!/usr/bin/env python3
"""Standalone ONNX Runtime (GPU/CPU) inference script for NVIDIA Jetson Nano."""

import argparse
import ast
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import onnxruntime as ort
import paho.mqtt.client as mqtt
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = SCRIPT_DIR / "config.yaml"
DEFAULT_MODEL = SCRIPT_DIR / "best.onnx"

# Distinct BGR palette for bounding-box visualization across 18 TACO classes.
PALETTE = (
    (56, 56, 255),
    (151, 157, 255),
    (31, 112, 255),
    (29, 178, 255),
    (49, 210, 207),
    (10, 249, 72),
    (23, 204, 146),
    (134, 219, 61),
    (52, 147, 26),
    (187, 212, 0),
    (168, 153, 44),
    (255, 194, 0),
    (147, 69, 52),
    (255, 115, 100),
    (236, 24, 0),
    (255, 56, 132),
    (133, 0, 82),
    (255, 56, 203),
)
class TRTRunner:
    def __init__(self, engine_path):
        self.logger = trt.Logger(trt.Logger.WARNING)
        with open(engine_path, "rb") as f, trt.Runtime(self.logger) as runtime:
            self.engine = runtime.deserialize_cuda_engine(f.read())
        self.context = self.engine.create_execution_context()
        self.stream = cuda.Stream()

        self.inputs = []
        self.outputs = []
        self.bindings = []

        for binding in self.engine:
            shape = self.engine.get_binding_shape(binding)
            dtype = trt.nptype(self.engine.get_binding_dtype(binding))
            size = int(np.prod(shape))
            host_mem = cuda.pagelocked_empty(size, dtype)
            dev_mem = cuda.mem_alloc(host_mem.nbytes)
            self.bindings.append(int(dev_mem))
            if self.engine.binding_is_input(binding):
                self.inputs.append((host_mem, dev_mem, shape, dtype))
            else:
                self.outputs.append((host_mem, dev_mem, shape, dtype))

    def run(self, input_tensor):
        in_host, in_dev, _, in_dtype = self.inputs[0]
        np.copyto(in_host, input_tensor.astype(in_dtype).ravel())

        cuda.memcpy_htod_async(in_dev, in_host, self.stream)
        self.context.execute_async_v2(
            bindings=self.bindings, stream_handle=self.stream.handle
        )

        results = []
        for out_host, out_dev, out_shape, _ in self.outputs:
            cuda.memcpy_dtoh_async(out_host, out_dev, self.stream)
        self.stream.synchronize()

        for out_host, _, out_shape, _ in self.outputs:
            results.append(out_host.reshape(out_shape).copy())
        return results

def _parse_scalar(raw_value: str) -> Any:
    """Convert a simple YAML scalar token into a Python primitive."""
    val = raw_value.strip()
    if not val:
        return ""
    if (val.startswith('"') and val.endswith('"')) or (val.startswith("'") and val.endswith("'")):
        return val[1:-1]
    lower = val.lower()
    if lower == "true":
        return True
    if lower == "false":
        return False
    if lower in ("null", "none", "~"):
        return None
    try:
        return int(val)
    except ValueError:
        pass
    try:
        return float(val)
    except ValueError:
        pass
    return val


def _fallback_yaml_load(text: str) -> Dict[str, Any]:
    """Minimal YAML subset parser when PyYAML is unavailable."""
    data = {}  # type: Dict[str, Any]
    current_list_key = None  # type: Optional[str]
    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        stripped = line.lstrip()
        if stripped.startswith("- ") and current_list_key is not None:
            data[current_list_key].append(_parse_scalar(stripped[2:]))
            continue
        if ":" in line:
            key, rest = line.split(":", 1)
            key = key.strip()
            rest = rest.strip()
            if not rest:
                data[key] = []
                current_list_key = key
            else:
                data[key] = _parse_scalar(rest)
                current_list_key = None
    return data


def load_config(config_path: Path) -> Dict[str, Any]:
    """Load configuration from config.yaml using PyYAML or a built-in fallback."""
    if not config_path.is_file():
        return {}
    text = config_path.read_text(encoding="utf-8")
    try:
        import yaml

        loaded = yaml.safe_load(text)
        return loaded if isinstance(loaded, dict) else {}
    except ImportError:
        return _fallback_yaml_load(text)


def load_class_names(config: Dict[str, Any], session: ort.InferenceSession) -> Dict[int, str]:
    """Resolve class ID -> label mapping from config.yaml or ONNX metadata."""
    names_cfg = config.get("names")
    if isinstance(names_cfg, list) and names_cfg:
        return {idx: str(name) for idx, name in enumerate(names_cfg)}
    if isinstance(names_cfg, dict) and names_cfg:
        return {int(k): str(v) for k, v in names_cfg.items()}

    meta = session.get_modelmeta().custom_metadata_map
    raw_names = meta.get("names")
    if raw_names:
        parsed = ast.literal_eval(raw_names)
        if isinstance(parsed, dict):
            return {int(k): str(v) for k, v in parsed.items()}
        if isinstance(parsed, list):
            return {idx: str(name) for idx, name in enumerate(parsed)}
    return {}


def resolve_providers(device_arg: str, cache_dir: Optional[Path] = None) -> List[Any]:
    """Select ONNX Runtime execution providers (TensorRT -> CUDA -> CPU)."""
    available = ort.get_available_providers()
    has_trt = "TensorrtExecutionProvider" in available
    has_cuda = "CUDAExecutionProvider" in available

    if device_arg == "trt" and not has_trt:
        raise ValueError(
            "TensorrtExecutionProvider is unavailable. Install onnxruntime-gpu with TensorRT "
            "for JetPack, or use --device 0 / --device cpu."
        )
    if device_arg == "0" and not has_cuda:
        raise ValueError(
            "CUDAExecutionProvider is unavailable. Install onnxruntime-gpu for JetPack, "
            "or use --device cpu."
        )

    if device_arg == "cpu":
        return ["CPUExecutionProvider"]

    providers = []  # type: List[Any]
    if device_arg == "trt" or (device_arg == "auto" and has_trt):
        trt_options = {
            "trt_fp16_enable": True,
            "trt_engine_cache_enable": True,
        }  # type: Dict[str, Any]
        if cache_dir is not None:
            cache_dir.mkdir(parents=True, exist_ok=True)
            trt_options["trt_engine_cache_path"] = str(cache_dir)
        providers.append(("TensorrtExecutionProvider", trt_options))

    if has_cuda and device_arg in ("0", "auto", "trt"):
        providers.append("CUDAExecutionProvider")

    providers.append("CPUExecutionProvider")
    return providers


def letterbox(
    image: np.ndarray,
    target_hw: Tuple[int, int],
    color: Tuple[int, int, int] = (114, 114, 114),
) -> Tuple[np.ndarray, float, Tuple[float, float]]:
    """Resize and pad an image while keeping aspect ratio (YOLOv8 LetterBox)."""
    orig_h, orig_w = image.shape[:2]
    target_h, target_w = target_hw
    scale = min(float(target_h) / float(orig_h), float(target_w) / float(orig_w))

    new_w = int(round(orig_w * scale))
    new_h = int(round(orig_h * scale))
    dw = (target_w - new_w) / 2.0
    dh = (target_h - new_h) / 2.0

    if (orig_w, orig_h) != (new_w, new_h):
        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    else:
        resized = image

    top = int(round(dh - 0.1))
    bottom = int(round(dh + 0.1))
    left = int(round(dw - 0.1))
    right = int(round(dw + 0.1))
    padded = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color
    )
    return padded, scale, (left, top)


def preprocess(
    image: np.ndarray, target_hw: Tuple[int, int], norm_factor: float
) -> Tuple[np.ndarray, float, Tuple[float, float]]:
    """Prepare BGR image into NCHW float32 tensor for YOLO ONNX inference."""
    padded, scale, pad = letterbox(image, target_hw)
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    tensor = np.ascontiguousarray(rgb.transpose(2, 0, 1), dtype=np.float32)
    tensor /= float(norm_factor)
    return np.expand_dims(tensor, axis=0), scale, pad


def nms_boxes(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> List[int]:
    """Pure NumPy Non-Maximum Suppression returning kept indices."""
    if len(boxes) == 0:
        return []
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]

    kept = []  # type: List[int]
    while order.size > 0:
        idx = int(order[0])
        kept.append(idx)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[idx], x1[rest])
        yy1 = np.maximum(y1[idx], y1[rest])
        xx2 = np.minimum(x2[idx], x2[rest])
        yy2 = np.minimum(y2[idx], y2[rest])

        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[idx] + areas[rest] - inter
        ious = np.where(union > 0.0, inter / union, 0.0)
        order = rest[ious <= iou_threshold]
    return kept


def postprocess(
    raw_output: np.ndarray,
    orig_shape: Tuple[int, int],
    scale: float,
    pad: Tuple[float, float],
    conf_threshold: float,
    iou_threshold: float,
) -> List[Tuple[int, float, Tuple[int, int, int, int]]]:
    """Decode raw YOLOv8 ONNX output tensor into (class_id, score, xyxy) detections."""
    preds = np.squeeze(raw_output, axis=0)
    if preds.ndim != 2:
        raise ValueError("Unexpected ONNX output shape: {}".format(raw_output.shape))

    if preds.shape[0] < preds.shape[1]:
        preds = preds.T

    if preds.shape[1] < 5:
        raise ValueError("Unsupported prediction vector width: {}".format(preds.shape[1]))

    boxes_xywh = preds[:, :4]
    class_scores = preds[:, 4:]
    class_ids = np.argmax(class_scores, axis=1)
    confidences = class_scores[np.arange(len(class_scores)), class_ids]

    mask = confidences >= conf_threshold
    if not np.any(mask):
        return []

    boxes_xywh = boxes_xywh[mask]
    confidences = confidences[mask]
    class_ids = class_ids[mask]

    half_w = boxes_xywh[:, 2] / 2.0
    half_h = boxes_xywh[:, 3] / 2.0
    xyxy = np.empty_like(boxes_xywh)
    xyxy[:, 0] = boxes_xywh[:, 0] - half_w
    xyxy[:, 1] = boxes_xywh[:, 1] - half_h
    xyxy[:, 2] = boxes_xywh[:, 0] + half_w
    xyxy[:, 3] = boxes_xywh[:, 1] + half_h

    pad_left, pad_top = pad
    xyxy[:, [0, 2]] = (xyxy[:, [0, 2]] - pad_left) / scale
    xyxy[:, [1, 3]] = (xyxy[:, [1, 3]] - pad_top) / scale

    orig_h, orig_w = orig_shape
    xyxy[:, [0, 2]] = np.clip(xyxy[:, [0, 2]], 0.0, float(orig_w))
    xyxy[:, [1, 3]] = np.clip(xyxy[:, [1, 3]], 0.0, float(orig_h))

    max_wh = 7680.0
    offsets = class_ids.astype(np.float32)[:, None] * max_wh
    kept_indices = nms_boxes(xyxy + offsets, confidences, iou_threshold)

    detections = []  # type: List[Tuple[int, float, Tuple[int, int, int, int]]]
    for idx in kept_indices:
        x1, y1, x2, y2 = [int(round(v)) for v in xyxy[idx]]
        detections.append((int(class_ids[idx]), float(confidences[idx]), (x1, y1, x2, y2)))
    return detections


def draw_detections(
    image: np.ndarray,
    detections: List[Tuple[int, float, Tuple[int, int, int, int]]],
    names: Dict[int, str],
) -> np.ndarray:
    """Draw bounding boxes and labels onto a copy of the original image."""
    annotated = image.copy()
    line_width = max(int(round(sum(image.shape[:2]) / 2.0 * 0.003)), 2)
    font_scale = max(line_width / 3.0, 0.5)
    font_thickness = max(line_width - 1, 1)

    for class_id, confidence, (x1, y1, x2, y2) in detections:
        color = PALETTE[class_id % len(PALETTE)]
        class_name = names.get(class_id, str(class_id))
        label = "{} {:.2f}".format(class_name, confidence)

        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness=line_width, lineType=cv2.LINE_AA)
        (text_w, text_h), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness
        )
        outside = y1 - text_h - 4 >= 0
        bg_y1 = y1 - text_h - 6 if outside else y1
        bg_y2 = y1 if outside else y1 + text_h + 6
        text_y = y1 - 3 if outside else y1 + text_h + 3

        cv2.rectangle(
            annotated,
            (x1, bg_y1),
            (x1 + text_w + 4, bg_y2 + (0 if outside else baseline)),
            color,
            thickness=-1,
        )
        cv2.putText(
            annotated,
            label,
            (x1 + 2, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            thickness=font_thickness,
            lineType=cv2.LINE_AA,
        )
    return annotated


def resolve_model_path(cli_model: Optional[Path], config: Dict[str, Any], config_path: Path) -> Path:
    """Resolve model path from --model, config.yaml, or default best.onnx."""
    if cli_model is not None:
        return cli_model
    cfg_model = config.get("model")
    if cfg_model:
        candidate = Path(str(cfg_model))
        if not candidate.is_absolute():
            candidate = (config_path.resolve().parent / candidate).resolve()
        return candidate
    return DEFAULT_MODEL


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run ONNX Runtime (GPU/CPU) on camera stream and publish detections via MQTT."
    )
    parser.add_argument("video_flux", type=int, default=None, help="Camera index (e.g. 0)")
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="Path to config.yaml (default: export_onnx/config.yaml)",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=None,
        help="Path to ONNX model (overrides config.yaml)",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=None,
        help="Minimum confidence (default: from config.yaml or 0.5)",
    )
    parser.add_argument(
        "--iou",
        type=float,
        default=None,
        help="NMS IoU threshold (default: from config.yaml or 0.55)",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "0", "trt"),
        default=None,
        help="Inference device: auto prefers TensorRT/CUDA, or force trt/0/cpu (default: auto)",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    model_path = resolve_model_path(args.model, config, args.config)
    conf_threshold = float(args.confidence if args.confidence is not None else config.get("confidence", 0.5))
    iou_threshold = float(args.iou if args.iou is not None else config.get("iou_threshold", 0.55))
    device_arg = str(args.device if args.device is not None else config.get("device", "auto"))
    norm_factor = float(config.get("normalisation_factor", 255.0))

    if not model_path.is_file():
        parser.error("ONNX model not found: {}".format(model_path))

    config_mqtt = config.get("mqtt", {})
    broker = config_mqtt.get("broker")
    port = int(config_mqtt.get("port", 1883))
    topic = config_mqtt.get("topic")

    if hasattr(mqtt, "CallbackAPIVersion"):
        mqtt_client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="jetson_nano_ort")
    else:
        mqtt_client = mqtt.Client(client_id="jetson_nano_ort")
    mqtt_client.connect(broker, port, keepalive=60)
    mqtt_client.loop_start()

    trt_cache_dir = SCRIPT_DIR / "trt_cache"
    try:
        providers = resolve_providers(device_arg, cache_dir=trt_cache_dir)
    except ValueError as exc:
        mqtt_client.loop_stop()
        mqtt_client.disconnect()
        parser.error(str(exc))
    use_trt = str(model_path).endswith(".engine")
    # Compilation mode
    if use_trt:
        session = TRTRunner(str(model_path))
    else:
        session = ort.InferenceSession(str(model_path), providers=providers)
        print("ONNX Runtime providers:", session.get_providers())

    cap = cv2.VideoCapture(args.video_flux)
    if not cap.isOpened():
        mqtt_client.loop_stop()
        mqtt_client.disconnect()
        raise RuntimeError("Impossible d'ouvrir /dev/video{}".format(args.video_flux))

    try:
        if use_trt:
            input_shape = session.inputs[0][2]
        else:
            input_info = session.get_inputs()[0]
            input_shape = input_info.shape
        if (
            len(input_shape) == 4
            and isinstance(input_shape[2], int)
            and isinstance(input_shape[3], int)
        ):
            target_hw = (input_shape[2], input_shape[3])
        else:
            imgsz = int(config.get("imgsz", 256))
            target_hw = (imgsz, imgsz)

        names = load_class_names(config, session)
        while True:
            t0 = time.perf_counter()
            ret, frame = cap.read()
            if not ret:
                break
            blob, scale, pad = preprocess(frame, target_hw, norm_factor)
            if use_trt:
                raw_output = session.run(blob)[0]
                detections = postprocess(
                    raw_output=raw_output,
                    orig_shape=frame.shape[:2],
                    scale=scale,
                    pad=pad,
                    conf_threshold=conf_threshold,
                    iou_threshold=iou_threshold,
                )
            else:    
                raw_output = session.run(None, {input_info.name: blob})[0]
                detections = postprocess(
                    raw_output=raw_output,
                    orig_shape=frame.shape[:2],
                    scale=scale,
                    pad=pad,
                    conf_threshold=conf_threshold,
                    iou_threshold=iou_threshold,
                )

            if not detections:
                print("Aucun objet détecté.")
            else:
                for class_id, confidence, _ in detections:
                    class_name = names.get(class_id, str(class_id))
                    print("{} ({:.2%})".format(class_name, confidence))

            latency_ms = (time.perf_counter() - t0) * 1000.0
            fps = round(1000.0 / latency_ms, 1) if latency_ms > 0 else 0.0

            payload_dict = {
                "class": names.get(detections[0][0], str(detections[0][0])) if detections else None,
                "confidence": detections[0][1] if detections else None,
                "latency_ms": round(latency_ms, 2),
                "fps": fps,
            }
            mqtt_client.publish(topic, json.dumps(payload_dict), qos=1)

            annotated = draw_detections(frame, detections, names)
            cv2.putText(annotated, "FPS: {:.1f}".format(fps), (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.imshow("Trash detection", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        mqtt_client.loop_stop()
        mqtt_client.disconnect()


if __name__ == "__main__":
    main()
