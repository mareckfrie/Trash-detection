#!/usr/bin/env python3
"""Standalone ONNX Runtime object detection for NVIDIA Jetson Nano (Ubuntu)."""

import argparse
import ast
import ctypes
import ctypes.util
import json
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import paho.mqtt.client as mqtt

try:
    import onnxruntime as ort
except ImportError:
    ort = None  # type: ignore

try:
    import tensorrt as trt
except ImportError:
    trt = None  # type: ignore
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
    """Minimal YAML subset parser when PyYAML is unavailable on Jetson Nano."""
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


def load_class_names(config: Dict[str, Any], session: Optional[Any] = None) -> Dict[int, str]:
    """Resolve class ID -> label mapping from config.yaml or ONNX metadata."""
    names_cfg = config.get("names")
    if isinstance(names_cfg, list) and names_cfg:
        return {idx: str(name) for idx, name in enumerate(names_cfg)}
    if isinstance(names_cfg, dict) and names_cfg:
        return {int(k): str(v) for k, v in names_cfg.items()}

    if session is not None:
        meta = session.get_modelmeta().custom_metadata_map
        raw_names = meta.get("names")
        if raw_names:
            parsed = ast.literal_eval(raw_names)
            if isinstance(parsed, dict):
                return {int(k): str(v) for k, v in parsed.items()}
            if isinstance(parsed, list):
                return {idx: str(name) for idx, name in enumerate(parsed)}
    return {}


def _load_cudart() -> Optional[ctypes.CDLL]:
    """Load CUDA Runtime shared library for zero-dependency GPU buffer management."""
    candidates = []  # type: List[str]
    found = ctypes.util.find_library("cudart")
    if found:
        candidates.append(found)
    candidates.extend([
        "/usr/local/cuda/lib64/libcudart.so",
        "/usr/local/cuda-10.2/lib64/libcudart.so",
        "libcudart.so",
    ])
    for path in candidates:
        try:
            lib = ctypes.CDLL(path)
            lib.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
            lib.cudaMalloc.restype = ctypes.c_int
            lib.cudaMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
            lib.cudaMemcpy.restype = ctypes.c_int
            lib.cudaFree.argtypes = [ctypes.c_void_p]
            lib.cudaFree.restype = ctypes.c_int
            return lib
        except OSError:
            continue
    return None


def _find_trtexec() -> Optional[str]:
    """Locate trtexec binary on Jetson Nano / Linux."""
    default_bin = Path("/usr/src/tensorrt/bin/trtexec")
    if default_bin.is_file():
        return str(default_bin)
    return shutil.which("trtexec")


class NativeTensorRTBackend:
    """Native TensorRT 8.x FP16 inference backend using ctypes + libcudart (no pycuda)."""

    def __init__(self, model_path: Path) -> None:
        if trt is None:
            raise RuntimeError("Module 'tensorrt' introuvable.")
        self.cudart = _load_cudart()
        if self.cudart is None:
            raise RuntimeError("Bibliothèque CUDA 'libcudart.so' introuvable.")

        if model_path.suffix.lower() == ".engine":
            engine_path = model_path
        else:
            engine_path = model_path.with_name("{}_fp16.engine".format(model_path.stem))
            if not engine_path.is_file():
                trtexec_bin = _find_trtexec()
                if trtexec_bin is None:
                    raise RuntimeError("trtexec introuvable pour compiler l'engine TensorRT.")
                print(
                    "Compilation TensorRT FP16 vers {} (1-3 min au 1er lancement)...".format(
                        engine_path
                    )
                )
                cmd = [
                    trtexec_bin,
                    "--onnx={}".format(model_path),
                    "--saveEngine={}".format(engine_path),
                    "--fp16",
                ]
                subprocess.run(cmd, check=True)

        logger = trt.Logger(trt.Logger.WARNING)
        runtime = trt.Runtime(logger)
        self.engine = runtime.deserialize_cuda_engine(engine_path.read_bytes())
        if self.engine is None:
            raise RuntimeError("Impossible de charger l'engine TensorRT: {}".format(engine_path))
        self.context = self.engine.create_execution_context()

        self.bindings = []  # type: List[int]
        self.device_ptrs = []  # type: List[ctypes.c_void_p]
        self.input_shape = ()  # type: Tuple[int, ...]
        self.input_dtype = np.float32
        self.input_ptr = None  # type: Optional[ctypes.c_void_p]
        self.output_ptr = None  # type: Optional[ctypes.c_void_p]
        self.output_host = np.empty(0, dtype=np.float32)

        for idx in range(self.engine.num_bindings):
            shape = tuple(int(d) for d in self.engine.get_binding_shape(idx))
            dtype = trt.nptype(self.engine.get_binding_dtype(idx))
            nbytes = int(np.prod(shape)) * np.dtype(dtype).itemsize
            d_ptr = ctypes.c_void_p()
            err = self.cudart.cudaMalloc(ctypes.byref(d_ptr), nbytes)
            if err != 0:
                raise RuntimeError("cudaMalloc failed with code {}".format(err))
            self.device_ptrs.append(d_ptr)
            self.bindings.append(int(d_ptr.value))
            if self.engine.binding_is_input(idx):
                self.input_shape = shape
                self.input_dtype = dtype
                self.input_ptr = d_ptr
            else:
                self.output_ptr = d_ptr
                self.output_host = np.empty(shape, dtype=dtype)

        print("Backend actif : TensorRT {} FP16 ({})".format(trt.__version__, engine_path.name))

    def infer(self, blob: np.ndarray) -> np.ndarray:
        arr = np.ascontiguousarray(blob, dtype=self.input_dtype)
        err = self.cudart.cudaMemcpy(
            self.input_ptr, arr.ctypes.data_as(ctypes.c_void_p), arr.nbytes, 1
        )
        if err != 0:
            raise RuntimeError("cudaMemcpy H2D failed with code {}".format(err))
        if not self.context.execute_v2(bindings=self.bindings):
            raise RuntimeError("TensorRT execute_v2 failed")
        err = self.cudart.cudaMemcpy(
            self.output_host.ctypes.data_as(ctypes.c_void_p),
            self.output_ptr,
            self.output_host.nbytes,
            2,
        )
        if err != 0:
            raise RuntimeError("cudaMemcpy D2H failed with code {}".format(err))
        return self.output_host

    def close(self) -> None:
        for d_ptr in self.device_ptrs:
            if d_ptr.value:
                self.cudart.cudaFree(d_ptr)
        self.device_ptrs.clear()


class ONNXRuntimeBackend:
    """ONNX Runtime inference backend (CPU/CUDA/ORT-TRT fallback)."""

    def __init__(self, model_path: Path, providers: List[Any]) -> None:
        if ort is None:
            raise RuntimeError("Module 'onnxruntime' introuvable.")
        self.session = ort.InferenceSession(str(model_path), providers=providers)
        self.input_info = self.session.get_inputs()[0]
        self.input_shape = tuple(self.input_info.shape)
        print("Backend actif : ONNX Runtime", self.session.get_providers())

    def infer(self, blob: np.ndarray) -> np.ndarray:
        return self.session.run(None, {self.input_info.name: blob})[0]

    def close(self) -> None:
        pass


def resolve_providers(device_arg: str, cache_dir: Optional[Path] = None) -> List[Any]:
    """Select ONNX Runtime execution providers compatible with Jetson Nano (TensorRT/CUDA/CPU)."""
    if ort is None:
        return []
    available = ort.get_available_providers()
    has_trt = "TensorrtExecutionProvider" in available
    has_cuda = "CUDAExecutionProvider" in available

    if device_arg == "trt" and not has_trt:
        raise ValueError(
            "TensorrtExecutionProvider is unavailable. Install the ONNX Runtime GPU/TensorRT "
            "build matching your JetPack, or use --device 0 / --device cpu."
        )
    if device_arg == "0" and not (has_trt or has_cuda):
        raise ValueError(
            "CUDAExecutionProvider is unavailable. Install the ONNX Runtime build "
            "matching your JetPack, or use --device cpu."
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

    if has_cuda and (device_arg in ("0", "auto", "trt")):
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

    # Standard Ultralytics export is (4 + num_classes, num_anchors); transpose if needed.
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

    # Convert center-xywh -> xyxy in letterboxed coordinates, then map back to image.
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

    # Class-aware NMS offsets each class onto a disjoint coordinate band.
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
        description="Run best.onnx on an image and display the detections (Jetson Nano standalone)."
    )
    parser.add_argument("video_flux", type=int, default=None,help="Index camera (0)" )
    parser.add_argument(
        "--image", 
        type=Path, 
        default=None, 
        help="Path to the input image")
    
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
        help="Path to best.onnx (overrides config.yaml)",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=None,
        help="Minimum confidence (default: from config.yaml or 0.25)",
    )
    parser.add_argument(
        "--iou",
        type=float,
        default=None,
        help="NMS IoU threshold (default: from config.yaml or 0.45)",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "0", "trt"),
        default=None,
        help="Inference device: auto prefers TensorRT then CUDA, or force trt/0/cpu (default: auto)",
    )
    args = parser.parse_args()

    # config inference
    config = load_config(args.config)
    model_path = resolve_model_path(args.model, config, args.config)
    conf_threshold = float(args.confidence if args.confidence is not None else config.get("confidence", 0.5))
    iou_threshold = float(args.iou if args.iou is not None else config.get("iou_threshold", 0.55))
    device_arg = str(args.device if args.device is not None else config.get("device", "auto"))
    norm_factor = float(config.get("normalisation_factor", 255.0))

    # config MQTT
    config_mqtt = config.get("mqtt", {})
    broker = config_mqtt.get("broker")
    port = config_mqtt.get("port")
    topic = config_mqtt.get("topic")

    if hasattr(mqtt, "CallbackAPIVersion"):
        mqtt_client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="jetson_nano_infer")
    else:
        mqtt_client = mqtt.Client(client_id="jetson_nano_infer")
    mqtt_client.connect(broker, port, keepalive=60)
    mqtt_client.loop_start()


    if not model_path.is_file():
        parser.error("ONNX model not found: {}".format(model_path))



    use_native_trt = (
        trt is not None
        and _load_cudart() is not None
        and (device_arg in ("auto", "trt") or model_path.suffix.lower() == ".engine")
    )

    if use_native_trt:
        backend = NativeTensorRTBackend(model_path)  # type: Any
    else:
        trt_cache_dir = SCRIPT_DIR / "trt_cache"
        try:
            providers = resolve_providers(device_arg, cache_dir=trt_cache_dir)
        except ValueError as exc:
            parser.error(str(exc))
        backend = ONNXRuntimeBackend(model_path, providers)

    if args.video_flux is not None:
        cap = cv2.VideoCapture(args.video_flux)
        if not cap.isOpened():
            backend.close()
            raise RuntimeError(f"Impossible d'ouvrir /dev/video{args.video_flux}")
        
        try:
            input_shape = backend.input_shape
            if (
                len(input_shape) == 4
                and isinstance(input_shape[2], int)
                and isinstance(input_shape[3], int)
            ):
                target_hw = (input_shape[2], input_shape[3])
            else:
                imgsz = int(config.get("imgsz", 256))
                target_hw = (imgsz, imgsz)

            ort_session = getattr(backend, "session", None)
            names = load_class_names(config, ort_session)
            while True:
                t0 = time.perf_counter()
                ret,frame = cap.read()
                
                if not ret:
                    break

                # Inference
                blob, scale, pad = preprocess(frame, target_hw, norm_factor)
                raw_output = backend.infer(blob)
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

                # MQTT payload
                latency_ms = (time.perf_counter() - t0) * 1000.0
                fps = round(1000.0 / latency_ms, 1) if latency_ms > 0 else 0.0

                payload_dict = {
                    "class":names.get(detections[0][0], str(detections[0][0])) if detections else None,
                    "confidence": detections[0][1] if detections else None,
                    "latency_ms": round(latency_ms, 2),
                    "fps": fps
                }
                # MQTT publish
                mqtt_client.publish(topic, json.dumps(payload_dict), qos=1)
                
                annotated = draw_detections(frame, detections, names)
                cv2.putText(annotated, f"FPS: {fps:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                cv2.imshow("Trash detection", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"): 
                    break
        finally:
            cap.release()
            cv2.destroyAllWindows()
            backend.close()
            mqtt_client.loop_stop()
            mqtt_client.disconnect()



if __name__ == "__main__":
    main()
