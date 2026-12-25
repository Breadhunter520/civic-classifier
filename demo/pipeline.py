"""
Civic finder without PyTorch / Keras / Ultralytics — only numpy, OpenCV, Pillow and ONNX Runtime.
Same steps as civic_detect.py, but every step Ultralytics used to hide is written out here.
Tested against the original Ultralytics + Keras version: identical boxes and scores on 44 photos.

    from pipeline import check_photo
    size, cars, whole = check_photo(Image.open("street.jpg").convert("RGB"))

  1. letterbox   shrink the long side to 640 (keep the shape), grey padding only up to a multiple of 32
  2. YOLO        yolov8n.onnx -> one raw guess per grid spot (6,300 for a 640 x 480 photo),
                 each = 4 box numbers + 80 class scores
  3. cleanup     keep car / bus / truck >= 40%, then NMS (keep the surest box, delete boxes
                 overlapping it by more than 70%, repeat), so a pickup is not boxed as "car" and as "truck"
  4. crop        each car box without margin, cut out of the full-size photo, made 384 x 384 with grey bars (never stretched), like the training photos
  5. Civic       CIVIC_FILE = DINOv3 padded (web + real-life photos), last conv layers trained, 8-bit ONNX -> one score per car, 0 to 1
"""
import os
import subprocess
import sys
import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
VEHICLES = {2: "car", 5: "bus", 7: "truck"}   # COCO class numbers -> names
MIN_CONF, NMS_IOU, MIN_SIDE = 0.4, 0.7, 40      # same settings as civic_detect.py / Ultralytics defaults
CIVIC_FILE = os.environ.get("CIVIC_FILE", "civic_dinov3_padded_web_plus_real_life_8bit.onnx")
CIVIC_SIZE, YOLO_SIZE = 384, 640

MODEL_REPO = "Breadhunter/civic-fc-classifier"   # private Hugging Face model page


def _model_file(name):
    """Use a local copy if MODEL_DIR is set (testing on the laptop); otherwise download it from the
    private model page with the HF_TOKEN secret (on the server). The token is never in the code."""
    local = os.environ.get("MODEL_DIR")
    if local:
        return os.path.join(local, name)
    # downloaded by a second, short program: when it ends, its memory is free again (the free server has only 512 MB)
    get = "import os, sys; from huggingface_hub import hf_hub_download; print(hf_hub_download(sys.argv[1], sys.argv[2], token=os.environ.get('HF_TOKEN')))"
    done = subprocess.run([sys.executable, "-c", get, MODEL_REPO, name], check=True, stdout=subprocess.PIPE, text=True)
    return done.stdout.strip().splitlines()[-1]


_opts = ort.SessionOptions()
_opts.intra_op_num_threads = int(os.environ.get("ORT_THREADS", "1"))   # the free server has a fraction of one CPU
_opts.enable_cpu_mem_arena = _opts.enable_mem_pattern = os.environ.get("ORT_ARENA", "0") == "1"   # off: give memory back after every step instead of keeping spare memory (the free server has 512 MB)
_yolo = ort.InferenceSession(_model_file("yolov8n.onnx"), _opts, providers=["CPUExecutionProvider"])
_civic = ort.InferenceSession(_model_file(CIVIC_FILE), _opts, providers=["CPUExecutionProvider"])


def resize_bilinear(a, out_h, out_w):
    """Plain bilinear resize (half-pixel centres, no anti-aliasing) = what Keras/PyTorch and OpenCV do.
    Pillow's resize smooths extra when shrinking, which would change the scores slightly."""
    h, w = a.shape[:2]
    ys = np.clip((np.arange(out_h) + 0.5) * h / out_h - 0.5, 0, h - 1)
    xs = np.clip((np.arange(out_w) + 0.5) * w / out_w - 0.5, 0, w - 1)
    y0, x0 = np.floor(ys).astype(int), np.floor(xs).astype(int)
    y1, x1 = np.minimum(y0 + 1, h - 1), np.minimum(x0 + 1, w - 1)
    wy, wx = (ys - y0)[:, None, None], (xs - x0)[None, :, None]
    top = a[y0][:, x0] * (1 - wx) + a[y0][:, x1] * wx
    bot = a[y1][:, x0] * (1 - wx) + a[y1][:, x1] * wx
    return (top * (1 - wy) + bot * wy).astype(np.float32)


def pad_384(a):
    """Shrink or enlarge until the longest side is 384 (the shape stays the same), then grey bars (127) around it.
    The same steps as tf.image.resize_with_pad, which made the training photos."""
    h, w = a.shape[:2]
    r = max(h, w) / CIVIC_SIZE
    nh, nw = max(1, int(h / r)), max(1, int(w / r))
    top, left = max(0, int((CIVIC_SIZE - h / r) / 2)), max(0, int((CIVIC_SIZE - w / r) / 2))
    out = np.full((CIVIC_SIZE, CIVIC_SIZE, 3), 127, dtype=np.float32)
    out[top:top + nh, left:left + nw] = resize_bilinear(a, nh, nw)
    return out


def ready(img):
    """Any photo or cut-out car (Pillow picture or numbers) -> 384 x 384 with grey bars, ready for the Civic model."""
    return pad_384(img if isinstance(img, np.ndarray) else np.asarray(img.convert("RGB")))[None]


def civic_score(x):
    """A photo or cut-out car (or one that went through ready() already) -> the Civic score 0..1."""
    x = x if isinstance(x, np.ndarray) and x.ndim == 4 else ready(x)
    return float(_civic.run(None, {_civic.get_inputs()[0].name: x})[0][0][0])


def letterbox(a):
    """Copy of Ultralytics' LetterBox(auto=True): shrink the long side to 640 keeping the shape, then pad
    with grey (114) only up to the next multiple of 32 (e.g. 640 x 480, not a full 640 x 640 square)."""
    h, w = a.shape[:2]
    r = min(YOLO_SIZE / h, YOLO_SIZE / w)
    nh, nw = round(h * r), round(w * r)
    dh, dw = ((YOLO_SIZE - nh) % 32) / 2, ((YOLO_SIZE - nw) % 32) / 2
    top, bottom = round(dh - 0.1), round(dh + 0.1)
    left, right = round(dw - 0.1), round(dw + 0.1)
    small = a if (nh, nw) == (h, w) else cv2.resize(a, (nw, nh), interpolation=cv2.INTER_LINEAR)  # exactly like Ultralytics
    out = np.full((nh + top + bottom, nw + left + right, 3), 114, dtype=np.float32)
    out[top:top + nh, left:left + nw] = small
    return out, r, left, top


def iou(box, boxes):
    """Overlap between one box and many boxes: shared area / combined area (0 = apart, 1 = identical)."""
    ix = np.clip(np.minimum(box[2], boxes[:, 2]) - np.maximum(box[0], boxes[:, 0]), 0, None)
    iy = np.clip(np.minimum(box[3], boxes[:, 3]) - np.maximum(box[1], boxes[:, 1]), 0, None)
    inter = ix * iy
    area = lambda b: (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
    return inter / (area(box) + area(boxes) - inter)


def nms(boxes, scores):
    """Keep the surest box, delete every box overlapping it by more than NMS_IOU, repeat."""
    order, keep = np.argsort(-scores), []
    while len(order):
        best, rest = order[0], order[1:]
        keep.append(best)
        order = rest[iou(boxes[best], boxes[rest]) <= NMS_IOU]
    return keep


def detect_vehicles(a):
    """YOLO + cleanup -> list of (box in original-photo pixels, class name, confidence). a = the photo as numbers."""
    lb, r, left, top = letterbox(a)
    x = (lb / 255.0).transpose(2, 0, 1)[None]                       # 1 x 3 x 640 x 640, values 0..1
    raw = _yolo.run(None, {_yolo.get_inputs()[0].name: x})[0][0]   # 84 x 8400
    cx, cy, bw, bh = raw[:4]
    cls_scores = raw[4:]                                             # 80 x 8400
    cls = cls_scores.argmax(0)
    conf = cls_scores.max(0)
    ok = np.isin(cls, list(VEHICLES)) & (conf >= MIN_CONF)           # cleanup step 1: drop unsure / non-vehicles
    boxes = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1)[ok]
    conf, cls = conf[ok], cls[ok]
    keep = nms(boxes, conf) if len(boxes) else []                    # cleanup step 2: NMS over all vehicles together, surest first
    H, W = a.shape[:2]
    out = []
    for k in keep:                                                   # undo the letterbox: back to photo pixels
        x0, y0, x1, y1 = boxes[k]
        x0, x1 = np.clip([(x0 - left) / r, (x1 - left) / r], 0, W)
        y0, y1 = np.clip([(y0 - top) / r, (y1 - top) / r], 0, H)
        out.append(((float(x0), float(y0), float(x1), float(y1)), VEHICLES[int(cls[k])], float(conf[k])))
    return out


def cut_out_cars(img):
    """The same steps as in the practice exam: YOLO looks at the full-size photo, and every vehicle that is big enough is cut
    out of it without margin (whole pixels). Returns the cars, their 384 x 384 pictures and the 384 x 384 picture of the whole photo."""
    a = np.asarray(img if img.mode == "RGB" else img.convert("RGB"))
    del img
    cars, pictures = [], []
    for box, name, conf in detect_vehicles(a):
        x0, y0, x1, y1 = (round(v) for v in box)
        if min(x1 - x0, y1 - y0) < MIN_SIDE:
            continue
        cars.append({"box": (x0, y0, x1, y1), "yolo": name, "yolo_conf": conf})
        pictures.append(ready(a[y0:y1, x0:x1]))
    return cars, pictures, ready(a)


def check_photo(img, tell=lambda car, cars: None):
    """All cars with their Civic score, and the score of the whole photo (None when there is no car).
    The big photo is let go before the Civic model starts, to stay far below 512 MB.
    tell(3, 8) is called before car 3 of 8 is checked, so the page can show how far it is; tell(0, 8) = now the whole photo."""
    size, box = img.size, [img]
    del img
    cars, pictures, whole = cut_out_cars(box.pop())
    for n, (c, x) in enumerate(zip(cars, pictures), 1):
        tell(n, len(cars))
        c["civic"] = civic_score(x)
    if cars:
        tell(0, len(cars))
    return size, cars, civic_score(whole) if cars else None
