import os
from pathlib import Path
from typing import Iterator, Tuple

import cv2
import numpy as np
import requests
from flask import Flask, Response, render_template_string
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array


ROOT = Path(__file__).resolve().parent
FACE_DETECTOR_DIR = ROOT / "face_detector"
PROTOTXT_PATH = FACE_DETECTOR_DIR / "deploy.prototxt"
CAFFEMODEL_PATH = FACE_DETECTOR_DIR / "res10_300x300_ssd_iter_140000.caffemodel"
MASK_MODEL_PATH = ROOT / "mask_detector.model"

CAFFEMODEL_URL = (
    "https://raw.githubusercontent.com/opencv/opencv_3rdparty/"
    "dnn_samples_face_detector_20170830/"
    "res10_300x300_ssd_iter_140000.caffemodel"
)

MIN_CONFIDENCE = float(os.environ.get("MIN_CONFIDENCE", "0.5"))
CAMERA_INDEX = int(os.environ.get("CAMERA_INDEX", "0"))


HTML = """
<!doctype html>
<html>
  <head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1" />
    <title>Face Mask Detection</title>
    <style>
      body { font-family: system-ui, -apple-system, Segoe UI, Roboto, Arial; margin: 24px; }
      .wrap { max-width: 980px; margin: 0 auto; }
      .card { border: 1px solid #e5e7eb; border-radius: 12px; padding: 16px; }
      .muted { color: #6b7280; }
      img { width: 100%; height: auto; border-radius: 12px; border: 1px solid #e5e7eb; }
      code { background: #f3f4f6; padding: 2px 6px; border-radius: 6px; }
    </style>
  </head>
  <body>
    <div class="wrap">
      <h2>Face Mask Detection (Browser)</h2>
      <p class="muted">
        This is a local app running on your PC. Close the terminal window to stop it.
      </p>
      <div class="card">
        <img src="/video_feed" alt="video feed" />
        <p class="muted">
          Tip: If you have multiple cameras, set <code>CAMERA_INDEX</code> (0, 1, 2...) before running.
        </p>
      </div>
    </div>
  </body>
</html>
"""


def _download_file(url: str, dest_path: Path) -> None:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        tmp = dest_path.with_suffix(dest_path.suffix + ".tmp")
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
        os.replace(tmp, dest_path)


def load_face_net() -> cv2.dnn_Net:
    if not PROTOTXT_PATH.exists():
        raise FileNotFoundError(f"Missing prototxt: {PROTOTXT_PATH}")
    if not CAFFEMODEL_PATH.exists():
        _download_file(CAFFEMODEL_URL, CAFFEMODEL_PATH)
    return cv2.dnn.readNetFromCaffe(str(PROTOTXT_PATH), str(CAFFEMODEL_PATH))


def detect_and_predict_mask(
    frame_bgr: np.ndarray, face_net: cv2.dnn_Net, mask_net
) -> Tuple[list[tuple[int, int, int, int]], np.ndarray]:
    (h, w) = frame_bgr.shape[:2]

    blob = cv2.dnn.blobFromImage(
        frame_bgr, scalefactor=1.0, size=(300, 300), mean=(104.0, 177.0, 123.0)
    )
    face_net.setInput(blob)
    detections = face_net.forward()

    faces = []
    locs: list[tuple[int, int, int, int]] = []

    for i in range(0, detections.shape[2]):
        confidence = float(detections[0, 0, i, 2])
        if confidence < MIN_CONFIDENCE:
            continue

        box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
        (startX, startY, endX, endY) = box.astype("int")
        startX, startY = max(0, startX), max(0, startY)
        endX, endY = min(w - 1, endX), min(h - 1, endY)

        face = frame_bgr[startY:endY, startX:endX]
        if face.size == 0:
            continue

        face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
        face = cv2.resize(face, (224, 224))
        face = img_to_array(face)
        face = preprocess_input(face)

        faces.append(face)
        locs.append((startX, startY, endX, endY))

    preds = np.empty((0, 2), dtype="float32")
    if faces:
        faces_np = np.array(faces, dtype="float32")
        preds = mask_net.predict(faces_np, batch_size=32, verbose=0)

    return locs, preds


app = Flask(__name__)

_face_net = None
_mask_net = None
_cap = None


def _ensure_models() -> None:
    global _face_net, _mask_net
    if _face_net is None:
        _face_net = load_face_net()
    if _mask_net is None:
        if not MASK_MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Missing trained model: {MASK_MODEL_PATH}\n"
                "Run: run_train.bat"
            )
        _mask_net = load_model(str(MASK_MODEL_PATH))


def _ensure_camera() -> None:
    global _cap
    if _cap is None:
        _cap = cv2.VideoCapture(CAMERA_INDEX)
        if not _cap.isOpened():
            raise RuntimeError(f"Could not open camera index {CAMERA_INDEX}")


def gen_frames() -> Iterator[bytes]:
    _ensure_models()
    _ensure_camera()

    assert _cap is not None
    while True:
        ok, frame = _cap.read()
        if not ok:
            break

        locs, preds = detect_and_predict_mask(frame, _face_net, _mask_net)
        for (box, pred) in zip(locs, preds):
            (startX, startY, endX, endY) = box
            (mask, withoutMask) = (float(pred[0]), float(pred[1]))
            label = "Mask" if mask > withoutMask else "No Mask"
            color = (0, 255, 0) if label == "Mask" else (0, 0, 255)
            text = f"{label}: {max(mask, withoutMask) * 100:.1f}%"

            cv2.putText(
                frame,
                text,
                (startX, max(0, startY - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2,
            )
            cv2.rectangle(frame, (startX, startY), (endX, endY), color, 2)

        ret, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if not ret:
            continue
        jpg = buffer.tobytes()
        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
        )


@app.get("/")
def index():
    return render_template_string(HTML)


@app.get("/video_feed")
def video_feed():
    return Response(gen_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")


if __name__ == "__main__":
    # Use 0.0.0.0 so it works on your LAN too; local browser uses localhost.
    app.run(host="0.0.0.0", port=5000, threaded=True)

