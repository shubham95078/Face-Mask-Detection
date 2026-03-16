import os
from pathlib import Path
from typing import List, Tuple

import av
import cv2
import numpy as np
import requests
import streamlit as st
from streamlit_webrtc import VideoProcessorBase, WebRtcMode, webrtc_streamer
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array


ROOT = Path(__file__).resolve().parent
FACE_DETECTOR_DIR = ROOT / "face_detector"
PROTOTXT_PATH = FACE_DETECTOR_DIR / "deploy.prototxt"
CAFFEMODEL_PATH = FACE_DETECTOR_DIR / "res10_300x300_ssd_iter_140000.caffemodel"


CAFFEMODEL_URL = (
    "https://raw.githubusercontent.com/opencv/opencv_3rdparty/"
    "dnn_samples_face_detector_20170830/"
    "res10_300x300_ssd_iter_140000.caffemodel"
)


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


@st.cache_resource
def load_face_net() -> cv2.dnn_Net:
    if not PROTOTXT_PATH.exists():
        raise FileNotFoundError(f"Missing prototxt: {PROTOTXT_PATH}")
    if not CAFFEMODEL_PATH.exists():
        _download_file(CAFFEMODEL_URL, CAFFEMODEL_PATH)
    return cv2.dnn.readNetFromCaffe(str(PROTOTXT_PATH), str(CAFFEMODEL_PATH))


@st.cache_resource
def load_mask_net(model_path: str):
    return load_model(model_path)


def detect_and_predict_mask(
    frame_bgr: np.ndarray, face_net: cv2.dnn_Net, mask_net
) -> Tuple[List[Tuple[int, int, int, int]], np.ndarray]:
    (h, w) = frame_bgr.shape[:2]

    blob = cv2.dnn.blobFromImage(
        frame_bgr, scalefactor=1.0, size=(300, 300), mean=(104.0, 177.0, 123.0)
    )
    face_net.setInput(blob)
    detections = face_net.forward()

    faces = []
    locs: List[Tuple[int, int, int, int]] = []

    for i in range(0, detections.shape[2]):
        confidence = float(detections[0, 0, i, 2])
        if confidence < 0.5:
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


class MaskVideoProcessor(VideoProcessorBase):
    def __init__(self) -> None:
        self.face_net = None
        self.mask_net = None
        self.enabled = True
        self.model_path = None

    def set_model(self, model_path: str) -> None:
        self.model_path = model_path
        self.mask_net = load_mask_net(model_path)

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        img = frame.to_ndarray(format="bgr24")

        if not self.enabled or self.model_path is None:
            return av.VideoFrame.from_ndarray(img, format="bgr24")

        if self.face_net is None:
            self.face_net = load_face_net()
        if self.mask_net is None:
            self.mask_net = load_mask_net(self.model_path)

        locs, preds = detect_and_predict_mask(img, self.face_net, self.mask_net)

        for (box, pred) in zip(locs, preds):
            (startX, startY, endX, endY) = box
            (mask, withoutMask) = (float(pred[0]), float(pred[1]))
            label = "Mask" if mask > withoutMask else "No Mask"
            color = (0, 255, 0) if label == "Mask" else (0, 0, 255)
            text = f"{label}: {max(mask, withoutMask) * 100:.1f}%"

            cv2.putText(
                img, text, (startX, max(0, startY - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2
            )
            cv2.rectangle(img, (startX, startY), (endX, endY), color, 2)

        return av.VideoFrame.from_ndarray(img, format="bgr24")


def main() -> None:
    st.set_page_config(page_title="Face Mask Detection (Browser)", layout="wide")
    st.title("Face Mask Detection (Browser)")

    st.markdown(
        "- This uses your webcam in the browser and runs detection on each frame.\n"
        "- You **must** provide a trained `mask_detector.model` (Keras H5). "
        "If you don’t have one yet, run `python train_mask_detector.py` first.\n"
        "- The face-detector weights will be downloaded automatically on first run."
    )

    with st.sidebar:
        st.header("Model")
        default_model = str((ROOT / "mask_detector.model").resolve())
        model_path = st.text_input("Path to `mask_detector.model`", value=default_model)
        enable = st.toggle("Enable detection", value=True)

        if model_path and not Path(model_path).exists():
            st.error(f"Model not found: {model_path}")

    webrtc_ctx = webrtc_streamer(
        key="mask-detect",
        mode=WebRtcMode.SENDRECV,
        media_stream_constraints={"video": True, "audio": False},
        video_processor_factory=MaskVideoProcessor,
        async_processing=True,
    )

    if webrtc_ctx.video_processor:
        webrtc_ctx.video_processor.enabled = enable
        if model_path and Path(model_path).exists():
            try:
                webrtc_ctx.video_processor.set_model(model_path)
            except Exception as e:
                st.error(f"Failed to load model: {e}")


if __name__ == "__main__":
    main()

