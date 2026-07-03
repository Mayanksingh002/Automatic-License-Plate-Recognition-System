import streamlit as st
import cv2
import numpy as np
import tempfile
import pandas as pd
import re
import torch
import easyocr
from collections import Counter
from huggingface_hub import hf_hub_download

# ---------------------------
# Fix old YOLOv5 + new PyTorch
# ---------------------------
_original_load = torch.load


def patched_load(*args, **kwargs):
    kwargs["weights_only"] = False
    return _original_load(*args, **kwargs)


torch.load = patched_load

import yolov5

# ---------------------------
# Page Config
# ---------------------------
st.set_page_config(
    page_title="License Plate Detection & OCR",
    layout="wide"
)

st.title("🚗 License Plate Detection and OCR System")
CONF_THRESHOLD = 0.25
FRAME_SKIP = 2

# ---------------------------
# Load Models
# ---------------------------
# ---------------------------
# Load Models
# ---------------------------

@st.cache_resource
def load_detector():
    model_path = hf_hub_download(
        repo_id="keremberke/yolov5m-license-plate",
        filename="best.pt"
    )
    return yolov5.load(model_path)


@st.cache_resource
def load_easyocr():
    return easyocr.Reader(
        ['en'],
        gpu=torch.cuda.is_available()
    )


detector = load_detector()
reader = load_easyocr()


# ---------------------------
# OCR Function
# ---------------------------
def read_plate(plate_img):
    try:
        if plate_img.size == 0:
            return ""

        gray = cv2.cvtColor(
            plate_img,
            cv2.COLOR_BGR2GRAY
        )

        gray = cv2.resize(
            gray,
            None,
            fx=6,
            fy=6,
            interpolation=cv2.INTER_CUBIC
        )

        gray = cv2.bilateralFilter(
            gray,
            11,
            17,
            17
        )

        _, gray = cv2.threshold(
            gray,
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

        result = reader.readtext(
            gray,
            detail=0,
            paragraph=False,
            allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
            )

        if len(result) == 0:
            if len(result) == 0:
                inv = cv2.bitwise_not(gray)
                result = reader.readtext(
                    inv,
                    detail=0,
                    paragraph=False,
                    allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
                    )
            return ""

        text = "".join(result)

        text = re.sub(
            r'[^A-Z0-9]',
            '',
            text.upper()
        )

        return text

    except Exception:
        return ""


# ---------------------------
# Upload
# ---------------------------
uploaded = st.file_uploader(
    "Upload an Image or Video",
    type=["jpg", "jpeg", "png", "mp4", "avi", "mov"],
    accept_multiple_files=False
)

if uploaded is not None:

    # ===========================
    # IMAGE
    # ===========================
    if uploaded.type.startswith("image"):

        file_bytes = np.asarray(
            bytearray(uploaded.read()),
            dtype=np.uint8
        )

        frame = cv2.imdecode(
            file_bytes,
            cv2.IMREAD_COLOR
        )

        if frame is None:
            st.error("Could not read image.")
            st.stop()

        results = detector(
            frame,
            size=1280
            )

        df = results.pandas().xyxy[0]
        df = df[df["confidence"] >= CONF_THRESHOLD]

        plates = set()

        for _, row in df.iterrows():

            x1 = int(row["xmin"])
            y1 = int(row["ymin"])
            x2 = int(row["xmax"])
            y2 = int(row["ymax"])

            crop = frame[y1:y2, x1:x2]
            
            h, w = crop.shape[:2]
            if h < 10 or w < 25:
                 continue
            
            crop = cv2.resize(
                 crop,
                 None,
                 fx=3,
                 fy=3,
                 interpolation=cv2.INTER_CUBIC
                 )
            plate_text = read_plate(crop)

            if plate_text:
                plates.add(plate_text)

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                plate_text,
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

        st.image(
            cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            ),
            use_container_width=True
        )

        st.subheader("Detected Plates")

        if plates:
            st.success(
                ", ".join(sorted(plates))
            )
            df_csv = pd.DataFrame(
                {"Plate": sorted(list(plates))}
                )
            st.download_button(
                "Download CSV",
                df_csv.to_csv(index=False),
                "plates.csv",
                "text/csv"
                )
        else:
            st.warning(
                "No valid plate found."
            )

    # ===========================
    # VIDEO
    # ===========================
    else:

        with open(
            "temp_video.mp4",
            "wb"
        ) as f:
            f.write(
                uploaded.getbuffer()
            )

        cap = cv2.VideoCapture(
            "temp_video.mp4"
        )

        total_frames = int(
            cap.get(
                cv2.CAP_PROP_FRAME_COUNT
            )
        )

        if total_frames < 1:
            st.warning(
                "Could not read video."
            )
            st.stop()

        selected_frame = st.slider(
            "Select Frame",
            0,
            total_frames - 1,
            0
        )

        cap.set(
            cv2.CAP_PROP_POS_FRAMES,
            selected_frame
        )

        ret, frame = cap.read()

        if ret:

            st.image(
                cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                ),
                caption=f"Frame {selected_frame}",
                use_container_width=True
            )

            if st.button(
                "Detect Number Plates"
            ):
                plate_counter = Counter()

                results = detector(
                    frame,
                    size=1280
                    )

                df = results.pandas().xyxy[0]
                df = df[
                    df["confidence"]
                    >= CONF_THRESHOLD
                ]

                plates = set()

                for _, row in df.iterrows():

                    x1 = int(
                        row["xmin"]
                    )
                    y1 = int(
                        row["ymin"]
                    )
                    x2 = int(
                        row["xmax"]
                    )
                    y2 = int(
                        row["ymax"]
                    )

                    crop = frame[y1:y2,x1:x2]
                    
                    h, w = crop.shape[:2]
                    
                    if h < 10 or w < 25:
                         continue
                    
                    crop = cv2.resize(
                         crop,
                         None,
                         fx=4,
                         fy=4,
                         interpolation=cv2.INTER_CUBIC
                         )
                    plate_text = read_plate(crop)

                    if plate_text:
                        plates.add(plate_text)

                    cv2.rectangle(
                        frame,
                        (x1, y1),
                        (x2, y2),
                        (0, 255, 0),
                        2
                    )

                    cv2.putText(
                        frame,
                        plate_text,
                        (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 255, 0),
                        2
                    )

                st.image(
                    cv2.cvtColor(
                        frame,
                        cv2.COLOR_BGR2RGB
                    ),
                    use_container_width=True
                )

                if plates:
                    st.success(
                        ", ".join(
                            sorted(
                                plates
                            )
                        )
                    )
                    df_csv = pd.DataFrame(
                         {"Plate": sorted(list(plates))}
                         )
                    
                    st.download_button(
                        "Download CSV",
                        df_csv.to_csv(index=False),
                        "plates.csv",
                        "text/csv"
                        )
                else:
                    st.warning(
                        "No valid plate detected."
                    )

        cap.release()