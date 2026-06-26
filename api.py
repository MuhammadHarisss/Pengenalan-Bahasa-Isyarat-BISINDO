from flask import Flask, render_template, Response, jsonify
import cv2
import mediapipe as mp
import numpy as np
import joblib
import time
from collections import Counter
#api flask
app = Flask(__name__)

# =====================================================
# MODEL CONFIG
# =====================================================

MODELS = {
    "huruf": {
        "model": joblib.load("model_huruf1.pkl"),
        "scaler": joblib.load("scaler_huruf1.pkl"),
        "encoder": joblib.load("encoder_huruf1.pkl"),
        "threshold": 0.70,
        "use_scaler": True
    },

    "angka": {
        "model": joblib.load("model_angka.pkl"),
        "scaler": joblib.load("scaler_angka.pkl"),
        "encoder": joblib.load("encoder_angka.pkl"),
        "threshold": 0.70,
        "use_scaler": True
    },

    "kata": {
        "model": joblib.load("model_5kata.pkl"),
        "encoder": joblib.load("encoder_5kata.pkl"),
        "threshold": 0.50,
        "use_scaler": False
    }
}

# =====================================================
# GLOBAL STATE
# =====================================================

current_mode = "huruf"

latest_prediction = "-"
latest_confidence = 0
latest_hands = 0

fps = 0
pred_buffer = []

# =====================================================
# MEDIAPIPE
# =====================================================

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# =====================================================
# CAMERA
# =====================================================

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    raise RuntimeError("Webcam tidak dapat dibuka")

# =====================================================
# VIDEO STREAM
# =====================================================

def generate_frames():

    global latest_prediction
    global latest_confidence
    global latest_hands
    global fps
    global pred_buffer

    prev_time = time.time()

    while True:

        success, frame = camera.read()

        if not success:
            break

        frame = cv2.flip(frame, 1)

        current_time = time.time()

        fps = int(
            1 / max(current_time - prev_time, 0.001)
        )

        prev_time = current_time

        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )
        #extraksi landmark mediapipe
        result = hands.process(rgb)

        latest_hands = 0

        if result.multi_hand_landmarks:

            latest_hands = len(
                result.multi_hand_landmarks
            )

            # =====================================
            # DRAW ALL HANDS
            # =====================================

            for hand_landmarks in result.multi_hand_landmarks:

                mp_draw.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS
                )

            # =====================================
            # LEFT / RIGHT LABEL
            # =====================================

            if result.multi_handedness:

                for idx, handedness in enumerate(
                    result.multi_handedness
                ):

                    label = (
                        handedness
                        .classification[0]
                        .label
                    )

                    wrist = (
                        result
                        .multi_hand_landmarks[idx]
                        .landmark[0]
                    )

                    h, w, _ = frame.shape

                    x = int(wrist.x * w)
                    y = int(wrist.y * h)

                    cv2.putText(
                        frame,
                        label,
                        (x, y - 20),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 255, 255),
                        2
                    )

            # =====================================
            # PREDICT FIRST HAND
            # =====================================

            hand = result.multi_hand_landmarks[0]

            landmarks = []
            #extraksi fitur
            for lm in hand.landmark:

                landmarks.extend([
                    lm.x,
                    lm.y,
                    lm.z
                ])

            X = np.array(
                landmarks,
                dtype=np.float32
            ).reshape(1, -1)

            cfg = MODELS[current_mode]

            if cfg["use_scaler"]:
                X = cfg["scaler"].transform(X)

            probs = cfg["model"].predict_proba(X)[0]

            idx = np.argmax(probs)

            prediction = (
                cfg["encoder"]
                .inverse_transform([idx])[0]
            )

            confidence = float(
                probs[idx]
            )

            if confidence < cfg["threshold"]:
                prediction = "Tidak Dikenali"

            pred_buffer.append(
                prediction
            )

            if len(pred_buffer) > 10:
                pred_buffer.pop(0)

            stable_prediction = (
                Counter(pred_buffer)
                .most_common(1)[0][0]
            )

            latest_prediction = (
                stable_prediction
            )

            latest_confidence = (
                confidence
            )

        else:

            latest_prediction = "-"
            latest_confidence = 0
            latest_hands = 0

            pred_buffer.clear()

        # =====================================
        # MODERN OVERLAY
        # =====================================

        cv2.rectangle(
            frame,
            (10, 10),
            (500, 170),
            (15, 23, 42),
            -1
        )

        cv2.putText(
            frame,
            f"MODE : {current_mode.upper()}",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            f"PREDIKSI : {latest_prediction}",
            (20, 75),
            cv2.FONT_HERSHEY_DUPLEX,
            0.9,
            (56, 189, 248),
            2
        )

        cv2.putText(
            frame,
            f"CONFIDENCE : {latest_confidence*100:.1f}%",
            (20, 110),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (34, 197, 94),
            2
        )

        cv2.putText(
            frame,
            f"HANDS : {latest_hands}",
            (20, 145),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            f"FPS : {fps}",
            (220, 145),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        ret, buffer = cv2.imencode(
            ".jpg",
            frame
        )

        frame = buffer.tobytes()

        yield (
            b'--frame\r\n'
            b'Content-Type: image/jpeg\r\n\r\n'
            + frame +
            b'\r\n'
        )

# =====================================================
# ROUTES
# =====================================================

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/video_feed")
def video_feed():

    return Response(
        generate_frames(),
        mimetype=
        "multipart/x-mixed-replace; boundary=frame"
    )


@app.route("/set_mode/<mode>")
def set_mode(mode):

    global current_mode
    global latest_prediction
    global latest_confidence
    global pred_buffer

    if mode in MODELS:

        current_mode = mode

        latest_prediction = "-"
        latest_confidence = 0

        pred_buffer.clear()

    return jsonify({
        "mode": current_mode
    })


@app.route("/stats")
def stats():

    return jsonify({

        "prediction":
        str(latest_prediction),

        "confidence":
        round(
            latest_confidence * 100,
            1
        ),

        "hands":
        latest_hands,

        "mode":
        current_mode.upper(),

        "fps":
        fps
    })


# =====================================================
# MAIN
# =====================================================

if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=5000,
        debug=True,
        threaded=True
    )