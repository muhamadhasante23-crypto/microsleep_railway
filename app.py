from flask import Flask, request, jsonify
import cv2
import numpy as np
import mediapipe as mp
import math
import os

app = Flask(__name__)

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]
EAR_THRESHOLD = 0.25


def jarak(p1, p2):
    return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)


def hitung_ear(points):
    p1, p2, p3, p4, p5, p6 = points

    v1 = jarak(p2, p6)
    v2 = jarak(p3, p5)
    h = jarak(p1, p4)

    if h == 0:
        return 0

    return (v1 + v2) / (2.0 * h)


@app.route("/", methods=["GET"])
def home():
    return "Server EAR Railway aktif"


@app.route("/detect", methods=["POST"])
def detect():
    if "image" not in request.files:
        return jsonify({
            "status": "ERROR",
            "ear": 0,
            "mata": "NO_IMAGE",
            "bahaya": False
        })

    image_bytes = request.files["image"].read()
    np_array = np.frombuffer(image_bytes, np.uint8)
    frame = cv2.imdecode(np_array, cv2.IMREAD_COLOR)

    if frame is None:
        return jsonify({
            "status": "ERROR",
            "ear": 0,
            "mata": "IMAGE_ERROR",
            "bahaya": False
        })

    tinggi, lebar, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    result = face_mesh.process(rgb)

    if not result.multi_face_landmarks:
        return jsonify({
            "status": "WAJAH TIDAK ADA",
            "ear": 0,
            "mata": "UNKNOWN",
            "bahaya": False
        })

    landmarks = result.multi_face_landmarks[0]

    titik_mata_kiri = []
    titik_mata_kanan = []

    for idx in LEFT_EYE:
        lm = landmarks.landmark[idx]
        titik_mata_kiri.append((int(lm.x * lebar), int(lm.y * tinggi)))

    for idx in RIGHT_EYE:
        lm = landmarks.landmark[idx]
        titik_mata_kanan.append((int(lm.x * lebar), int(lm.y * tinggi)))

    ear_kiri = hitung_ear(titik_mata_kiri)
    ear_kanan = hitung_ear(titik_mata_kanan)
    ear = (ear_kiri + ear_kanan) / 2.0

    if ear < EAR_THRESHOLD:
        mata = "MEREM"
        status = "BAHAYA"
        bahaya = True
    else:
        mata = "TERBUKA"
        status = "AMAN"
        bahaya = False

    return jsonify({
        "status": status,
        "ear": round(ear, 3),
        "mata": mata,
        "bahaya": bahaya
    })


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)