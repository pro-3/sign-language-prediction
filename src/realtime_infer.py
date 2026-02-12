from __future__ import annotations

import argparse
from collections import deque

import cv2
import joblib
import mediapipe as mp
import numpy as np
import pyttsx3

from utils import hand_landmarks_to_feature_vector


mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run real-time sign-language inference")
    parser.add_argument("--model", required=True, help="Path to trained model (.joblib)")
    parser.add_argument("--speak", action="store_true", help="Enable text-to-speech output")
    parser.add_argument("--window", type=int, default=7, help="Smoothing window size")
    return parser.parse_args()


def majority_vote(buffer: deque[str]) -> str:
    if not buffer:
        return ""
    vals, counts = np.unique(np.array(buffer), return_counts=True)
    return vals[np.argmax(counts)]


def main() -> None:
    args = parse_args()
    model = joblib.load(args.model)

    tts = pyttsx3.init() if args.speak else None
    last_spoken = ""
    pred_buffer: deque[str] = deque(maxlen=args.window)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam")

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as hands:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = hands.process(rgb)

            label = "No hand detected"
            if result.multi_hand_landmarks:
                hand_lm = result.multi_hand_landmarks[0]
                mp_draw.draw_landmarks(frame, hand_lm, mp_hands.HAND_CONNECTIONS)

                feat = hand_landmarks_to_feature_vector(hand_lm)
                if feat is not None:
                    pred = model.predict(feat.reshape(1, -1))[0]
                    pred_buffer.append(str(pred))
                    label = majority_vote(pred_buffer)

                    if tts is not None and label and label != last_spoken:
                        tts.say(label)
                        tts.runAndWait()
                        last_spoken = label

            cv2.putText(
                frame,
                f"Prediction: {label}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

            cv2.imshow("Sign Language Inference", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
