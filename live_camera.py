import argparse
import time
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO

MODEL_PATH = Path(__file__).parent / "model" / "food_yolo26n.pt"
WINDOW_NAME = "Food detection - press Q to stop"
CAMERAS_TO_TRY = 5


def find_cameras():
    working = []
    for camera_index in range(CAMERAS_TO_TRY):
        camera = cv2.VideoCapture(camera_index, cv2.CAP_MSMF)
        ok, frame = camera.read() if camera.isOpened() else (False, None)
        camera.release()
        if ok:
            working.append((camera_index, frame.shape[1], frame.shape[0]))
    return working


def write_on_frame(frame, text):
    for color, thickness in [((0, 0, 0), 5), ((255, 255, 255), 2)]:
        cv2.putText(frame, text, (15, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, thickness, cv2.LINE_AA)


def run_live(model, device, camera_index, confidence):
    camera = cv2.VideoCapture(camera_index, cv2.CAP_MSMF)
    if not camera.isOpened():
        print(f"Camera {camera_index} does not open. Start this with --list to see which cameras work.")
        return

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    frames_shown = 0
    start = time.time()
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                print("The camera stopped sending pictures. Check that the phone is unlocked and still connected.")
                break

            model_start = time.time()
            result = model.predict(frame, conf=confidence, device=device, verbose=False)[0]
            model_milliseconds = (time.time() - model_start) * 1000

            shown = result.plot()
            write_on_frame(shown, f"{len(result.boxes)} food   model: {model_milliseconds:.0f} ms")
            cv2.imshow(WINDOW_NAME, shown)
            frames_shown += 1

            key = cv2.waitKey(1) & 0xFF
            window_closed = cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1
            if key in (ord("q"), ord("Q")) or window_closed:
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()

    seconds = time.time() - start
    print(f"Stopped. {frames_shown} frames in {seconds:.0f} seconds ({frames_shown / max(seconds, 0.001):.1f} per second).")


def main():
    parser = argparse.ArgumentParser(description="Live food detection with the phone camera.")
    parser.add_argument("--camera", type=int, default=0, help="camera number (default 0, see --list)")
    parser.add_argument("--confidence", type=float, default=0.25, help="show boxes with at least this confidence")
    parser.add_argument("--list", action="store_true", help="only show which cameras work")
    arguments = parser.parse_args()

    if arguments.list:
        working = find_cameras()
        if not working:
            print("No camera found. Turn on your phone as a connected camera in Windows Settings and unlock the phone.")
        for camera_index, width, height in working:
            print(f"Camera {camera_index} works ({width}x{height}). Start it with --camera {camera_index}")
        return

    device = 0 if torch.cuda.is_available() else "cpu"
    model = YOLO(MODEL_PATH)
    print(f"Model: {MODEL_PATH}")
    print(f"Running on: {torch.cuda.get_device_name(0) if device == 0 else 'the CPU'}")
    print(f"Camera {arguments.camera}, confidence {arguments.confidence}. Press Q in the window to stop.")
    run_live(model, device, arguments.camera, arguments.confidence)


if __name__ == "__main__":
    main()
