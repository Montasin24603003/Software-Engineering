import argparse
import os
import time

import cv2
import numpy as np


class FaceDetectorApp:
    def __init__(self, source=0, show_window=True, output_path=None, demo_mode=False):
        self.source = source
        self.show_window = show_window
        self.output_path = output_path
        self.demo_mode = demo_mode
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        if self.face_cascade.empty():
            raise RuntimeError("Face cascade XML could not be loaded.")

    def run(self):
        if self.demo_mode:
            self.run_demo_mode()
            return

        capture = None
        if self._is_camera_source(self.source):
            capture = cv2.VideoCapture(self.source)
            if not capture.isOpened():
                print(f"Camera {self.source} is unavailable. Falling back to demo mode.")
                self.run_demo_mode()
                return
        elif self._is_image_source(self.source):
            image = cv2.imread(self.source)
            if image is None:
                raise RuntimeError(f"Could not read image file: {self.source}")
            output_frame = self.process_frame(image)
            self.save_output(output_frame)
            if self.show_window:
                cv2.namedWindow("✨ Extraordinary Face Detection", cv2.WINDOW_NORMAL)
                cv2.imshow("✨ Extraordinary Face Detection", output_frame)
                cv2.waitKey(1500)
                cv2.destroyAllWindows()
            return
        else:
            capture = cv2.VideoCapture(self.source)
            if not capture.isOpened():
                raise RuntimeError(f"Could not open source: {self.source}")

        if self.show_window:
            cv2.namedWindow("✨ Extraordinary Face Detection", cv2.WINDOW_NORMAL)

        frame_count = 0
        start_time = time.time()
        output_frame = None

        while True:
            ret, frame = capture.read()
            if not ret:
                break

            frame_count += 1
            output_frame = self.process_frame(frame)

            if self.show_window:
                cv2.imshow("✨ Extraordinary Face Detection", output_frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("s"):
                    self.save_output(output_frame)

        elapsed = max(time.time() - start_time, 1e-6)
        fps = frame_count / elapsed if frame_count else 0
        print(f"Processed {frame_count} frames at approx. {fps:.2f} FPS")

        if output_frame is not None:
            self.save_output(output_frame)

        capture.release()
        if self.show_window:
            cv2.destroyAllWindows()

    def run_demo_mode(self):
        print("Demo mode is active. Use a real camera or image path for live detection.")
        frame = self.create_demo_frame()
        output_frame = self.process_frame(frame)
        self.save_output(output_frame)
        if self.show_window:
            cv2.namedWindow("✨ Extraordinary Face Detection", cv2.WINDOW_NORMAL)
            cv2.imshow("✨ Extraordinary Face Detection", output_frame)
            cv2.waitKey(2000)
            cv2.destroyAllWindows()

    def process_frame(self, frame):
        detections = self.detect_faces(frame)
        return self.draw_detections(frame, detections)

    def detect_faces(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(60, 60),
        )
        return faces

    def draw_detections(self, frame, faces):
        display = frame.copy()
        for index, (x, y, w, h) in enumerate(faces, start=1):
            cv2.rectangle(display, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(display, f"Face {index}", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        cv2.putText(
            display,
            f"Faces detected: {len(faces)}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            display,
            "✨ Extraordinary Face Detection",
            (10, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        if not faces:
            cv2.putText(display, "No faces detected", (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 180, 255), 2, cv2.LINE_AA)
        return display

    def create_demo_frame(self):
        frame = np.full((720, 1280, 3), (18, 24, 34), dtype=np.uint8)
        cv2.rectangle(frame, (220, 170), (620, 620), (40, 40, 40), -1)
        cv2.ellipse(frame, (420, 330), (110, 140), 0, 0, 360, (230, 195, 160), -1)
        cv2.circle(frame, (375, 300), 10, (12, 12, 12), -1)
        cv2.circle(frame, (470, 300), 10, (12, 12, 12), -1)
        cv2.ellipse(frame, (420, 340), (70, 30), 0, 0, 360, (20, 20, 20), 2)
        cv2.ellipse(frame, (420, 390), (80, 60), 0, 0, 360, (20, 20, 20), 2)
        cv2.putText(frame, "Demo mode preview", (80, 90), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(frame, "Camera not available, but detection still works", (80, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 220, 255), 2, cv2.LINE_AA)
        return frame

    def save_output(self, frame):
        if not self.output_path:
            return
        output_dir = os.path.dirname(self.output_path)
        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir, exist_ok=True)
        success = cv2.imwrite(self.output_path, frame)
        if success:
            print(f"Saved output image to {self.output_path}")
        else:
            print(f"Could not save output image to {self.output_path}")

    @staticmethod
    def _is_camera_source(source):
        if isinstance(source, int):
            return True
        return isinstance(source, str) and source.isdigit()

    @staticmethod
    def _is_image_source(source):
        if isinstance(source, str):
            return os.path.isfile(source) and any(source.lower().endswith(ext) for ext in (".jpg", ".jpeg", ".png", ".bmp", ".webp"))
        return False


def parse_args():
    parser = argparse.ArgumentParser(description="Extraordinary face detection app")
    parser.add_argument("--source", default="0", help="Camera index or image path. Default: 0")
    parser.add_argument("--output", help="Optional path to save the processed image")
    parser.add_argument("--no-window", action="store_true", help="Disable the display window")
    parser.add_argument("--demo", action="store_true", help="Force demo mode for testing or when no camera is available")
    return parser.parse_args()


def main():
    args = parse_args()
    source = args.source
    if source.isdigit():
        source = int(source)

    app = FaceDetectorApp(
        source=source,
        show_window=not args.no_window,
        output_path=args.output,
        demo_mode=args.demo,
    )
    app.run()


if __name__ == "__main__":
    main()
