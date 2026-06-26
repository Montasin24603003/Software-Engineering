# Extraordinary Face Detection App

This workspace contains a polished Python face-detection application built with OpenCV.

## Features
- Detects faces in live camera feed or image files
- Draws clear rectangles and labels on detected faces
- Supports a built-in demo mode when no camera is available
- Saves the processed frame to an image file when requested

## Setup
```bash
cd /workspaces/Software-Engineering
python3 -m pip install -r requirements.txt
```

If OpenCV complains about missing graphics shared libraries in this container, install:
```bash
sudo apt-get update && sudo apt-get install -y libgl1 libglib2.0-0
```

## Run
```bash
python3 app.py --source 0
```

For a demo without a camera:
```bash
python3 app.py --demo --output demo_output.jpg --no-window
```

Press q to quit the live camera view and s to save a snapshot.