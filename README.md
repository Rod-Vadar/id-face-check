# ID Face Check

A Python desktop prototype exploring how face similarity could assist a person manually comparing someone with an ID photograph. The operator captures a camera image of the person and another of the ID photo; the app detects and aligns each face and displays their cosine similarity score.

**This is a demonstration, not an identity verification or access-control system.** The score is not a probability, no match threshold is applied, and accuracy has not been validated. The prototype does not authenticate documents or detect presentation attacks. It must not be relied on for airport access or other security decisions.

## Features

- Live camera preview with separate person and ID capture steps
- Face detection, alignment and comparison using OpenCV's YuNet and SFace models
- A numerical similarity score for the operator to review
- Reset, camera error feedback and rejection of frames with zero or multiple detected faces

## Related browser implementation

[Face Check Web](https://github.com/Rod-Vadar/face-check-web) extends the same prototype concept to the browser using JavaScript, ONNX Runtime Web and WebAssembly. [Try the browser demo](https://face-check-demo.husheddepot34.chatgpt.site).

The desktop and browser projects illustrate two approaches to local computer-vision inference; neither is a validated identity or access-control product.

## Requirements

- Python 3.14, with Tkinter (tested on Windows)
- A camera and desktop environment
- OpenCV and Pillow, installed below

Other Python and operating-system versions may work but have not been verified.

## Setup

In PowerShell, from the project directory:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
```

The two model files are included beside `face_check.py`:

1. [face_detection_yunet_2026may.onnx](https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2026may.onnx) — [model information and licence](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet).
2. [face_recognition_sface_2021dec.onnx](https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx) — [model information and licence](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface).

The models come from the OpenCV Zoo. YuNet is distributed under the [MIT licence](model-licenses/yunet-MIT.txt), and SFace under the [Apache 2.0 licence](model-licenses/sface-Apache-2.0.txt). For the YuNet 2026 model, OpenCV Zoo documents the OpenCV 5 ONNX Runtime engine configuration. If inference fails, follow the upstream model instructions for your platform.

Run the application:

```powershell
.\.venv\Scripts\python face_check.py
```

## Using the prototype

1. Turn the camera on and capture one clearly visible face.
2. Hold an ID photo in front of the camera, ensuring only its face is visible to the detector, and capture it.
3. Select **Compare** to see the cosine similarity. Select **Reset** to start again.

Lighting, image quality, positioning, and the models themselves can affect results. A failed or high score alone cannot establish identity.

## Privacy

The script processes frames locally; it does not explicitly save or transmit them. Camera frames and face features are held in process memory during use, and clearing references is not secure erasure. The camera remains active until switched off or the window closes. Do not use real IDs or other people's images without appropriate permission.

## Tests

```powershell
.\.venv\Scripts\python -m unittest discover -s tests -v
```

The unit tests cover detection and camera failure handling with simulated inputs; they do not measure recognition accuracy or replace a camera and ID-photo test.
