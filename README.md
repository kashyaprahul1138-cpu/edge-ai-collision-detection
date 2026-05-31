# Edge AI Collision Detection Prototype

> **GitHub Description**: A research-oriented Edge AI prototype for automotive collision prediction. Combines camera-based object detection (YOLO/TFLite) with geometric distance estimation and Time-to-Collision (TTC) modeling to predict rear-end and pedestrian crashes.
> 
> **GitHub Tags**: `edge-ai` `computer-vision` `collision-avoidance` `object-detection` `opencv` `onnx-runtime` `time-to-collision` `embedded-vision` `python`

---

## 🔬 Project Abstract & Objectives

This project presents a lightweight, camera-only **Forward Collision Warning (FCW)** prototype designed to run on low-power edge computers (e.g., Raspberry Pi, BeagleBone, or vehicle telematics units). 

By using monocular vision, the system avoids expensive LiDAR or radar hardware. It extracts semantic bounding boxes, estimates distance using pinhole camera geometry, tracks targets via historical centroid displacement, and calculates real-time **Time-To-Collision (TTC)** to determine safety thresholds.

---

## 🛠️ System Design

The system runs a pipelined execution model processing incoming video frames sequentially:

```
 +------------------+      +-------------------------+      +-------------------------+
 |   Video Frame    | ---> |   Image Preprocessing   | ---> |  Model Inference Engine |
 |  Monocular Input |      | (Bilateral Filter / Res)|      |   (YOLOv8-Nano / ONNX)  |
 +------------------+      +-------------------------+      +------------+------------+
                                                                         |
                                                                         v
                                                            +-------------------------+
                                                            |  Bounding Box Extraction|
                                                            |  (Class, Confidence)    |
                                                            +------------+------------+
                                                                         |
                                                                         v
 +------------------+      +-------------------------+      +-------------------------+
 |   HUD / CAN-Bus  | <--- |   Collision Alert Logic | <--- |   Geometric Distance    |
 |    Safety Alert  |      |   (TTC Decision Loop)   |      |       Estimation        |
 +------------------+      +-------------------------+      +-------------------------+
```

---

## 🧠 AI Workflow & Object Detection

The visual detection pipeline leverages a **quantized YOLOv8-Nano** network running inside ONNX Runtime. The neural net detects key automotive target classes: `Vehicle`, `Pedestrian`, `Bicycle`, and `Motorcycle`.

### 1. Geometric Distance Estimation
Without active depth sensors, VYOMA utilizes the **pinhole camera model** to estimate distance ($d$) based on the known vertical height ($H$) of target classes:

$$d = \frac{f \cdot H_{real}}{h_{pixel}}$$

Where:
* $d$: Estimated distance to the target in meters.
* $f$: Focal length of the camera lens (calibrated in pixels):
  $$f = \frac{\text{pixel\_height} \times d_{\text{calibration}}}{H_{\text{real}}}$$
* $H_{real}$: Standard average physical height of the object class (e.g., $1.5\text{m}$ for average passenger cars, $1.7\text{m}$ for pedestrians).
* $h_{pixel}$: Pixel height of the detected bounding box in the image frame.

---

## 🔄 Risk Assessment Logic (Time-to-Collision)

To prevent false alarms from stationary roadside obstacles, the system calculates **relative velocity ($v_{rel}$)** and **TTC**.

```mermaid
graph TD
    A[Frame N-1: Target Distance d_prev] --> C[Calculate Delta Distance: d_prev - d_curr]
    B[Frame N: Target Distance d_curr] --> C
    C --> D[Compute Relative Velocity: v_rel = delta_d / delta_t]
    D --> E{Is v_rel > 0? Target Closing In}
    E -- No --> F[State: Stable / Opening Gap - Safe]
    E -- Yes --> G[Calculate Time-To-Collision: TTC = d_curr / v_rel]
    G --> H{Is TTC <= 1.5 seconds?}
    H -- Yes --> I[STATE: CRITICAL ALERT - Dispatch CAN Brake Signal]
    H -- No --> J[STATE: WARNING - Dispatch Driver HUD Warning]
```

### Mathematical Derivation of TTC:
1. **Delta Distance ($\Delta d$)**: The distance change of a tracked object between sequential frames:
   $$\Delta d = d_{k-1} - d_k$$
2. **Relative Velocity ($v_{\text{rel}}$)**: The rate at which the gap is closing:
   $$v_{\text{rel}} = \frac{\Delta d}{\Delta t}$$
   Where $\Delta t$ is the frame delta time (e.g., $0.033\text{ seconds}$ at $30\text{ FPS}$).
3. **Time-To-Collision (TTC)**: The estimated time remaining before contact, assuming velocities remain constant:
   $$TTC = \frac{d_k}{v_{\text{rel}}}$$

---

## 📂 Code Layout

```
edge-ai-collision-detection/
├── src/
│   ├── collision_detector.py      # Core inference and math evaluation engine
│   └── tracker.py                 # Multi-object centroid tracker
├── models/
│   └── yolov8n.onnx               # YOLOv8-Nano ONNX graph
├── test/
│   └── test_video.mp4             # Mock calibration video file
├── docs/
│   └── mathematics.md             # In-depth breakdown of projection matrices
├── requirements.txt               # Dependencies (onnxruntime, opencv-python)
└── README.md                      # Project documentation
```

---

## 🔮 Future Expansion Roadmap

* **Monocular Depth Estimation Networks**: Replacing geometric box math with lightweight neural networks (e.g., FastDepth) to output continuous pixel depth maps.
* **FP16 TensorRT Integration**: Porting the Python execution layer to C++ leveraging TensorRT to utilize Jetson Nano GPU FP16 CUDA cores.
* **Optical Flow Tracking**: Fusing sparse optical flow vector tracking with bounding boxes to maintain target tracking during momentary object occlusions.
