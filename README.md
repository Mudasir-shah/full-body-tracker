# Full-Body Tracker

A Python desktop app that tracks one person from a laptop webcam or video. It estimates 33 body landmarks, up to 478 face landmarks including the irises, and up to 21 landmarks per hand. The live camera overlay, rotatable 3D body skeleton, and close-up region inspector use blue for the person's left side, red for the right, and green for central regions. The tracking models run on the CPU.

## Run on Windows

1. Clone the repository or extract the source ZIP. Open the folder containing `Start-Windows.bat`.
2. Double-click **Start-Windows.bat**. Use 64-bit Python 3.11 or 3.12 with Tcl/Tk. The first run installs the Python package and downloads the model weights. Subsequent runs can use the cached models offline.
3. Click **Start camera**. Step back for full-body poses, then move closer to show the face, eyes, and fingers. **Finger detail** and **Part labels** are on by default.

**Open video** runs the same tracker on a local recording. Drag the 3D skeleton to rotate it. Select an eye, iris, finger, arm, leg, or another region in the dropdown above that panel. The inspector zooms in on the region and shows the tracked point count. **Face mesh** adds the dense facial mesh to the camera overlay. Raise both arms, hold a T-pose, or squat to try the pose labels.

If the camera fails to open, check **Settings → Privacy & security → Camera** and verify desktop-app access. Close other apps that might be using the camera, or select a different camera number in the toolbar.

## Record a demo

Start the camera and click **Record demo**. Choose a file in your Videos folder. The app saves the annotated camera view and whichever panel is selected alongside it as a 720p H.264 MP4. Click **Stop recording** to finish the file.

For a short demo, start with your head and feet in frame. Raise both arms or hold a T-pose, then move closer and slowly open and close one hand. Select **Left eye** for a close-up and use **Reset view** to return to the 3D skeleton. Attach the MP4 directly to your [LinkedIn post](https://www.linkedin.com/help/linkedin/answer/a7494039).

## Describe one frame with Qwen3-VL

Install and open [Ollama](https://ollama.com/download/windows) on the same computer and download the vision model once.

```powershell
ollama pull qwen3-vl:2b-instruct
```

Click **Describe frame** while a camera or video frame is displayed. The app sends that one image to Ollama on the local loopback address. The description window shows the regions reported by the tracker alongside the model's observation. Use `--ollama-port NUMBER` if Ollama is listening on a different local port.

## Develop locally

From the project folder in PowerShell, create an editable install.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe -m full_body_tracker
```

The package also provides the `full-body-tracker` command. Use `--video PATH` to open a video at launch, `--camera NUMBER` to select the starting device, or `--download-models` to prepare weights without opening the app. Pass `--model-dir PATH` to reuse downloaded weights from a different folder. Run `Start-Windows.bat --fast` to switch to the lighter body model on a slower laptop.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The tests use generated landmarks and frames. They run without a webcam or model downloads.

| Module | Responsibility |
| --- | --- |
| [`stream.py`](src/full_body_tracker/stream.py) | Read camera or video frames and keep the live frame queue short. |
| [`tracking.py`](src/full_body_tracker/tracking.py) | Estimate body landmarks, smooth motion, assess visibility and recognize poses. |
| [`hands.py`](src/full_body_tracker/hands.py) | Confirm hands in crops guided by a body wrist or a recent hand detection. |
| [`face.py`](src/full_body_tracker/face.py) | Estimate face landmarks, use close-ups guided by body keypoints, and check iris visibility. |
| [`parts.py`](src/full_body_tracker/parts.py) | Resolve named anatomical regions to their current landmarks. |
| [`views.py`](src/full_body_tracker/views.py) | Draw the camera overlay and project the estimated 3D body pose. |
| [`recording.py`](src/full_body_tracker/recording.py) | Compose the demo layout and encode it in a background thread. |
| [`vlm.py`](src/full_body_tracker/vlm.py) | Request a description of one image from local Ollama. |
| [`models.py`](src/full_body_tracker/models.py) | Download and check the SHA-256 digest of each model file. |

The 3D body skeleton is estimated from one camera and uses the hips as its origin. Face, iris, and detailed hand landmarks use image coordinates. The app suppresses iris markers when the eye is closed or too small in the image. Occlusion, dim light, and motion blur can reduce coverage.

## Publish the source

Create an empty GitHub repository named `full-body-tracker`. Choose **Public** if you want people who see your demo to browse the source. From the extracted project folder, run the following with Git for Windows and replace `YOUR-USERNAME`.

```powershell
git init -b main
git add .
git commit -m "Publish Full-Body Tracker"
git remote add origin https://github.com/YOUR-USERNAME/full-body-tracker.git
git push -u origin main
```

The ignore file covers the local environment, downloaded models, and common video formats. GitHub documents the setup and authentication steps for [pushing an existing project](https://docs.github.com/en/migrations/importing-source-code/using-the-command-line-to-import-source-code/adding-locally-hosted-code-to-github).

## Models and credits

- [MediaPipe Pose Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker) estimates body landmarks. Full is the default. Lite supports fast mode and helps recover hand crop locations in close-up frames.
- [MediaPipe Face Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker) estimates the face and iris landmarks.
- [MediaPipe Hand Landmarker Full](https://huggingface.co/litert-community/MediaPipe-HandLandmarker-Full) locates hands and their joints in the camera frame.
- [OpenCV Zoo hand pose model](https://huggingface.co/opencv/handpose_estimation_mediapipe) estimates landmarks in a wrist-guided crop.
- [One Euro Filter](https://gery.casiez.net/1euro/) reduces jitter while preserving responsiveness to faster motion.

The tracker downloads the pretrained weights separately under their upstream terms.
