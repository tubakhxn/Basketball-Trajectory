## Dev/Creator

tubakhxn

## Project: Real-Time Basketball Trajectory Prediction System

This project is a real-time basketball trajectory prediction system that uses computer vision and deep learning to detect a basketball in video footage, track its movement, and predict its future trajectory. It leverages YOLOv8 for ball detection and MediaPipe for pose estimation, overlaying augmented reality (AR) elements on the video to visualize the ball's path and predicted arc.

### Features
- Detects and tracks basketballs in video using YOLOv8
- Estimates player pose with MediaPipe
- Predicts and visualizes the ball's future trajectory
- Outputs an annotated video with overlays

## How to Fork and Run
1. **Fork this repository** using the GitHub interface (click the "Fork" button at the top right of the repo page).
2. **Clone your fork** to your local machine:
   ```
   git clone https://github.com/YOUR_USERNAME/YOUR_FORKED_REPO.git
   ```
3. **Navigate to the project directory**:
   ```
   cd basesketball
   ```
4. **Create and activate a virtual environment** (recommended):
   ```
   python -m venv bballenv
   # On Windows:
   bballenv\Scripts\activate
   # On macOS/Linux:
   source bballenv/bin/activate
   ```
5. **Install dependencies**:
   ```
   pip install numpy==1.26.4 protobuf==3.20.3 opencv-python ultralytics mediapipe==0.10.9
   ```
6. **Add your basketball video** to the project folder (e.g., `video.mp4`).
7. **Run the script**:
   ```
   python Basketball trajectory.py --input video.mp4
   ```
   - For a different video, use:
     ```
     python Basketball trajectory.py --input "your_video.mp4" --output "your_output.mp4"
     ```

## Relevant Wikipedia Links
- [Basketball](https://en.wikipedia.org/wiki/Basketball)
- [Computer Vision](https://en.wikipedia.org/wiki/Computer_vision)
- [YOLO (object detection)](https://en.wikipedia.org/wiki/You_Only_Look_Once)
- [MediaPipe](https://en.wikipedia.org/wiki/MediaPipe)
- [Trajectory](https://en.wikipedia.org/wiki/Trajectory)

