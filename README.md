# Blinking Alert System

A Python webcam application for monitoring eye blinking and screen-facing behaviour. It uses MediaPipe Face Landmarker to detect facial landmarks and OpenCV to access and display the webcam feed.

## Requirements

- Windows 10 or 11
- Python 3.11
- A working webcam
- Internet access for the initial dependency installation

Keep `face_landmarker.task` in the same folder as `staring_detection.py`.

## Setup

1. Clone or download this repository.
2. Open PowerShell in the project folder.
3. Create a virtual environment:

   ```powershell
   py -3.11 -m venv venv
   ```

4. Install the dependencies:

   ```powershell
   .\venv\Scripts\python.exe -m pip install --upgrade pip
   .\venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

## Run

Double-click `Start_Blinking_Alert.bat` after setup.

Alternatively, run:

```powershell
.\venv\Scripts\python.exe staring_detection.py
```

Allow webcam access if Windows requests permission.

## Main files

- `staring_detection.py` — main monitoring program.
- `face_landmarker.task` — MediaPipe face-landmark model.
- `requirements.txt` — required Python packages.
- `Start_Blinking_Alert.bat` — Windows launcher.
- `blink_records.csv` — generated record file, if created by the program.

## Troubleshooting

- If the webcam does not open, close other applications that may be using it and check the camera index in the Python script.
- If the model file cannot be found, place `face_landmarker.task` beside `staring_detection.py`.
- If installation fails, check that Python 3.11 is installed and that PowerShell is open in the project folder.

## Notes

- Do not upload the `venv` folder to GitHub. Each user creates their own environment.
- Do not commit generated files such as `blink_records.csv`.
- This project is a monitoring aid, not a medical diagnostic device.
