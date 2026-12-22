# AI255TBD Edge AI Assignments 3 and 4

**Submitting team:** Team 29 — Department of One  
**Dataset:** Team 26 data, used as directed by the instructor.  
**Hardware:** ESP32-S3 N16R8.

This folder is the Assignment 3–4 workspace. Six gestures are classified: idle, wave, circle, shake, knock and tilt. Each input window contains 100 samples × 6 IMU channels = 600 values (50 Hz over 2 seconds). The MLP architecture is 600 → 64 → 32 → 6.

## Setup (Windows PowerShell)
```powershell
cd F:\edge_ai_assignment3_4
.\.venv\Scripts\Activate.ps1
```
Use the existing Python 3.12 virtual environment. Close Arduino Serial Monitor before using COM8.

## Shared reference files
Team 26's shared low-bit models and result records belong under `team26_reference/` and retain their source attribution. Team 29's own board measurements are kept separately.

## Board workflow
```powershell
python export_model.py model_float.npz
# Upload doorbell_gesture/doorbell_gesture.ino in Arduino IDE.
python board_link.py --port COM8 info
python run_on_board.py --team 26 --port COM8
```

Team 26 source: https://github.com/AdityaBelavadi/Assignment-3_4-Edge-AI-AI255TBD-Team26


## Team and source-data note

- Submitting team: Team 29 — Department of One.
- Dataset used: Team 26 dataset, as instructed by the course instructor.
- Team 26 reference model and benchmark artifacts are stored separately in `team26_reference/` and are identified as reference artifacts, not Team 29's own board measurements.
