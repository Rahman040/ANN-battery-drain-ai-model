# AI255TBD Edge AI Assignment 2 — The Doorbell’s Ears

**Submitting team:** Team 29 — Department of One  
**Members:** Mohammad Abdul Rahman Ashraf; Mohammad Farhan Nasar Khan; Kushal Y  
**Source audio dataset:** Team 26 instructor-supplied dataset (144 clips across six classes). Team 29 is the submitting team; the source dataset remains attributed to Team 26.

## Contents

- `Firmware/`: ESP32-S3 Arduino sketch, FFT/log-Mel feature implementation and 16 MB partition table.
- `Python_Code/`: serial communication, streaming, experiment and analysis scripts.
- `Dataset/mission4_team26_features.npz`: validated feature dataset (7,199 frames × 40 log-Mel bands) with labels and frame metadata.
- `Dataset/mission4_data_card.txt` and `data_card.md`: dataset documentation.
- `Mission_5_Results/`: Mission 5 experiment arrays, error analysis CSV and heatmap figures.
- `Mission_Records/mission5_report.txt`: Mission 5 report.

## Selected full-dataset configuration

16 kHz, signed int16, scale 1.0, anti-alias filtering enabled; 30 ms window (480 samples), 20 ms hop (320 samples), FFT 512, 40 Mel bands. The 144-second source stream produced 7,199 feature frames. At 2 Mbps UART, the full transfer took about 24.00 seconds with zero reported CRC errors, sequence gaps or UART errors. Average board feature computation time was 1,853 µs (maximum 1,994 µs).

## Setup

Use Python 3. Install the packages listed in `requirements.txt`. Connect the ESP32-S3 using the USB-UART bridge and identify its COM port in Windows Device Manager. Close Arduino Serial Monitor before running Python scripts.

The scripts use the instructor-provided audio pool file named `speech_pool.npz`. Place that file in `Dataset/speech_pool.npz` before rerunning the source-audio experiments. The derived feature dataset `Dataset/mission4_team26_features.npz` is already included.

Run scripts from this folder, for example:

```powershell
cd Python_Code
python mission1_test.py
```

Check the constants and COM port at the top of each script before running. Board experiments require the ESP32-S3 firmware from `Firmware/` to be compiled and uploaded first.

## Data attribution and integrity

The original audio supplied for the assignment is Team 26's dataset. The feature dataset and Team 29 experiment results are derived from that source. Do not relabel the source audio as Team 29 data.

## Submission

The instructor's updated instructions request a GitHub repository link, one PDF and a continuous 5–8 minute demo video shared through Google Drive. The PDF and demo video are submitted separately; this repository is the code, firmware, dataset and supporting-results archive.