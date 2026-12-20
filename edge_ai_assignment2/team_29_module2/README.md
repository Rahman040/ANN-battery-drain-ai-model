# AI255TBD Edge AI Assignment 2 — The Doorbell’s Ears

**Submitting team:** Team 29 — Department of One  
**Members:** Mohammad Abdul Rahman Ashraf, Mohammad Farhan Nasar Khan, Kushal Y  
**Audio dataset source:** Team 26 supplied dataset (144 clips across six classes).

This folder contains the Team 29 Assignment 2 submission materials. The source audio dataset is Team 26; this does not change the submitting team identity.

## Project structure
- `Firmware/` — ESP32-S3 sketch, feature implementation and partition configuration.
- `Python_Code/` — host-side streaming, measurement and analysis scripts.
- `Dataset/` — Team 26 source dataset and extracted feature dataset.
- `Mission_5_Results/` — mission 5 experiment outputs and heatmaps.
- `Mission_Records/` — mission report and supporting records.
- `Team_29_Department_of_One_Assignment_2_DRAFT.pdf` — combined report draft; verify all team details and contributions before submission.

## Selected configuration
16 kHz, int16, scale 1.0, anti-alias filtering enabled; 30 ms window, 20 ms hop, FFT 512, 40 Mel bands. Full 144-second stream: 7,199 features, zero detected losses, 24.00 seconds at 2 Mbps UART. Average board compute time 1,853 µs; maximum 1,994 µs.

## Important
The PDF is a draft and includes a proposed role allocation, not a historical record. Team members should verify results against original logs and add their actual contributions before submitting. The instructor's later announcement requires a GitHub repository link, one PDF and a continuous 5–8 minute demo video shared through Google Drive; do not submit a ZIP.