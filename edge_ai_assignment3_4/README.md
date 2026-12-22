# The Doorbell That Reads Your Hand
## AI255TBD Edge AI Assignments 3 and 4 (combined)

**Team 26: ByteNeurons**

An ESP32-S3 gesture-recognition doorbell. A 6-axis motion sensor (accelerometer and gyroscope) is read 50 times a second, and a small neural network running on the board, with no cloud, recognises six gestures. We trained the model, made it small with **our own quantiser written from scratch in NumPy**, compared **post-training quantisation (PTQ)** with **quantisation-aware training (QAT)**, put four versions on the board, and measured what the hardware does to them: **where the weights live** (flash, SRAM, PSRAM) and **what code runs them** (our loop or Espressif's ESP-NN).

| Gesture | Means at the door |
|---|---|
| idle | nobody there |
| wave | ring the bell |
| circle | leave a message |
| shake | urgent |
| knock | knock-knock |
| tilt | do not disturb |

---

# 1. Project Overview

- **Assignment 3 (Tasks 1 to 6):** make the model small and put it on the board.
  1. Look at the sensor data.
  2. Train a float MLP (600 → 64 → 32 → 6, 40,742 parameters).
  3. Build a symmetric per-tensor quantiser with an int32 bias and an integer-only forward pass.
  4. PTQ from 8 bits down to 2 bits.
  5. QAT with fake quantisation and the straight-through estimator.
  6. Run four models (`float`, `ptq8`, `ptq2`, `qat2`) on the board and check that the board gives the same answers as our Python code.
- **Assignment 4 (Tasks 7 to 9):** find out what the hardware does to it.
  7. Time the model with its weights in flash, internal SRAM and PSRAM, warm and cold.
  8. Compare our plain C loop with ESP-NN in portable C (`ansi`) and with the S3's vector instructions (`simd`).
  9. Choose the version to ship and defend it with our numbers.

## Technology Stack

| Component | Technology |
|---|---|
| Microcontroller | ESP32-S3 DevKitC-1 N16R8 |
| Programming languages | Python, C++ |
| Embedded development | Arduino IDE, esp32 by Espressif Systems 3.x |
| Model training | PyTorch |
| Quantisation and integer inference | NumPy (our own code) |
| Fast kernels on the board | ESP-NN (comes with the ESP32 Arduino core) |
| Serial communication | PySerial, framed packets with CRC-32 |
| Visualisation | Matplotlib |
| Notebook | Jupyter |

---

# 2. Results

## Accuracy on 120 held-out windows (laptop)

| Weight bits | 8 | 6 | 4 | 3 | 2 |
|---|---|---|---|---|---|
| PTQ | 0.900 | 0.892 | 0.908 | 0.883 | **0.300** |
| QAT | 0.908 | 0.900 | 0.900 | 0.883 | **0.842** |

Float baseline: **0.900**. At 8 bits our integer model gives the same answer as the float model on 98.3 % of windows. PTQ collapses at 2 bits because 98.6 % of the first layer's weights round to zero; QAT recovers most of the accuracy.

![PTQ vs QAT](ptq_vs_qat.png)

## On the board (warm, µs per inference)

| Model | Board accuracy | Same answer as laptop (kernel c) | Best time | Best placement + kernel |
|---|---|---|---|---|
| float | 0.900 | 120 / 120 | 2,242 | SRAM + c |
| **ptq8** | **0.900** | 120 / 120 | **634** | **SRAM + simd** |
| ptq2 | 0.300 | 120 / 120 | 634 | SRAM + simd |
| qat2 | 0.842 | 120 / 120 | 634 | SRAM + simd |

- **Placement:** warm and cold times were almost identical, but placement mattered a lot (float: SRAM 2,242 µs, PSRAM 3,909 µs, flash 6,457 µs).
- **Kernels:** ESP-NN `simd` was **5.15×** faster than our loop; `ansi` was 1.46× faster. ESP-NN gave the same answer as our loop on 120/120 windows for ptq8, 115/120 for qat2 and 104/120 for ptq2.
- **Verdict:** we would ship **ptq8, with its weights in internal SRAM, run with the ESP-NN `simd` kernel**.

![Placement](placement.png)
![Verdict](verdict.png)

The full analysis, the answers to Q1 to Q13 and our TODO functions explained line by line are in **`Team26_Assignment3_4_Report.pdf`**.

---

# 3. Repository Structure

```
.
├── README.md                          this file
├── Team26_Assignment3_4_Report.pdf    the report
├── doorbell_gesture.ipynb             the notebook with outputs (TEAM = 26, four TODOs filled)
├── model_float.npz                    float32 model
├── model_ptq8.npz                     8-bit PTQ model
├── model_ptq2.npz                     2-bit PTQ model
├── model_qat2.npz                     2-bit QAT model
├── results_float.json                 board measurements, one file per model
├── results_ptq8.json
├── results_ptq2.json
├── results_qat2.json
├── gestures.png                       Task 1: one window of each gesture
├── ptq_vs_qat.png                     Task 5: PTQ and QAT against bits
├── placement.png                      Task 7: flash / SRAM / PSRAM, warm and cold
├── verdict.png                        Task 9: size, speed and accuracy
├── doorbell_gesture/                  the board sketch exactly as uploaded
│   ├── doorbell_gesture.ino
│   ├── mlp.h                          the integer / float inference runtime
│   └── model.h                        written by export_model.py (last upload: qat2)
├── team_motion.py                     team data generator (600 train + 120 test windows)
├── export_model.py                    .npz → doorbell_gesture/model.h
├── board_link.py                      talks to the board over USB
├── run_on_board.py                    every board measurement for the model on the board
├── requirements.txt
└── TEAMS.csv
```

---

# 4. Software Installation

## Step 1: Install Python
Python **3.10 to 3.12** (we used 3.12).

## Step 2: Create a virtual environment (Windows)

```bat
py -3.12 -m venv .venv
.venv\Scripts\activate
```

## Step 3: Install dependencies

```bat
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Step 4: Arduino IDE

Install **esp32 by Espressif Systems 3.x** from Boards Manager. ESP-NN comes with it. In **Tools**, select:

| Setting | Value |
|---|---|
| Board | ESP32S3 Dev Module |
| USB CDC On Boot | Enabled |
| PSRAM | OPI PSRAM |
| USB Mode | Hardware CDC and JTAG |
| Port | the board's COM port |

---

# 5. Connecting to the ESP32-S3

Use the USB-C port labelled **USB**, not **UART**: with USB CDC On Boot enabled, the sketch talks over native USB.

```bat
python board_link.py ports
python board_link.py --port COM3 info
```

`info` should show the model on the board. If it hangs, close the Arduino Serial Monitor and press **RST**.

---

# 6. Running the Tasks

## Tasks 1 to 5: the notebook

```bat
jupyter notebook doorbell_gesture.ipynb
```

Run all cells in order. Re-running gives exactly the same models, so the board results stay valid.

## Task 6 to 8: on the board

For each of the four models:

```bat
python export_model.py model_ptq8.npz
(upload doorbell_gesture/doorbell_gesture.ino in Arduino IDE, then press RST)
python board_link.py --port COM3 info
python run_on_board.py --team 26 --port COM3
```

Each run saves `results_<model>.json`. When all four exist, re-run the notebook from Task 6 onward to produce the tables and plots for Tasks 6 to 9.

---

# 7. What Broke and How We Fixed It

| Problem | Cause | Fix |
|---|---|---|
| `board_link.py info` hung | Sketch not running yet | Uploaded the sketch, pressed RST, closed the Serial Monitor |
| `run_on_board.py`: `expected prediction 0, got S 0` | The board's summary said `frames_ok=0`: the 1,213-byte window frames were not arriving, most likely because the default 256-byte USB receive buffer dropped bytes | Added `Serial.setRxBufferSize(4096);` before `Serial.begin()` in `setup()`, the only change to the kit sketch |

---

**Team 26 (ByteNeurons):** Juturu varsha, Aditya Belavadi, Arnav, Jainaav Pramod
