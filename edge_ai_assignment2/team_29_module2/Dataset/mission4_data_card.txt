# AI255TBD – Edge AI Assignment 2
## Mission 4: Full Dataset Streaming and Feature Dataset Data Card

**Team Number:** 29  
**Dataset File:** mission4_team26_features.npz

### 1. Dataset Description
The dataset contains audio features extracted from all 144 Team 26 audio clips. Each clip is approximately one second long and sampled at 16 kHz. The audio was converted to 16-bit integer format before transmission to the ESP32-S3 board.

### 2. Audio Configuration
- Sampling frequency: 16,000 Hz
- Audio format: Signed 16-bit integer (int16)
- Scale: 1.0
- Anti-alias filtering: Enabled
- Total audio duration: 144 seconds
- Total samples: 2,304,000
- Total input audio size: 4,608,000 bytes

### 3. Feature Extraction Configuration
- Window length: 30 ms (480 samples)
- Hop length: 20 ms (320 samples)
- FFT size: 512
- Number of Mel filters: 40
- MFCC coefficients: 0
- Output: 40 log-Mel features per frame

### 4. Dataset Structure
The saved NPZ file contains:
- `features`: Extracted log-Mel feature matrix.
- `frame_numbers`: Feature frame numbers.
- `first_sample`: Starting sample position of each feature frame.
- `clip_index`: Source clip index for each frame.
- `clip_ids`: Original clip identifiers.
- `labels`: Class label associated with each feature frame.

The feature matrix has dimensions **7,199 × 40**, and the label array contains 7,199 entries.

### 5. Class Distribution

| Class | Number of Frames |
|---|---:|
| _silence | 1,199 |
| _unknown | 1,200 |
| go | 1,200 |
| off | 1,200 |
| on | 1,200 |
| stop | 1,200 |
| **Total** | **7,199** |

### 6. Label Alignment
Labels were assigned using the first sample position of each feature frame:

`clip_index = first_sample // 16000`

This method maps each feature frame to its source one-second audio clip. It avoids shifting labels when packets are lost during streaming.

### 7. Hardware and Streaming Configuration
- Board: ESP32-S3
- Connection: COM9 (CH343 USB-UART)
- UART baud rate: 2,000,000
- Requested streaming speed: 6×
- Samples per packet: 320
- Feature extraction: Enabled
- Storage mode during streaming: None

### 8. Streaming Results

| Measurement | Result |
|---|---:|
| Audio duration | 144 seconds |
| Expected features | 7,199 |
| Received features | 7,199 |
| Lost features | 0 |
| CRC errors | 0 |
| Sequence gaps | 0 |
| UART errors | 0 |
| Transfer time | 24.00 seconds |
| Average board computation time | 1,853 µs |
| Maximum board computation time | 1,994 µs |

### 9. Validation
The saved dataset was reopened and checked using NumPy. The feature matrix and label array have matching dimensions. All feature values are finite, and all 144 source clip indices are represented.

### 10. Limitations
The final full-dataset speed test was completed using COM9 at 2 Mbps. COM8 was unavailable during the final comparison, so no corresponding final COM8 result is reported.

### 11. Conclusion
The ESP32-S3 successfully processed the complete 144-second Team 26 audio dataset and returned all 7,199 expected log-Mel feature frames without packet loss or communication errors. The resulting labelled feature dataset was saved and validated in NPZ format for use in Mission 5 and subsequent classification experiments.