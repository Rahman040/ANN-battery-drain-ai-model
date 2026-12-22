# The Doorbell That Reads Your Hand
## AI255TBD Edge AI — Combined Assignments 3 & 4
### Team 29 — Department of One

**Members:** Mohammad Abdul Rahman Ashraf; Mohammad Farhan Nasar Khan; Kushal Y.

**Dataset provenance:** The instructor directed Team 29 to use the Team 26 synthetic motion dataset. Team 29 is the submitting team; Team 26 is the dataset source. Team 26 reference artifacts are not presented as Team 29 board measurements.

## 1. Project overview

A six-gesture smart doorbell uses synthetic six-axis IMU windows and a compact MLP deployed on an ESP32-S3. Each example contains 100 samples at 50 Hz over two seconds, with six channels (three accelerometer and three gyroscope), giving 600 input values. Classes: idle, wave, circle, shake, knock, tilt. The network is 600 → 64 → 32 → 6 with 40,742 parameters.

## 2. Dataset and gesture observations

The supplied synthetic dataset contains 600 training windows and 120 held-out test windows. Accelerometer channels retain gravity, so idle acceleration is not zero. A knock has sharp transient impacts; a shake has repeated oscillations; a tilt changes the gravity direction over a longer interval and includes angular-rate activity.

## 3. Quantisation implementation

The weight quantiser is symmetric and per-tensor: qmax = 2^(bits−1)−1, scale = max(|W|)/qmax (using 1 for an all-zero tensor), then rounding, clipping and int8 storage. Weight zero point is zero. Activation ranges are calibrated using calibration windows. Biases are quantised to int32 in units of input-scale × weight-scale. Integer inference uses integer matrix multiplication and bias addition, then requantises hidden activations.

QAT fake quantisation applies rounding and clipping in the forward pass. The straight-through estimator x + (q − x).detach() returns q in the forward pass and passes the gradient through as identity.

## 4. Notebook accuracy

| Model | Accuracy |
|---|---:|
| Float baseline | 0.900 |
| PTQ 8-bit | 0.900 |
| PTQ 6-bit | 0.892 |
| PTQ 4-bit | 0.908 |
| PTQ 3-bit | 0.883 |
| PTQ 2-bit | 0.300 |
| QAT 8-bit | 0.908 |
| QAT 6-bit | 0.900 |
| QAT 4-bit | 0.908 |
| QAT 3-bit | 0.883 |
| QAT 2-bit | 0.842 |

PTQ degrades sharply at 2 bits because qmax=1 leaves only −1, 0, +1 as weight values. QAT recovers much of the loss by adapting weights during simulated quantisation.

## 5. ESP32-S3 board results

Board configuration: ESP32-S3 N16R8, 240 MHz, 8 MiB PSRAM, 600 inputs, 3 layers, 6 classes. QAT2 reports int8 storage, 2-bit weights, 41,048 model bytes and 2,048 bytes model RAM.

### 5.1 Accuracy on 120 held-out windows

| Model | C | ANSI | SIMD |
|---|---:|---:|---:|
| Float | 0.900 | — | — |
| PTQ8 | 0.900 | 0.900 | 0.900 |
| PTQ2 | 0.300 | 0.292 | 0.292 |
| QAT2 | 0.842 | 0.858 | 0.858 |

QAT2 exact JSON values: C 0.8417, ANSI 0.8583, SIMD 0.8583. ANSI and SIMD each matched C predictions on 114/120 windows.

### 5.2 QAT2 measured timing

The table preserves the benchmark JSON flags as recorded: cold=0 and cold=1.

| Placement | Kernel | cold=0 avg (µs) | cold=1 avg (µs) |
|---|---|---:|---:|
| Flash | C | 3891.18 | 3891.90 |
| Flash | ANSI | 2860.46 | 2862.10 |
| Flash | SIMD | 2079.16 | 2080.90 |
| SRAM | C | 3261.70 | 3264.30 |
| SRAM | ANSI | 2240.08 | 2242.40 |
| SRAM | SIMD | 754.98 | 756.20 |
| PSRAM | C | 3703.50 | 3707.90 |
| PSRAM | ANSI | 2682.20 | 2682.70 |
| PSRAM | SIMD | 1250.44 | 1251.20 |

Fastest QAT2 combination: SRAM + SIMD, 754.98 µs (cold=0). Flash + SIMD: 2079.16 µs. PSRAM + SIMD: 1250.44 µs. These values are taken from `team29_results/results_qat2.json`.

### 5.3 Previously recorded PTQ timing (rounded warm averages, µs)

| Model | Flash C / ANSI / SIMD | SRAM C / ANSI / SIMD | PSRAM C / ANSI / SIMD |
|---|---|---|---|
| PTQ8 | 3892 / 2860 / 2079 | 3263 / 2240 / 755 | 3705 / 2682 / 1248 |
| PTQ2 | 3891 / 2860 / 2079 | 3262 / 2240 / 755 | 3704 / 2682 / 1250 |

Previously recorded float warm timings: flash ~6457 µs, SRAM ~2242 µs, PSRAM ~3971 µs. These are approximate previously recorded board measurements.

## 6. Assignment questions — concise answers

1. **Gesture traces:** Knock has isolated impact transients; shake has repeated oscillations; tilt changes gravity direction over a longer interval. Idle acceleration includes gravity, bias and noise.
2. **Scale and zero point:** Scale maps real values to integer codes and back. Zero point represents real zero. Symmetric weights use zero point 0; asymmetric activations may benefit from a non-zero zero point.
3. **int32 bias:** Bias uses input-scale × weight-scale units and is added to a wider integer dot-product accumulator.
4. **PTQ failure:** 2-bit PTQ loses the most because weights are restricted to −1, 0, +1.
5. **QAT / STE:** QAT trains with simulated quantisation. The forward value is q; detach passes the gradient as identity.
6. **Board vs integer inference:** Agreement depends on matching quantised weights, accumulators, scales and rounding. Kernel differences should be measured, not assumed away.
7. **Cold and warm:** Compare recorded benchmark modes separately. QAT2 cold=0 and cold=1 values are close in this run.
8. **SRAM fit:** Use placement results and free/largest SRAM values. QAT2 board INFO reports 342,356 bytes free SRAM and 8 MiB PSRAM.
9. **Kernel speed-up:** C time / alternative-kernel time. QAT2 SRAM SIMD is about 4.32× faster than SRAM C (3261.70 / 754.98).
10. **Kernel prediction differences:** Fixed-point requantisation and rounding can alter borderline outputs. QAT2 ANSI and SIMD each agree with C on 114/120.
11. **Model selection:** Consider accuracy, footprint and latency together. PTQ8 board accuracy was 0.900; QAT2 was 0.842–0.858; PTQ2 was 0.292–0.300.
12. **2-bit packing:** Four signed 2-bit weights fit in one byte, requiring masks, shifts and sign extension during inference.
13. **Deployment verdict:** QAT2 SRAM + SIMD is fastest at ~755 µs. PTQ8 is the accuracy-first choice among the recorded board models at 0.900. State the priority explicitly.

## 7. Implementation notes and failures

A serial transfer issue was addressed by increasing the ESP32 USB CDC receive buffer before Serial.begin and sending host packets in smaller chunks. COM8 was temporarily busy during upload; releasing the port restored communication. The first long QAT2 run completed 120 inference windows but appeared to stall before benchmarking. The process was stopped, board INFO confirmed QAT2 remained loaded, and direct BENCH n=10 and n=50 tests returned stable flash C timings near 3895 µs. A subsequent shorter full run produced all 18 QAT2 placement/kernel benchmark records.

## 8. Remaining submission checks

Add/verify the final notebook outputs, four model exports, four required plots, actual member contribution breakdown, truthful LLM interaction log, and the required 3–5 minute video link. Do not mark these items complete until the artifacts are checked.

**Attribution reminder:** Team 26 supplied the dataset/reference material as instructed. Team 29's board measurements must remain distinct from Team 26 reference measurements.
