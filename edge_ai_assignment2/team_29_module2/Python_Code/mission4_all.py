import os
import time
import traceback
import numpy as np
from serial.tools import list_ports

from team_audio import clip_list, get_clip
from board_link import Board

# --------------------------------------------------
# SETTINGS
# --------------------------------------------------

TEAM = 26
BAUD = 921600
PORTS = ["COM9", "COM8"]

FS = 16000
WIN = 480
HOP = 320
NFFT = 512
MELS = 40
PACKET_SAMPLES = 320

OUT = "mission4_results"
os.makedirs(OUT, exist_ok=True)

# Speed-search settings
START_SPEED = 2.0
MAX_SPEED = 6.0
SEARCH_STEP = 0.5

# --------------------------------------------------
# PREPARE FULL DATASET
# --------------------------------------------------

print("\nPreparing Team 26 dataset...")

clips = clip_list(TEAM)
audio = np.concatenate([
    get_clip(TEAM, clip_id, fs=FS, antialias=True)
    for clip_id, label in clips
])

payload = np.round(
    np.clip(audio, -1, 1) * 32767
).astype("<i2").tobytes()

print("Clips:", len(clips))
print("Audio seconds:", len(audio) / FS)
print("Samples:", len(audio))
print("Bytes:", len(payload))

clip_labels = np.array([label for clip_id, label in clips])


def run_stream(port, speed, skip=()):
    board = Board(port, baud=BAUD)
    try:
        result = board.stream(
            payload,
            fs=FS,
            fmt="i16",
            scale=1.0,
            win=WIN,
            hop=HOP,
            nfft=NFFT,
            mels=MELS,
            mfcc=0,
            feat=True,
            store="none",
            speed=speed,
            samples_per_packet=PACKET_SAMPLES,
            skip=skip
        )
        return result
    finally:
        board.close()


def passed(result):
    summary = result["board"]
    return (
        result["lost_features"] == 0
        and summary["seq_gaps"] == 0
        and summary["bad_crc"] == 0
        and summary["bad_len"] == 0
        and summary["uart_errors"] == 0
    )


def show_result(port, speed, result):
    summary = result["board"]
    print(
        f"{port} speed={speed:.2f} "
        f"features={len(result['features'])} "
        f"expected={result['expected_features']} "
        f"lost={result['lost_features']} "
        f"seq_gaps={summary['seq_gaps']} "
        f"CRC={summary['bad_crc']} "
        f"UART={summary['uart_errors']} "
        f"send_seconds={result['send_seconds']:.2f}"
    )


# --------------------------------------------------
# DETECT PORTS
# --------------------------------------------------

available = {p.device for p in list_ports.comports()}

print("\nDetected serial ports:", sorted(available))

working_ports = [
    port for port in PORTS if port in available
]

for port in PORTS:
    if port not in available:
        print(f"{port}: NOT DETECTED - skipped")


# --------------------------------------------------
# SPEED TESTS
# --------------------------------------------------

speed_results = {}

for port in working_ports:
    print(f"\n========== SPEED SEARCH: {port} ==========")

    successful = 1.5
    failed = None
    speed = START_SPEED

    while speed <= MAX_SPEED:
        print(f"\nTesting {port} at {speed:.2f}x...")
        try:
            result = run_stream(port, speed)
            show_result(port, speed, result)

            if passed(result):
                successful = speed
                speed += SEARCH_STEP
            else:
                failed = speed
                break

        except Exception as error:
            print("Test error:", repr(error))
            failed = speed
            break

    # Narrow down between the last passing and first failing speed.
    if failed is not None:
        low = successful
        high = failed

        while high - low > 0.24:
            middle = round((low + high) / 2, 2)
            print(f"\nRefining {port} at {middle:.2f}x...")

            try:
                result = run_stream(port, middle)
                show_result(port, middle, result)

                if passed(result):
                    low = middle
                else:
                    high = middle

            except Exception as error:
                print("Test error:", repr(error))
                high = middle

        successful = low

    speed_results[port] = successful
    print(f"\n{port} fastest confirmed zero-loss speed: {successful:.2f}x")


# --------------------------------------------------
# DELIBERATE PACKET-LOSS TEST
# --------------------------------------------------

if working_ports:
    port = working_ports[0]

    print(f"\n========== DELIBERATE PACKET LOSS: {port} ==========")

    try:
        result = run_stream(port, 1.0, skip=(10, 11, 200))
        show_result(port, 1.0, result)

        print("Packets sent:", result["packets_sent"])
        print("Feature frames received:", len(result["features"]))
        print("Expected frames:", result["expected_features"])
        print("Lost frames:", result["lost_features"])
        print("Frame sequence gaps:", result["board"]["seq_gaps"])

        np.savez_compressed(
            os.path.join(OUT, "packet_loss_test.npz"),
            features=result["features"],
            frame_numbers=result["frame_numbers"],
            first_sample=result["first_sample"]
        )

    except Exception:
        traceback.print_exc()


# --------------------------------------------------
# FULL DATASET CAPTURE AT REAL TIME
# --------------------------------------------------

if working_ports:
    port = working_ports[0]

    print(f"\n========== FULL DATASET CAPTURE: {port} ==========")

    try:
        result = run_stream(port, 1.0)
        show_result(port, 1.0, result)

        first_sample = np.asarray(result["first_sample"])
        features = np.asarray(result["features"])
        frame_numbers = np.asarray(result["frame_numbers"])

        clip_index = np.clip(
            first_sample // FS,
            0,
            len(clip_labels) - 1
        ).astype(int)

        frame_labels = clip_labels[clip_index]

        np.savez_compressed(
            os.path.join(OUT, "team26_features.npz"),
            features=features,
            frame_numbers=frame_numbers,
            first_sample=first_sample,
            labels=frame_labels,
            clip_index=clip_index
        )

        print("Saved labelled feature dataset.")
        print("Feature shape:", features.shape)
        print("Label count:", len(frame_labels))
        print("Lost frames:", result["lost_features"])

    except Exception:
        traceback.print_exc()


# --------------------------------------------------
# SAVE SPEED RESULTS AND DATA CARD
# --------------------------------------------------

with open(os.path.join(OUT, "speed_results.txt"), "w") as file:
    file.write("MISSION 4 SPEED RESULTS\n")
    file.write("=======================\n")
    for port in PORTS:
        if port in speed_results:
            file.write(
                f"{port}: fastest confirmed zero-loss speed "
                f"{speed_results[port]:.2f}x\n"
            )
        else:
            file.write(f"{port}: not tested (port unavailable)\n")

data_card = f"""
MISSION 4 - TEAM 26 DATA CARD

Dataset:
- Team: {TEAM}
- Number of clips: {len(clips)}
- Duration: {len(audio) / FS:.1f} seconds
- Sampling rate: {FS} Hz
- Format: signed int16 little-endian
- Quantisation scale: 1.0
- Samples: {len(audio)}
- Audio bytes: {len(payload)}

Feature configuration:
- Window: {WIN} samples (30 ms)
- Hop: {HOP} samples (20 ms)
- FFT size: {NFFT}
- Mel bands: {MELS}
- Feature: log-mel
- Frame label: clip containing first_sample

Speed results:
"""

for port in PORTS:
    if port in speed_results:
        data_card += (
            f"- {port}: {speed_results[port]:.2f}x "
            "fastest confirmed zero-loss speed\n"
        )
    else:
        data_card += f"- {port}: unavailable / not tested\n"

data_card += """
Label alignment:
Feature labels are assigned using first_sample // 16000.
This prevents missing feature frames from shifting clip labels.

See speed_results.txt and the NPZ files for measured results.
"""

with open(os.path.join(OUT, "data_card.txt"), "w") as file:
    file.write(data_card)

print("\n======================================")
print("MISSION 4 COMBINED TEST SCRIPT FINISHED")
print("Results folder:", os.path.abspath(OUT))
print("======================================")
