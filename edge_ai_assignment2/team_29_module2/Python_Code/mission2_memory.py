
from team_audio import get_clip
from board_link import Board
import numpy as np

PORT = "COM9"
BAUD = 921600

# Prepare all 144 clips (144 seconds of audio)
print("Preparing audio...")
audio = np.concatenate([
    get_clip(26, i, fs=16000) for i in range(144)
])

# Convert audio to int16 bytes
payload = np.round(audio * 32767).astype("<i2").tobytes()

print("Total available audio:", len(payload) / 32000, "seconds")

# Test SRAM for 7.5 seconds and PSRAM for 60 seconds
tests = [
    ("sram", 7.5),
    ("psram", 180)
]

for memory, seconds in tests:
    print("\nTesting:", memory, seconds, "seconds")

    # Convert requested duration into an integer number of bytes
    data = payload[:int(seconds * 16000 * 2)]

    b = Board(PORT, BAUD, 10)

    try:
        result = b.stream(
            data,
            fs=16000,
            fmt="i16",
            feat=False,
            store=memory,
            max_bytes=len(data),
            speed=1,
            samples_per_packet=320
        )

        print("Board:", result["board"])
        print("Stored bytes:", result["board"]["stored"])

    except Exception as e:
        print("Error:", e)

    finally:
        b.close()
