
import numpy as np
from team_audio import clip_list, get_clip
from board_link import Board

TEAM = 26
PORT = "COM8"
BAUD = 921600
FS = 16000
SAMPLES_PER_PACKET = 320

print("Preparing all 144 Team 26 audio clips...")

clips = clip_list(TEAM)
audio = np.concatenate([
    get_clip(TEAM, clip_id, fs=FS, antialias=False)
    for clip_id, label in clips
])

print("Audio duration:", len(audio) / FS, "seconds")
print("Connecting to ESP32-S3...")

board = Board(PORT, baud=BAUD, timeout=10)

try:
    print("Board information:", board.info())

    formats = {
        "f32": audio.astype("<f4").tobytes(),
        "i16": np.round(np.clip(audio, -1, 1) * 32767)
                    .astype("<i2").tobytes(),
        "i8": np.round(np.clip(audio, -1, 1) * 127)
                   .astype("i1").tobytes()
    }

    print("\nMISSION 1: USB THROUGHPUT TEST")
    print("Features OFF; storage NONE; speed 0")

    for fmt, payload in formats.items():
        print("\nTesting format:", fmt)

        result = board.stream(
            payload,
            fs=FS,
            fmt=fmt,
            feat=False,
            store="none",
            speed=0,
            samples_per_packet=SAMPLES_PER_PACKET
        )

        seconds = result["send_seconds"]
        rate = result["bytes_sent"] / seconds if seconds else 0

        print("Format:", fmt)
        print("Bytes sent:", result["bytes_sent"])
        print("Send time:", round(seconds, 3), "seconds")
        print("Throughput:", round(rate, 2), "bytes/second")
        print("Packets sent:", result["packets_sent"])
        print("CRC errors:", result["bad_crc_back"])
        print("Board summary:", result["board"])

finally:
    board.close()
    print("\nBoard connection closed.")
