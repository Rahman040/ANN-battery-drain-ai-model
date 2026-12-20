
import numpy as np
from team_audio import get_clip, clip_list

# Convert floating-point audio into int16
def pack_int16(audio):
    q = np.clip(np.round(audio * 32767), -32768, 32767)
    return q.astype("<i2").tobytes()

# Convert int16 bytes back into floating-point audio
def unpack_int16(data):
    q = np.frombuffer(data, dtype="<i2")
    return q.astype(np.float32) / 32767.0

# Convert floating-point audio into int8
def pack_int8(audio):
    q = np.clip(np.round(audio * 127), -128, 127)
    return q.astype("int8").tobytes()

# Convert int8 bytes back into floating-point audio
def unpack_int8(data):
    q = np.frombuffer(data, dtype="int8")
    return q.astype(np.float32) / 127.0

# Calculate signal-to-quantisation-noise ratio
def calculate_sqnr(original, reconstructed):
    signal_power = np.mean(original ** 2)
    noise_power = np.mean((original - reconstructed) ** 2)

    if noise_power == 0:
        return float("inf")

    if signal_power == 0:
        return float("-inf")

    return 10 * np.log10(signal_power / noise_power)

# Find one speech clip and one silence clip
clips = clip_list(26)
word_id = next(cid for cid, label in clips if label == "on")
silence_id = next(cid for cid, label in clips if label == "_silence")

for name, clip_id in [("Speech", word_id), ("Silence", silence_id)]:
    audio = get_clip(26, clip_id, fs=16000)

    packed16 = pack_int16(audio)
    restored16 = unpack_int16(packed16)

    packed8 = pack_int8(audio)
    restored8 = unpack_int8(packed8)

    print("\n", name)
    print("Original samples:", len(audio))
    print("int16 bytes:", len(packed16))
    print("int8 bytes:", len(packed8))
    print("int16 SQNR:", calculate_sqnr(audio, restored16), "dB")
    print("int8 SQNR:", calculate_sqnr(audio, restored8), "dB")

print("\nQuantisation tests completed.")
