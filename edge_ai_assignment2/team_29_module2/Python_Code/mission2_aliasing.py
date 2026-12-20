
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import resample_poly

# Generate a 48 kHz test signal
fs = 48000
duration = 0.05
t = np.arange(int(fs * duration)) / fs

# 1 kHz signal + 10 kHz signal
audio = (
    0.6 * np.sin(2 * np.pi * 1000 * t)
    + 0.4 * np.sin(2 * np.pi * 10000 * t)
)

# Downsample without anti-aliasing
unfiltered = audio[::6]

# Downsample with anti-aliasing
filtered = resample_poly(audio, up=1, down=6)

# Plot comparison
plt.figure(figsize=(12, 6))

plt.subplot(3, 1, 1)
plt.plot(t, audio)
plt.title("Original 48 kHz signal")
plt.xlabel("Time (seconds)")

t8 = np.arange(len(unfiltered)) / 8000

plt.subplot(3, 1, 2)
plt.plot(t8, unfiltered)
plt.title("8 kHz without anti-aliasing")
plt.xlabel("Time (seconds)")

plt.subplot(3, 1, 3)
plt.plot(t8, filtered)
plt.title("8 kHz with anti-aliasing")
plt.xlabel("Time (seconds)")

plt.tight_layout()
plt.savefig("mission2_aliasing.png", dpi=150)
plt.show()

print("Original samples:", len(audio))
print("Unfiltered 8 kHz samples:", len(unfiltered))
print("Filtered 8 kHz samples:", len(filtered))
print("Aliasing experiment completed.")
