
import numpy as np
from scipy.signal import resample_poly

fs = 48000
duration = 1.0
t = np.arange(fs) / fs

audio = (
    0.6 * np.sin(2 * np.pi * 1000 * t)
    + 0.4 * np.sin(2 * np.pi * 10000 * t)
)

# Downsample without filtering
unfiltered = audio[::6]

# Downsample with anti-aliasing
filtered = resample_poly(audio, 1, 6)

def amplitude_at(signal, fs, frequency):
    spectrum = np.fft.rfft(signal)
    frequencies = np.fft.rfftfreq(len(signal), 1/fs)
    index = np.argmin(np.abs(frequencies - frequency))
    return 2 * np.abs(spectrum[index]) / len(signal)

print("1 kHz amplitude without filter:",
      amplitude_at(unfiltered, 8000, 1000))

print("1 kHz amplitude with filter:",
      amplitude_at(filtered, 8000, 1000))

print("2 kHz alias amplitude without filter:",
      amplitude_at(unfiltered, 8000, 2000))

print("2 kHz alias amplitude with filter:",
      amplitude_at(filtered, 8000, 2000))
