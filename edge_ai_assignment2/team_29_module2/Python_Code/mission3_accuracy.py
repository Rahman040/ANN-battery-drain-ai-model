import numpy as np
from team_audio import get_clip
from board_link import Board

TEAM = 26
FS = 16000
WIN = 480
HOP = 320
NFFT = 512
MELS = 40

def numpy_features(x):
    window = np.hanning(WIN).astype(np.float32)
    mel_edges = np.linspace(
        2595*np.log10(1+20/700),
        2595*np.log10(1+(FS/2)/700),
        MELS+2
    )
    hz = 700*(10**(mel_edges/2595)-1)
    freqs = np.arange(NFFT//2+1)*FS/NFFT

    weights = np.zeros((MELS, len(freqs)), np.float32)
    for m in range(MELS):
        lo, ce, hi = hz[m:m+3]
        for k, f in enumerate(freqs):
            if f > lo and f <= ce:
                weights[m,k] = (f-lo)/(ce-lo)
            elif f > ce and f < hi:
                weights[m,k] = (hi-f)/(hi-ce)

    frames = []
    for start in range(0, len(x)-WIN+1, HOP):
        frame = x[start:start+WIN]*window
        spec = np.fft.rfft(frame, n=NFFT)
        power = (np.abs(spec)**2)/NFFT
        mel = weights @ power
        frames.append(10*np.log10(np.maximum(mel, 1e-10)))

    return np.asarray(frames, dtype=np.float32)

x = np.concatenate([
    get_clip(TEAM, i, fs=FS, antialias=True)
    for i in range(10)
])

payload = np.round(np.clip(x,-1,1)*32767).astype('<i2').tobytes()

# Reference uses the same int16 quantised samples sent to the board.
xq = np.frombuffer(payload, dtype='<i2').astype(np.float32)/32767.0
reference = numpy_features(xq)

b = Board('COM9', baud=921600)
try:
    r = b.stream(
        payload, fs=FS, fmt='i16', scale=1.0,
        win=WIN, hop=HOP, nfft=NFFT, mels=MELS,
        mfcc=0, feat=True, store='none',
        speed=1.0, samples_per_packet=320
    )
finally:
    b.close()

board = r['features']
print("Reference shape:", reference.shape)
print("Board shape:", board.shape)
print("Expected frames:", r['expected_features'])
print("Lost frames:", r['lost_features'])

n = min(len(reference), len(board))
if n:
    diff = np.abs(reference[:n] - board[:n])
    print("Mean absolute error dB:", float(np.mean(diff)))
    print("Maximum absolute error dB:", float(np.max(diff)))
    print("Within 0.05 dB (%):", float(100*np.mean(diff <= 0.05)))
    print("All values within 0.05 dB:", bool(np.all(diff <= 0.05)))

print("Board compute mean us:", int(np.mean(r['compute_us'])))
print("Board compute max us:", int(np.max(r['compute_us'])))
print("Board summary:", r['board'])
