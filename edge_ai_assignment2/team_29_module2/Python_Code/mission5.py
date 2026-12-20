
import numpy as np
import matplotlib.pyplot as plt
from team_audio import clip_list, get_clip
from board_link import Board

TEAM = 29
WIN16 = 480
HOP16 = 320
NFFT16 = 512

WIN8 = 240
HOP8 = 160
NFFT8 = 256

MELS = 40
PORT = "COM9"
BAUD = 2000000


def numpy_features(x, fs, win, hop, nfft):
    window = np.hanning(win).astype(np.float32)

    mel_edges = np.linspace(
        2595 * np.log10(1 + 20 / 700),
        2595 * np.log10(1 + (fs / 2) / 700),
        MELS + 2
    )
    hz = 700 * (10 ** (mel_edges / 2595) - 1)
    freqs = np.arange(nfft // 2 + 1) * fs / nfft

    weights = np.zeros((MELS, len(freqs)), np.float32)

    for m in range(MELS):
        lo, ce, hi = hz[m:m + 3]
        for k, f in enumerate(freqs):
            if f > lo and f <= ce:
                weights[m, k] = (f - lo) / (ce - lo)
            elif f > ce and f < hi:
                weights[m, k] = (hi - f) / (hi - ce)

    frames = []
    for start in range(0, len(x) - win + 1, hop):
        frame = x[start:start + win] * window
        spec = np.fft.rfft(frame, n=nfft)
        power = (np.abs(spec) ** 2) / nfft
        mel = weights @ power
        frames.append(10 * np.log10(np.maximum(mel, 1e-10)))

    return np.asarray(frames, dtype=np.float32)


def quantise(x, bits, scale):
    levels = 2 ** (bits - 1) - 1

    q = np.clip(
        np.round(x / scale * levels),
        -2 ** (bits - 1),
        levels
    )

    if bits == 16:
        return q.astype("<i2"), (q / levels * scale).astype(np.float32)

    return q.astype(np.int8), (q / levels * scale).astype(np.float32)


def nearest_centroid(train_x, train_y, test_x):
    mean = train_x.mean(axis=0)
    std = train_x.std(axis=0)
    std[std < 1e-8] = 1.0

    tx = (train_x - mean) / std
    vx = (test_x - mean) / std

    classes = np.unique(train_y)

    centres = np.array([
        tx[train_y == c].mean(axis=0)
        for c in classes
    ])

    distances = (
        (vx[:, None, :] - centres[None, :, :]) ** 2
    ).sum(axis=2)

    return classes[np.argmin(distances, axis=1)]


def clip_vectors(features, first_samples, clips, fs, win):
    vectors = []
    labels = []
    ids = []

    for i, (clip_id, label) in enumerate(clips):
        mask = (
            (first_samples >= i * fs) &
            (first_samples + win <= (i + 1) * fs)
        )

        f = features[mask]

        if len(f) == 0:
            continue

        vector = np.concatenate([
            f.mean(axis=0),
            f.std(axis=0)
        ])

        vectors.append(vector)
        labels.append(label)
        ids.append(i)

    return (
        np.asarray(vectors),
        np.asarray(labels),
        np.asarray(ids)
    )


def main():
    clips = clip_list(TEAM)

    print("Loading all 144 clips...")

    x16 = [
        get_clip(TEAM, c, fs=16000, antialias=True)
        for c, label in clips
    ]

    x8_filtered = [
        get_clip(TEAM, c, fs=8000, antialias=True)
        for c, label in clips
    ]

    x8_unfiltered = [
        get_clip(TEAM, c, fs=8000, antialias=False)
        for c, label in clips
    ]

    configurations = [
        ("int16_S1", 16000, 16, 1.0,
         x16, WIN16, HOP16, NFFT16),

        ("int8_S1", 16000, 8, 1.0,
         x16, WIN16, HOP16, NFFT16),

        ("int8_S05", 16000, 8, 0.5,
         x16, WIN16, HOP16, NFFT16),

        ("int16_8k_unfiltered", 8000, 16, 1.0,
         x8_unfiltered, WIN8, HOP8, NFFT8),
    ]

    results = {}

    b = Board(PORT, baud=BAUD)

    try:
        for name, fs, bits, scale, audio, win, hop, nfft in configurations:

            print("\nRunning", name)

            x = np.concatenate(audio).astype(np.float32)

            q, xq = quantise(x, bits, scale)

            fmt = "i16" if bits == 16 else "i8"
            payload = q.tobytes()

            board_result = b.stream(
                payload,
                fs=fs,
                fmt=fmt,
                scale=scale,
                win=win,
                hop=hop,
                nfft=nfft,
                mels=MELS,
                mfcc=0,
                feat=True,
                store="none",
                speed=6.0,
                samples_per_packet=320
            )

            # NumPy reference on the exact quantised samples.
            ref_same = numpy_features(xq, fs, win, hop, nfft)

            # Original float32 reference.
            if fs == 16000:
                original = np.concatenate(x16)
            else:
                original = np.concatenate(x8_filtered)

            ref_original = numpy_features(
                original, fs, win, hop, nfft
            )

            board_features = board_result["features"]

            n = min(
                len(board_features),
                len(ref_same),
                len(ref_original)
            )

            board_features = board_features[:n]
            ref_same = ref_same[:n]
            ref_original = ref_original[:n]

            diff_quant = board_features - ref_same
            diff_total = board_features - ref_original

            print("Board shape:", board_features.shape)
            print("Expected:", board_result["expected_features"])
            print("Lost:", board_result["lost_features"])
            print("CRC:", board_result["bad_crc_back"])

            print(
                "Mean board vs same quantised NumPy:",
                float(np.mean(np.abs(diff_quant)))
            )

            print(
                "Max board vs same quantised NumPy:",
                float(np.max(np.abs(diff_quant)))
            )

            print(
                "Mean board vs original laptop:",
                float(np.mean(np.abs(diff_total)))
            )

            print(
                "Max board vs original laptop:",
                float(np.max(np.abs(diff_total)))
            )

            print(
                "Board compute mean us:",
                float(np.mean(board_result["compute_us"]))
            )

            first = board_result["first_sample"][:n]

            # Store all output for later analysis.
            results[name] = {
                "board": board_features,
                "reference": ref_same,
                "original": ref_original,
                "first_sample": first,
                "board_result": board_result,
                "diff_quant": diff_quant,
                "diff_total": diff_total,
                "fs": fs,
                "win": win,
                "hop": hop,
                "nfft": nfft
            }

            np.savez_compressed(
                "mission5_" + name + ".npz",
                board=board_features,
                reference=ref_same,
                original=ref_original,
                first_sample=first,
                diff_quant=diff_quant,
                diff_total=diff_total
            )

            # Heatmap of difference against original laptop features.
            plt.figure(figsize=(12, 5))

            plt.imshow(
                diff_total.T,
                aspect="auto",
                origin="lower",
                interpolation="nearest"
            )

            plt.colorbar(
                label="Board - original laptop (dB)"
            )

            plt.xlabel("Frame")
            plt.ylabel("Mel band")
            plt.title(name + " feature difference")
            plt.tight_layout()

            plt.savefig(
                "mission5_" + name + "_heatmap.png",
                dpi=160
            )

            plt.close()

    finally:
        b.close()

    # -------------------------------------------------
    # Nearest-centroid classification
    # -------------------------------------------------

    print("\nNearest-centroid classification")

    for name, res in results.items():

        fs = res["fs"]
        win = res["win"]
        hop = res["hop"]
        nfft = res["nfft"]

        if fs == 16000:
            laptop_audio = np.concatenate(x16)
        else:
            laptop_audio = np.concatenate(x8_filtered)

        laptop_features = numpy_features(
            laptop_audio, fs, win, hop, nfft
        )

        first = res["first_sample"]

        board_vectors, board_labels, board_ids = clip_vectors(
            res["board"], first, clips, fs, win
        )

        laptop_vectors, laptop_labels, laptop_ids = clip_vectors(
            laptop_features, first, clips, fs, win
        )

        common = np.intersect1d(board_ids, laptop_ids)

        bv = np.array([
            board_vectors[np.where(board_ids == i)[0][0]]
            for i in common
        ])

        lv = np.array([
            laptop_vectors[np.where(laptop_ids == i)[0][0]]
            for i in common
        ])

        labels = np.array([
            clips[int(i)][1] for i in common
        ])

        # 16 training and 8 test clips per class.
        train_mask = np.zeros(len(common), dtype=bool)
        test_mask = np.zeros(len(common), dtype=bool)

        for label in sorted(set(labels)):
            positions = np.where(labels == label)[0]

            train_mask[positions[:16]] = True
            test_mask[positions[16:24]] = True

        print("\n", name)
        print("Clips included:", len(common))
        print("Training clips:", int(train_mask.sum()))
        print("Testing clips:", int(test_mask.sum()))

        if train_mask.sum() == 0 or test_mask.sum() == 0:
            print("ERROR: insufficient clips for classification")
            continue

        pred_laptop = nearest_centroid(
            lv[train_mask],
            labels[train_mask],
            lv[test_mask]
        )

        pred_board = nearest_centroid(
            lv[train_mask],
            labels[train_mask],
            bv[test_mask]
        )

        laptop_accuracy = np.mean(
            pred_laptop == labels[test_mask]
        ) * 100

        board_accuracy = np.mean(
            pred_board == labels[test_mask]
        ) * 100

        print("Laptop accuracy:", round(float(laptop_accuracy), 2), "%")
        print("Board accuracy:", round(float(board_accuracy), 2), "%")

    print("\nMission 5 experiments finished.")
    print("Check mission5_*.npz and mission5_*_heatmap.png")


if __name__ == "__main__":
    main()
