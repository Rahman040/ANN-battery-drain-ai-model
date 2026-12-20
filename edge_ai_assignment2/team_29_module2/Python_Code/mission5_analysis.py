
import numpy as np
import csv
from team_audio import clip_list

clips = clip_list(26)

files = [
    "mission5_int16_S1.npz",
    "mission5_int8_S1.npz",
    "mission5_int8_S05.npz",
    "mission5_int16_8k_unfiltered.npz",
]

with open("mission5_error_analysis.csv", "w", newline="") as csvfile:
    writer = csv.writer(csvfile)
    writer.writerow([
        "Configuration", "Group", "Name",
        "Mean absolute error dB", "Maximum absolute error dB"
    ])

    for filename in files:
        data = np.load(filename)

        diff = data["diff_total"]
        first = data["first_sample"]

        if "8k" in filename:
            fs = 8000
            win = 240
        else:
            fs = 16000
            win = 480

        absdiff = np.abs(diff)
        config = filename.replace("mission5_", "").replace(".npz", "")

        print("\n" + "=" * 65)
        print(config)
        print("=" * 65)

        print(
            "Overall mean error:",
            round(float(absdiff.mean()), 6), "dB"
        )
        print(
            "Overall maximum error:",
            round(float(absdiff.max()), 6), "dB"
        )

        writer.writerow([
            config, "Overall", "All bands/classes",
            float(absdiff.mean()), float(absdiff.max())
        ])

        # Per Mel band.
        print("\nPer-band errors:")
        for band in range(absdiff.shape[1]):
            values = absdiff[:, band]
            mean_error = float(values.mean())
            max_error = float(values.max())

            print(
                f"Band {band:02d}: "
                f"mean={mean_error:.6f} dB, "
                f"max={max_error:.6f} dB"
            )

            writer.writerow([
                config, "Band", band,
                mean_error, max_error
            ])

        # Per class. Exclude frames crossing clip boundaries.
        print("\nPer-class errors:")

        for clip_index, (clip_id, label) in enumerate(clips):
            mask = (
                (first >= clip_index * fs) &
                (first + win <= (clip_index + 1) * fs)
            )

            if not np.any(mask):
                continue

            # Gather all frames belonging to this clip.
            clip_error = absdiff[mask]
            clip_mean = float(clip_error.mean())
            clip_max = float(clip_error.max())

            writer.writerow([
                config, "Clip", f"{label}:{clip_id}",
                clip_mean, clip_max
            ])

        # Aggregate all clips belonging to each class.
        for label in sorted(set(x[1] for x in clips)):
            clip_indices = [
                i for i, (_, lab) in enumerate(clips)
                if lab == label
            ]

            class_masks = []
            for i in clip_indices:
                class_masks.append(
                    (first >= i * fs) &
                    (first + win <= (i + 1) * fs)
                )

            mask = np.logical_or.reduce(class_masks)

            if not np.any(mask):
                continue

            values = absdiff[mask]
            mean_error = float(values.mean())
            max_error = float(values.max())

            print(
                f"{label:10s}: "
                f"mean={mean_error:.6f} dB, "
                f"max={max_error:.6f} dB"
            )

            writer.writerow([
                config, "Class", label,
                mean_error, max_error
            ])

print("\nSaved mission5_error_analysis.csv")


