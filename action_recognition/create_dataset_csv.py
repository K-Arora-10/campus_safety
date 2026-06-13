import os
import csv

def create_csv(sequences_root, out_csv):
    rows = []

    for label_name in ["fight", "normal", "unknown"]:
        class_dir = os.path.join(sequences_root, label_name)

        if not os.path.exists(class_dir):
            print(f" Missing folder: {class_dir}")
            continue

        for seq_folder in sorted(os.listdir(class_dir)):
            seq_path = os.path.join(class_dir, seq_folder)

            if os.path.isdir(seq_path):
                rows.append([seq_path, label_name])

    with open(out_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "label"])
        writer.writerows(rows)

    print(f" CSV created: {out_csv}")
    print(f" Total sequences: {len(rows)}")


if __name__ == "__main__":
    create_csv(
        sequences_root="data/processed_sequences",
        out_csv="data/dataset.csv"
    )
