import csv
import random

def split_data():
    rows = []
    unique_eps = set()

    # Read data
    with open("data/features_labeled.csv", "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
            unique_eps.add(row['episode_id'])

    unique_eps = sorted(unique_eps, key=int)
    random.seed(42)
    random.shuffle(unique_eps)

    split_idx_1 = int(len(unique_eps) * 0.7)
    split_idx_2 = int(len(unique_eps) * 0.85)

    train_eps = set(unique_eps[:split_idx_1])
    val_eps = set(unique_eps[split_idx_1:split_idx_2])
    test_eps = set(unique_eps[split_idx_2:])

    # Write files
    def write_csv(filepath, data_rows, headers):
        with open(filepath, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=headers)
            writer.writeheader()
            writer.writerows(data_rows)

    headers = list(rows[0].keys())

    train_rows = [r for r in rows if r['episode_id'] in train_eps]
    val_rows = [r for r in rows if r['episode_id'] in val_eps]
    test_rows = [r for r in rows if r['episode_id'] in test_eps]

    write_csv("data/train.csv", train_rows, headers)
    write_csv("data/val.csv", val_rows, headers)
    write_csv("data/test_A.csv", test_rows, headers)

    print(f"Train episodes: {len(train_eps)} ({len(train_rows)} rows)")
    print(f"Val episodes: {len(val_eps)} ({len(val_rows)} rows)")
    print(f"Test episodes: {len(test_eps)} ({len(test_rows)} rows)")

if __name__ == "__main__":
    split_data()
