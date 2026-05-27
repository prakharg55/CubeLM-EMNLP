"""
Split the full 3x3x3 uniform training data (dist 1-20, 3.6M) into D1 and D2 (50/50),
matching the workshop paper's data split for the Figure 4 experiment.

D1 is used for SFT/Joint training.
D2 is used for GRPO post-training.
Pretraining uses D1∪D2 (full data) with random moves — it's "free" (not split from SFT budget).

Uses seed 55 for splitting (matches all other pipelines).
"""
import csv
import random

random.seed(55)

inp = "${DATA_ROOT}/3x3x3_data/claude_data333_complete_faces_train_3_150starts_uniform_split.csv"

with open(inp, "r", newline="") as f:
    rows = list(csv.reader(f))

header, data = rows[0], rows[1:]
n = len(data)
print(f"Total training data: {n}")

# Split 50/50 into D1 (SFT) and D2 (GRPO)
d1_path = inp.replace("_split.csv", "_split_d1.csv")
d2_path = inp.replace("_split.csv", "_split_d2.csv")

k_half = int(round(0.5 * n))
idx_d1 = set(random.sample(range(n), k_half))

count_d1 = 0
count_d2 = 0
with open(d1_path, "w", newline="") as f1, open(d2_path, "w", newline="") as f2:
    w1, w2 = csv.writer(f1), csv.writer(f2)
    w1.writerow(header)
    w2.writerow(header)
    for i, row in enumerate(data):
        if i in idx_d1:
            w1.writerow(row)
            count_d1 += 1
        else:
            w2.writerow(row)
            count_d2 += 1

print(f"D1 (SFT/Joint): {count_d1} -> {d1_path}")
print(f"D2 (GRPO):      {count_d2} -> {d2_path}")
print(f"\nPretraining uses full file: {inp} ({n} rows)")
