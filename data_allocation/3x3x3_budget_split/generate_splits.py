"""
Split the 3x3x3 leq11 training data into D1 (pretrain+SFT) and D2 (GRPO),
then split D1 into pretrain:SFT ratio splits.

Step 1: Split full training data 50/50 into D1 and D2 (like the 2x2x2 setup)
Step 2: Split D1 at ratios 1/8 through 7/8 into pt1/pt2

Uses seed 55 for splitting (matches 2x2x2 and 3x3x3 <cluster> conventions).
"""
import csv
import random

random.seed(55)

inp = "${DATA_ROOT}/3x3x3_home/claude_data333_complete_faces_train_3_150starts_uniform_leq11_split.csv"

with open(inp, "r", newline="") as f:
    rows = list(csv.reader(f))

header, data = rows[0], rows[1:]
n = len(data)
print(f"Original data lines: {n}")

# Step 1: Split into D1 (SFT) and D2 (GRPO) -- 50/50
d1_path = inp.replace(".csv", "_sft.csv")
d2_path = inp.replace(".csv", "_grpo.csv")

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

print(f"D1 (SFT): {count_d1} -> {d1_path}")
print(f"D2 (GRPO): {count_d2} -> {d2_path}")

# Step 2: Split D1 into pretrain:SFT ratios
# Re-read D1
with open(d1_path, "r", newline="") as f:
    d1_rows = list(csv.reader(f))

d1_header, d1_data = d1_rows[0], d1_rows[1:]
n_d1 = len(d1_data)
print(f"\nD1 lines for ratio splits: {n_d1}")

for k_num in range(1, 8):
    ratio = k_num / 8.0
    label = f"{k_num}of8"
    out_a = d1_path.replace(".csv", f"_{label}_pt1.csv")
    out_b = d1_path.replace(".csv", f"_{label}_pt2.csv")

    k = int(round(ratio * n_d1))
    idx_a = set(random.sample(range(n_d1), k))

    count_a = 0
    count_b = 0

    with open(out_a, "w", newline="") as fa, open(out_b, "w", newline="") as fb:
        wa, wb = csv.writer(fa), csv.writer(fb)
        wa.writerow(d1_header)
        wb.writerow(d1_header)
        for i, row in enumerate(d1_data):
            if i in idx_a:
                wa.writerow(row)
                count_a += 1
            else:
                wb.writerow(row)
                count_b += 1

    pct = round(ratio * 100)
    print(f"Ratio {k_num}/8 (~{pct}:{100-pct}): pt1 (pretrain) = {count_a}, pt2 (SFT) = {count_b}")
    print(f"  pt1: {out_a}")
    print(f"  pt2: {out_b}")
