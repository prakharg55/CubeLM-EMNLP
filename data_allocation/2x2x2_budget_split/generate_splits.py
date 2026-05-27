"""
Split the 2x2x2 SFT data (D1) into pretrain:SFT ratio splits,
mirroring exactly how generate_bell_splits.py works for 3x3x3.

9 equidistant ratios (0/8 through 8/8):
  0/8 = 0.000 -> no split needed (full D1 for SFT)
  1/8 = 0.125 -> 12% pretrain, 88% SFT
  2/8 = 0.250 -> 25% pretrain, 75% SFT
  3/8 = 0.375 -> 38% pretrain, 62% SFT
  4/8 = 0.500 -> 50% pretrain, 50% SFT
  5/8 = 0.625 -> 62% pretrain, 38% SFT
  6/8 = 0.750 -> 75% pretrain, 25% SFT
  7/8 = 0.875 -> 88% pretrain, 12% SFT
  8/8 = 1.000 -> full D1 for pretrain only (no SFT)
"""
import csv
import random

inp = "${DATA_ROOT}/gpt2/data222_complete_faces_threshold_2_train_2starts_new_split_sft.csv"

random.seed(55)

with open(inp, "r", newline="") as f:
    rows = list(csv.reader(f))

header, data = rows[0], rows[1:]
n = len(data)
print(f"Original data lines: {n}")

# 7 intermediate ratios (1/8 through 7/8).
# 0/8 and 8/8 use the full file directly, no split needed.
for k_num in range(1, 8):
    ratio = k_num / 8.0
    label = f"{k_num}of8"
    out_a = f"{inp[:-4]}_{label}_pt1.csv"
    out_b = f"{inp[:-4]}_{label}_pt2.csv"

    k = int(round(ratio * n))
    idx_a = set(random.sample(range(n), k))

    count_a = 0
    count_b = 0

    with open(out_a, "w", newline="") as fa, open(out_b, "w", newline="") as fb:
        wa, wb = csv.writer(fa), csv.writer(fb)
        wa.writerow(header)
        wb.writerow(header)
        for i, row in enumerate(data):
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
