"""
Split D1 for the 3x3x3 "fixed SFT, varying pretrain" experiment.

Data budget (of ~1.6M uniform leq11 training data):
  - D2 (GRPO):   50% (~800K)  -- created here, fixed
  - SFT fixed:   25% (~400K)  -- always used for SFT, 3 epochs
  - PT pool:     25% (~400K)  -- take 9 fractions (0/8..8/8) for pretraining

Step 1: Split full training data 50/50 into D1 and D2
Step 2: Split D1 50/50 into SFT_fixed and PT_pool
Step 3: Take fractions 1/8..7/8 of PT_pool (0/8 = no pretrain, 8/8 = full pool)

Uses seed 55 for splitting (matches all other sweep conventions).
"""
import csv
import random

random.seed(55)

inp = "${DATA_ROOT}/3x3x3_home/claude_data333_complete_faces_train_3_150starts_uniform_leq11_split.csv"
out_base = inp.replace("_split.csv", "_fxsft")

with open(inp, "r", newline="") as f:
    rows = list(csv.reader(f))

header, data = rows[0], rows[1:]
n = len(data)
print(f"Total training data: {n}")

# Step 1: Split into D1 and D2 -- 50/50
d1_path = f"{out_base}_d1.csv"
d2_path = f"{out_base}_grpo.csv"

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

print(f"D1: {count_d1} -> {d1_path}")
print(f"D2 (GRPO): {count_d2} -> {d2_path}")

# Step 2: Split D1 50/50 into SFT_fixed and PT_pool
with open(d1_path, "r", newline="") as f:
    d1_rows = list(csv.reader(f))

d1_header, d1_data = d1_rows[0], d1_rows[1:]
n_d1 = len(d1_data)

sft_path = f"{out_base}_sft_fixed.csv"
pt_path = f"{out_base}_pt_pool.csv"

k_half_d1 = int(round(0.5 * n_d1))
idx_sft = set(random.sample(range(n_d1), k_half_d1))

count_sft = 0
count_pt = 0
with open(sft_path, "w", newline="") as fs, open(pt_path, "w", newline="") as fp:
    ws, wp = csv.writer(fs), csv.writer(fp)
    ws.writerow(d1_header)
    wp.writerow(d1_header)
    for i, row in enumerate(d1_data):
        if i in idx_sft:
            ws.writerow(row)
            count_sft += 1
        else:
            wp.writerow(row)
            count_pt += 1

print(f"\nSFT fixed: {count_sft} -> {sft_path}")
print(f"PT pool:   {count_pt} -> {pt_path}")

# Step 3: Take fractions of PT_pool
with open(pt_path, "r", newline="") as f:
    pt_rows = list(csv.reader(f))

pt_header, pt_data = pt_rows[0], pt_rows[1:]
n_pt = len(pt_data)
print(f"\nPT pool lines for fractions: {n_pt}")

for k_num in range(1, 8):
    ratio = k_num / 8.0
    label = f"{k_num}of8"
    out_frac = f"{out_base}_pt_pool_{label}.csv"

    k = int(round(ratio * n_pt))
    idx_keep = set(random.sample(range(n_pt), k))

    count = 0
    with open(out_frac, "w", newline="") as fo:
        wo = csv.writer(fo)
        wo.writerow(pt_header)
        for i, row in enumerate(pt_data):
            if i in idx_keep:
                wo.writerow(row)
                count += 1

    pct = round(ratio * 100)
    print(f"PT fraction {k_num}/8 (~{pct}%): {count} rows -> {out_frac}")

print(f"\n8/8 = full PT pool ({n_pt} rows): {pt_path}")
print(f"0/8 = no pretrain (SFT from scratch)")
