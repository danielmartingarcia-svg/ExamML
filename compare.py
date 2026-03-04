import sys

# ── PUT YOUR FILE NAMES HERE ──────────────────────────────────────────────────
FILE_1 = 'predictions.txt'       # your file
FILE_2 = 'GiorgiosPredicted.txt' # colleague's file
# ─────────────────────────────────────────────────────────────────────────────

def load(path):
    with open(path) as f:
        return [line.strip() for line in f if line.strip()]

p1 = load(FILE_1)
p2 = load(FILE_2)

# Basic checks
print(f"File 1: {FILE_1} ({len(p1)} labels)")
print(f"File 2: {FILE_2} ({len(p2)} labels)")

if len(p1) != len(p2):
    print("WARNING: files have different number of lines!")
    n = min(len(p1), len(p2))
    print(f"Comparing first {n} lines only.")
    p1, p2 = p1[:n], p2[:n]
else:
    n = len(p1)

# Agreement
matches = sum(a == b for a, b in zip(p1, p2))
pct = 100 * matches / n
print(f"\nAgreement: {matches}/{n} ({pct:.2f}%)")
print(f"Disagreements: {n - matches}")

# Where they disagree
print("\n--- Disagreements (index, file1, file2) ---")
diffs = [(i+1, a, b) for i, (a, b) in enumerate(zip(p1, p2)) if a != b]
if not diffs:
    print("None! Perfect agreement.")
else:
    # Show first 20 disagreements
    for idx, a, b in diffs[:20]:
        print(f"  Line {idx:5d}:  {a:10s} vs {b:10s}")
    if len(diffs) > 20:
        print(f"  ... and {len(diffs) - 20} more")

# Breakdown: where do they disagree by class?
print("\n--- Disagreement breakdown ---")
from collections import Counter
diff_pairs = Counter((a, b) for _, a, b in diffs)
print(f"{'File1 says':>12} {'File2 says':>12} {'Count':>8}")
print("-" * 36)
for (a, b), count in sorted(diff_pairs.items(), key=lambda x: -x[1]):
    print(f"{a:>12} {b:>12} {count:>8}")

# Distribution comparison
print("\n--- Label distribution ---")
from collections import Counter
c1, c2 = Counter(p1), Counter(p2)
labels = sorted(set(p1) | set(p2))
print(f"{'Label':>12} {'File1':>8} {'File2':>8}")
print("-" * 32)
for label in labels:
    print(f"{label:>12} {c1[label]:>8} {c2[label]:>8}")
