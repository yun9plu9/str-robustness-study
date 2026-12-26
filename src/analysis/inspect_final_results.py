from pathlib import Path
import pandas as pd

root = Path("results/statistical_analysis")

print("=" * 80)
print("STAGE 04 - RESULT INVENTORY")
print("=" * 80)

for path in sorted(root.rglob("*.csv")):
    df = pd.read_csv(
        path,
        nrows=3,
        low_memory=False,
    )

    print(f"\nFILE: {path.relative_to(root)}")
    print("COLUMNS:", ", ".join(df.columns))

print("\n" + "=" * 80)
print("AUDIT FILES")
print("=" * 80)

for path in sorted(root.rglob("*audit.json")):
    print(path.relative_to(root))

print("\n" + "=" * 80)
print("EXISTING FIGURES")
print("=" * 80)

for path in sorted(root.rglob("*.png")):
    if "original_images" not in path.parts:
        print(path.relative_to(root))

print("\nRESULT INVENTORY COMPLETED")
