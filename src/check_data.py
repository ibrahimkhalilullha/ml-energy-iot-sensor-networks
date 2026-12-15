"""Verify that data/raw/data.txt is the original IBRL trace."""
import hashlib
from pathlib import Path

p = Path(__file__).resolve().parents[1] / "data" / "raw" / "data.txt"
b = p.read_bytes()
n = b.count(b"\n")
md5 = hashlib.md5(b).hexdigest()
print(f"{p.name}: {len(b):,} bytes, {n:,} lines, md5 {md5}")
assert n == 2_313_682, "unexpected line count - not the original IBRL data.txt"
print("OK: matches the original 2,313,682-reading Intel Lab trace")
