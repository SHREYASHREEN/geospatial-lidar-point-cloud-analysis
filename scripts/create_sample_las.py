"""Create a reproducible synthetic LAS 1.2 sample for testing and demonstrations."""
from pathlib import Path
import numpy as np
import laspy

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "sample_data" / "synthetic_terrain.las"
rng = np.random.default_rng(17)
n = 2500
x = rng.uniform(0, 100, n)
y = rng.uniform(0, 100, n)
terrain = 100 + 0.025 * x + 0.018 * y + rng.normal(0, 0.08, n)
# Add elevated objects to create a simple non-ground example.
is_object = rng.random(n) < 0.18
z = terrain + np.where(is_object, rng.uniform(1.5, 12.0, n), 0.0)

header = laspy.LasHeader(point_format=3, version="1.2")
header.scales = np.array([0.01, 0.01, 0.01])
header.offsets = np.array([0.0, 0.0, 0.0])
las = laspy.LasData(header)
las.x, las.y, las.z = x, y, z
las.intensity = rng.integers(0, 5000, n, dtype=np.uint16)
las.write(OUT)
print(f"Created {OUT} with {n} synthetic points.")
