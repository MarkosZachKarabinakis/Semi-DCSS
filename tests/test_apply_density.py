import os
import sys
import torch

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from semi_dcss.constraints import Constraints

torch.set_printoptions(profile="full")

def check(original, matrix, name):
    n = matrix.shape[0]
    kept = matrix != 0
    print(name)
    print("  Symmetric:", torch.equal(matrix, matrix.T))
    print("  Diagonal is zero:", bool((matrix.diagonal() == 0).all()))
    print("  Kept pairs keep their value:", torch.equal(matrix[kept], original[kept]))
    print(f"  Kept fraction of upper-triangle pairs: {kept.triu(1).sum().item() / (n * (n - 1) / 2):.4f}")

# Small example: see which pairs are kept
labels = torch.tensor([0, 1, 2, 0, 1, 2, 0, 1]) # n, type tensor
original = Constraints().make_constraint_matrix(labels, optimizer_version=True)
matrix = Constraints().apply_density(original.clone(), density=0.5, seed=0)

print("Labels:", labels)
print("Constraint matrix:")
print(original)
print("After apply_density(density=0.5, seed=0):")
print(matrix)
check(original, matrix, "Small example, density=0.5:")

# Bigger example: kept fraction close to the target, several chunks
torch.manual_seed(0)
labels = torch.randint(0, 10, (3000,))
original = Constraints().make_constraint_matrix(labels, optimizer_version=True)
for density in [0.0, 0.1, 0.5, 1.0]:
    matrix = Constraints().apply_density(original.clone(), density=density, seed=0, chunk_size=256)
    check(original, matrix, f"3000 points, density={density}, chunk_size=256 (12 chunks):")
print("density=1.0 leaves the matrix unchanged:", torch.equal(Constraints().apply_density(original.clone(), density=1.0, seed=0), original))

# Same seed gives the same matrix, a different seed a different one
a = Constraints().apply_density(original.clone(), density=0.3, seed=1)
b = Constraints().apply_density(original.clone(), density=0.3, seed=1)
c = Constraints().apply_density(original.clone(), density=0.3, seed=2)
print("Same seed gives the same matrix:", torch.equal(a, b))
print("Different seed gives a different matrix:", not torch.equal(a, c))

# In place: returns the same tensor it was given
m = original.clone()
print("Works in place:", Constraints().apply_density(m, density=0.3, seed=0) is m)

# The global random stream (notebook seed) is untouched
torch.manual_seed(6)
expected = torch.rand(3)
torch.manual_seed(6)
Constraints().apply_density(original.clone(), density=0.3, seed=0)
print("Global random stream untouched:", torch.equal(expected, torch.rand(3)))

# density outside 0..1 is refused
try:
    Constraints().apply_density(original.clone(), density=1.5)
    print("density=1.5 refused: False")
except ValueError as e:
    print("density=1.5 refused: True ->", e)

# Same checks on the GPU, if there is one
if torch.cuda.is_available():
    original_gpu = original.to("cuda")
    matrix_gpu = Constraints().apply_density(original_gpu.clone(), density=0.1, seed=0, chunk_size=256)
    check(original_gpu, matrix_gpu, "GPU, 3000 points, density=0.1, chunk_size=256:")
else:
    print("No GPU: GPU check skipped")
