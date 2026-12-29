# Constraint matrix: memory and density

## 1. The constraint matrix is n × n

The constraint matrix has one element for every pair of points, so it is n × n. That is a problem if we want to keep it in memory. For emnist_mnist (n = 70,000) it is 4.9 billion elements.

**Decision:** we keep its values as `int8`, 1 byte per element. The values are only +1, −1 and 0, so `int8` is enough. For emnist_mnist that is 4.9 GB.

Code: `semi_dcss/constraints.py:11`

## 2. Density

Density decides how many pairs we keep. The rest are set to 0 (pair unknown).

### The process

The matrix is processed one block at a time:

1. **Pick a block.** Take the block of rows and columns we will process.
2. **Find the valid elements.** In that block, find which elements are actually valid to process, based on their position relative to the main diagonal: only the ones above it (the upper triangle).
3. **Draw a number per element.** In the block, give each element a random number and keep it with probability = density. Each element is kept or dropped by its own independent trial.

At the end, the lower triangle is copied from the upper one, so the matrix stays symmetric.

Code: `Constraints.apply_density`, `semi_dcss/constraints.py:46`

### Why this method

This method was preferred because of the computational nature of the problem.

To keep **exactly** X% of the pairs, we would have to put all the pairs we work with in a list and shuffle it. On emnist_mnist that is about 2.45 billion pairs. Each entry in the list is a pair number up to 2.45 billion, so it needs 8 bytes (`int64`). The list alone would take about 19.6 GB of memory.
