import torch

class Constraints:

    def make_constraint_matrix(self, labels, optimizer_version=False):
        labels = labels.flatten()

        if optimizer_version:
            labels = torch.as_tensor(labels)
            n = labels.shape[0]
            constraint_matrix = torch.empty((n, n), dtype=torch.int8, device=labels.device)
            torch.eq(labels[:, None], labels[None, :], out=constraint_matrix.view(torch.bool))
            constraint_matrix.mul_(2).sub_(1)
            constraint_matrix.fill_diagonal_(0)
            return constraint_matrix

        n = labels.shape[0]
        constraint_matrix = torch.zeros((n, n))

        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                if labels[i] == labels[j]:
                    constraint_matrix[i, j] = 1
                else:
                    constraint_matrix[i, j] = -1

        return constraint_matrix

    def make_distance_matrix(self, latent):
        if latent.dim() == 1:
            latent = latent.unsqueeze(1)
        distance_matrix = torch.cdist(latent, latent, p=2)
        return torch.square(distance_matrix)

    def make_sub_matrix(self, matrix, indexes):
        return matrix[indexes][:, indexes]

    def keep_value(self, tensor, value):
        kept = torch.empty_like(tensor)
        torch.eq(tensor, value, out=kept)
        kept.mul_(value)
        return kept

    def apply_density(self, constraint_matrix, density, seed=None, chunk_size=1024):
        # Keeps each pair (i, j) of the upper triangle (j > i) with probability `density` and sets the rest to 0 (unknown pair).
        # Then copies the upper triangle into the lower one, so the matrix stays symmetric. Works in place.
        if not 0 <= density <= 1:
            raise ValueError(f"density must be between 0 and 1, got {density}")

        n = constraint_matrix.shape[0]
        device = constraint_matrix.device

        # Own random generator: the global random stream (notebook seed) is not touched
        generator = torch.Generator(device=device)
        if seed is None:
            generator.seed()
        else:
            generator.manual_seed(seed)

        # Upper triangle, in chunks of rows: rows start..stop, columns start..n
        for start in range(0, n, chunk_size):
            stop = min(start + chunk_size, n)
            block = constraint_matrix[start:stop, start:]
            upper = torch.ones(block.shape, dtype=torch.bool, device=device).triu(1)
            unknown = torch.rand(block.shape, generator=generator, device=device) >= density
            block[upper & unknown] = 0

        # Lower triangle = transposed upper triangle, in the same chunks
        for start in range(0, n, chunk_size):
            stop = min(start + chunk_size, n)
            constraint_matrix[start:stop, :start] = constraint_matrix[:start, start:stop].T
            block = constraint_matrix[start:stop, start:stop]
            block.copy_(block.triu(1) + block.triu(1).T)

        return constraint_matrix
