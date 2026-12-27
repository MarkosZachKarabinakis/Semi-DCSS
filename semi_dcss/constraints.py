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
