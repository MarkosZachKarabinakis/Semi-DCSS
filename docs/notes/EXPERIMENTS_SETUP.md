# Experiments setup

## What we run

We experiment per algorithm, with all the datasets:

- emnist_balanced_digits
- emnist_mnist
- emnist_balanced_letters_A_J
- emnist_balanced_letters_K_T
- emnist_balanced_letters_U_Z

## What stays fixed

- **DCSS configurations** stay fixed.
- **Forces lambdas** stay fixed, at the values we found empirically for the fully dense matrix.

## The only variable

Per dataset, the only true variable between our experiments is the **density**.

## Random seeds

We use two separate random seeds:

- one for the neural network inits
- one for the random density

Per run, we change both.

## Runs

For each density value we make **10 runs** and keep the mean and std.

## The two ends

- **Density 1 (fully dense):** we have already run empirical experiments for this case.
- **Density 0:** from the formulas, this case should degrade back to DCSS.
