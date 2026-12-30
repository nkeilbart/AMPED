# Symmetry

A symmetry operation moves every atom of the crystal onto an atom of the same species. In
fractional coordinates it reads

$$\mathbf x' = R\,\mathbf x + \mathbf t,$$

with $R$ a matrix of integers and $\mathbf t$ a fraction of the lattice vectors. $\mathbf t$ depends on
where the origin is. For many crystals it is zero for every $R$ if the origin is chosen well; with
screw axes and glide planes, as in diamond, it cannot be.

## Finding the operations

1. Every $R$ is found that keeps the lengths of the lattice vectors and the angles between them:
   between 2 and 48 matrices.
2. For each $R$, one atom of the rarest species must land on an atom of that species. Each such
   atom gives one $\mathbf t$ to try. The shortest that also moves all other atoms onto atoms is
   kept. Positions may be off by $10^{-5}$ of a lattice vector.
3. The rotations must form a group: two of them, one after the other, make a third of the set. If
   atoms are off by about the tolerance, some rotations pass and others of the same group do not,
   and an average over them would be wrong. The tolerance is then halved until the rest is a group.

One operation is kept for each $R$. If the cell is a multiple of a smaller one, the translations of
the smaller cell are symmetries too, but they are not used.

Code: [`symmetry/operations.cpp`](https://github.com/nkeilbart/AMPED/blob/main/src/amped/symmetry/operations.cpp).

## Fewer k-points

The bands at $\mathbf k$ and at its image $R^T\mathbf k$ have the same energies. Without magnetism the
same holds for $\mathbf k$ and $-\mathbf k$, by time reversal. So one k-point of each set of images
is computed, with the weight of the whole set. For silicon a grid of 4 x 4 x 4 k-points leaves 8 of
64.

Code: [`symmetry/irreducible_kpoints.cpp`](https://github.com/nkeilbart/AMPED/blob/main/src/amped/symmetry/irreducible_kpoints.cpp).

## The density

The density of the bands at the remaining k-points lacks the images. The full density is the
average over the $N$ operations,

$$n_s(\mathbf x) = \frac1N\sum_{R,\mathbf t} n(R\mathbf x+\mathbf t), \qquad
n_s(\mathbf m) = \frac1N\sum_{R,\mathbf t} n(\mathbf m')\,e^{2\pi i\,\mathbf m'\cdot\mathbf t},
\quad \mathbf m' = R^{-T}\mathbf m,$$

where $\mathbf m$ are the Miller indices of $\mathbf G$. The second form is used. It is exact also
where $\mathbf t$ does not fall on a point of the grid.

In the program this is one member of the `PhysicalSystem`: with a `symmetrizer`, the output density of
every iteration is averaged.

Code: [`symmetry/density_symmetrizer.cpp`](https://github.com/nkeilbart/AMPED/blob/main/src/amped/symmetry/density_symmetrizer.cpp).

## Limits

- The grid of k-points should have the symmetry of the crystal, such as 4 x 4 x 4 for a cubic one. If
  not, the reduced set stands for the grid together with its images, which is a different sampling
  than the grid alone.

- A set of degenerate bands that is only partly filled does not have the symmetry of the crystal. It
  needs fractional occupations.
- The FFT grid should itself have the symmetry, that is, the same number of points along lattice
  vectors that are equivalent. The exchange-correlation energy, a sum over the points, is
  slightly less symmetric otherwise.
