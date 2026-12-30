# AMPED

A plane-wave density functional theory code for periodic systems, written in C++ on
Kokkos and designed for GPUs. It is built for speed and for readability, equally.

The code is under construction. These pages describe what is there so far and grow
with it. The source is on [GitHub](https://github.com/nkeilbart/AMPED).

- **Using AMPED:** [building](building.md)
- **Theory:** [plane waves](theory/plane_waves.md),
  [pseudopotentials](theory/pseudopotentials.md),
  [the Hamiltonian](theory/hamiltonian.md), [the eigensolver](theory/eigensolver.md),
  [the density and its potentials](theory/density.md),
  [self-consistency and the total energy](theory/self_consistency.md),
  [symmetry](theory/symmetry.md)
- **Evidence:** [comparisons with other codes](validation.md),
  [measured performance](performance.md)
- **Development:** [design](design.md)

```{toctree}
:hidden:
:caption: Using AMPED

building
```

```{toctree}
:hidden:
:caption: Theory

theory/plane_waves
theory/pseudopotentials
theory/hamiltonian
theory/eigensolver
theory/density
theory/self_consistency
theory/symmetry
```

```{toctree}
:hidden:
:caption: Evidence

validation
performance
```

```{toctree}
:hidden:
:caption: Development

design
```
