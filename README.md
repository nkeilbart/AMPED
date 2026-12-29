# AMPED

**A**ccelerated **M**ixed-**P**recision **E**lectronic-structure **D**FT.

A plane-wave density functional theory code for periodic systems, written in C++
on Kokkos and designed for GPUs. It has two goals of equal weight:

1. **Speed.** Batched GPU kernels, mixed precision, and algorithms chosen for the
   hardware.
2. **Readability.** Short functions, concise files, and comments that cite the
   original papers, so that someone new can follow the flow of the code.

## Status

No code in this branch yet: it arrives in a series of pull requests, one part at
a time. The design and the build order are in [docs/design.md](docs/design.md).

## Scope

| In scope | Out of scope |
|---|---|
| Periodic solids, from small cells with many k-points to large supercells | Gaussian basis sets |
| Norm-conserving, ultrasoft and PAW pseudopotentials (UPF) | Linear-scaling methods |
| GGA, meta-GGA and hybrid functionals | Distributing one k-point's FFT across nodes |
| Single node, one or more GPUs | |

## License

Apache License 2.0, see [LICENSE](LICENSE).
