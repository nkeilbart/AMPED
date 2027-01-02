// SPDX-License-Identifier: Apache-2.0
//
// The list of what a backend of LinearAlgebra provides: every member function, for
// every scalar type. A backend includes this at the end of its source file, after it
// has defined them all.
#pragma once

#include "amped/device/linear_algebra.hpp"

namespace amped {

// The interface is implemented for exactly these four scalar types.
#define AMPED_INSTANTIATE_LINEAR_ALGEBRA(S)                                                        \
    template void LinearAlgebra::overlap<S>(BandBlock<const S>, BandBlock<const S>,                \
                                            DenseMatrix<S>, ProductPrecision);                     \
    template void LinearAlgebra::rotate<S>(BandBlock<const S>, DenseMatrix<const S>, BandBlock<S>, \
                                           ProductPrecision);                                      \
    template void LinearAlgebra::rotate_add<S>(BandBlock<const S>, DenseMatrix<const S>,           \
                                               BandBlock<S>, ProductPrecision);                    \
    template void LinearAlgebra::overlap_each<S>(CoefficientBlock<const S>,                        \
                                                 CoefficientBlock<const S>, DenseMatrixBatch<S>,   \
                                                 ProductPrecision);                                \
    template void LinearAlgebra::rotate_each<S>(CoefficientBlock<const S>,                         \
                                                DenseMatrixBatch<const S>, CoefficientBlock<S>,    \
                                                ProductPrecision);                                 \
    template void LinearAlgebra::rotate_add_each<S>(CoefficientBlock<const S>,                     \
                                                    DenseMatrixBatch<const S>,                     \
                                                    CoefficientBlock<S>, ProductPrecision);        \
    template void LinearAlgebra::multiply_each<S>(DenseMatrixBatch<const S>,                       \
                                                  DenseMatrixBatch<const S>, DenseMatrixBatch<S>,  \
                                                  int, ProductPrecision);                          \
    template void LinearAlgebra::multiply_adjoint_each<S>(                                         \
        DenseMatrixBatch<const S>, DenseMatrixBatch<const S>, DenseMatrixBatch<S>, int,            \
        ProductPrecision);                                                                         \
    template void LinearAlgebra::cholesky<S>(DenseMatrix<S>);                                      \
    template void LinearAlgebra::cholesky_each<S>(DenseMatrixBatch<S>);                            \
    template void LinearAlgebra::solve_upper_triangular<S>(DenseMatrix<const S>, BandBlock<S>);    \
    template void LinearAlgebra::invert_upper_triangular<S>(DenseMatrix<S>);                       \
    template void LinearAlgebra::hermitian_eigensolve<S>(DenseMatrix<S>, Vector<RealOf<S>>);       \
    template void LinearAlgebra::hermitian_eigensolve_each<S>(DenseMatrixBatch<S>,                 \
                                                              VectorBatch<RealOf<S>>);

AMPED_INSTANTIATE_LINEAR_ALGEBRA(float)
AMPED_INSTANTIATE_LINEAR_ALGEBRA(double)
AMPED_INSTANTIATE_LINEAR_ALGEBRA(Complex<float>)
AMPED_INSTANTIATE_LINEAR_ALGEBRA(Complex<double>)

#undef AMPED_INSTANTIATE_LINEAR_ALGEBRA

}  // namespace amped
