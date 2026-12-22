//@HEADER
// ************************************************************************
//     Genten: Software for Generalized Tensor Decompositions
//     by Sandia National Laboratories
//
// Sandia National Laboratories is a multimission laboratory managed
// and operated by National Technology and Engineering Solutions of Sandia,
// LLC, a wholly owned subsidiary of Honeywell International, Inc., for the
// U.S. Department of Energy's National Nuclear Security Administration under
// contract DE-NA0003525.
//
// Copyright 2017 National Technology & Engineering Solutions of Sandia, LLC
// (NTESS). Under the terms of Contract DE-NA0003525 with NTESS, the U.S.
// Government retains certain rights in this software.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are
// met:
//
// 1. Redistributions of source code must retain the above copyright
// notice, this list of conditions and the following disclaimer.
//
// 2. Redistributions in binary form must reproduce the above copyright
// notice, this list of conditions and the following disclaimer in the
// documentation and/or other materials provided with the distribution.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
// "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
// LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
// A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
// HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
// SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
// LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
// DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
// THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
// (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
// OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
// ************************************************************************
//@HEADER


/*!
 * @file Genten_Blas.hpp
 * @brief BLAS/LAPACK API templated on the scalar type and execution space.
 *
 * Genten::Blas<Scalar,ExecSpace> provides the dense linear algebra GenTen
 * needs for each supported scalar type (float, double, and their
 * Kokkos::complex counterparts) and execution space, dispatching to the host
 * BLAS/LAPACK, cuBLAS/cuSOLVER, rocBLAS/rocSOLVER, or oneMKL as appropriate.
 * All matrices are column-major and must be accessible from ExecSpace.
 *
 * For complex scalar types the Hermitian variants of the symmetric routines
 * are used (e.g., herk instead of syrk, hesv instead of sysv).
 */

#pragma once

#include <sstream>
#include <string>

#include "Genten_Util.hpp"

namespace Genten {

  // Operation applied to a matrix argument
  enum class BlasOp { NoTrans, Trans, ConjTrans };

  // BLAS/LAPACK operations for scalar type Scalar in ExecSpace.  The primary
  // template is specialized for each supported architecture below (and in
  // Genten_Blas.cpp for the host).
  template <typename Scalar, typename ExecSpace, typename Enabled = void>
  struct Blas {
    using magnitude_type = magnitude_t<Scalar>;

    // C = alpha*op(A)*op(B) + beta*C, where C is m x n and op(A) is m x k
    static void gemm(const BlasOp transa, const BlasOp transb,
                     const ttb_indx m, const ttb_indx n, const ttb_indx k,
                     const Scalar alpha, const Scalar* A, const ttb_indx lda,
                     const Scalar* B, const ttb_indx ldb,
                     const Scalar beta, Scalar* C, const ttb_indx ldc);

    // C = alpha*op(A)*op(A)^H + beta*C, where C is n x n Hermitian, op(A) is
    // n x k, and only the uplo triangle of C is referenced/computed.  trans
    // is NoTrans or ConjTrans (Trans is the same as ConjTrans for real
    // types).  This is syrk for real types and herk for complex.
    static void herk(const UploType uplo, const BlasOp trans,
                     const ttb_indx n, const ttb_indx k,
                     const magnitude_type alpha, const Scalar* A,
                     const ttb_indx lda, const magnitude_type beta,
                     Scalar* C, const ttb_indx ldc);

    // Solve A*X = B for Hermitian positive definite A (n x n) using the
    // uplo triangle of A, overwriting A with its Cholesky factor and B (n x
    // nrhs) with X.  Returns false if A is not positive definite.
    static bool posv(const UploType uplo, const ttb_indx n,
                     const ttb_indx nrhs, Scalar* A, const ttb_indx lda,
                     Scalar* B, const ttb_indx ldb);

    // Solve A*X = B for Hermitian, possibly indefinite A (sysv/hesv).
    // Throws if A is singular.  Only available on the host.
    static void hesv(const UploType uplo, const ttb_indx n,
                     const ttb_indx nrhs, Scalar* A, const ttb_indx lda,
                     Scalar* B, const ttb_indx ldb);

    // Solve A*X = B for general A using an LU factorization (gesv).  Throws
    // if A is singular.
    static void gesv(const ttb_indx n, const ttb_indx nrhs,
                     Scalar* A, const ttb_indx lda,
                     Scalar* B, const ttb_indx ldb);

    // Minimum norm solution of the (possibly rank-deficient) least-squares
    // problem min ||A*X-B|| using a complete orthogonal factorization (gelsy),
    // where A is m x n and B is max(m,n) x nrhs.  Returns the effective rank
    // of A.  Only available on the host.
    static ttb_indx gelsy(const ttb_indx m, const ttb_indx n,
                          const ttb_indx nrhs, Scalar* A, const ttb_indx lda,
                          Scalar* B, const ttb_indx ldb,
                          const magnitude_type rcond);

    // Eigenvalues w (and eigenvectors if jobz == 'V', overwriting A) of
    // Hermitian A (syev/heev).  Only available on the host.
    static void heev(const char jobz, const UploType uplo, const ttb_indx n,
                     Scalar* A, const ttb_indx lda, magnitude_type* w);
  };

  namespace Impl {
    // Throw an error for an operation not available in an execution space
    [[noreturn]] inline void blas_not_available(const std::string& op,
                                                const std::string& space) {
      Genten::error("Genten::Blas::" + op + " is not available for the " +
                    space + " execution space");
      throw std::string("unreachable"); // for [[noreturn]]
    }

    // Throw an error for a failed BLAS/LAPACK call
    template <typename Status>
    void blas_check(const Status status, const Status success,
                    const char* routine) {
      if (status != success) {
        std::stringstream ss;
        ss << "Error!  " << routine << " failed with status " << status;
        Genten::error(ss.str());
      }
    }

    // Throw an error for a nonzero info returned by a LAPACK routine
    inline void lapack_check_info(const long long info, const char* routine) {
      if (info != 0) {
        std::stringstream ss;
        ss << "Error!  " << routine << " returned info = " << info;
        if (info > 0)
          ss << " (the matrix is singular)";
        Genten::error(ss.str());
      }
    }
  }

}

// The host implementation (in Genten_Blas.cpp, explicitly instantiated for
// each scalar type), shared by all host execution spaces
namespace Genten {
  namespace Impl {
    template <typename Scalar>
    struct HostBlas {
      using magnitude_type = magnitude_t<Scalar>;
      static void gemm(const BlasOp transa, const BlasOp transb,
                       const ttb_indx m, const ttb_indx n, const ttb_indx k,
                       const Scalar alpha, const Scalar* A, const ttb_indx lda,
                       const Scalar* B, const ttb_indx ldb,
                       const Scalar beta, Scalar* C, const ttb_indx ldc);
      static void herk(const UploType uplo, const BlasOp trans,
                       const ttb_indx n, const ttb_indx k,
                       const magnitude_type alpha, const Scalar* A,
                       const ttb_indx lda, const magnitude_type beta,
                       Scalar* C, const ttb_indx ldc);
      static bool posv(const UploType uplo, const ttb_indx n,
                       const ttb_indx nrhs, Scalar* A, const ttb_indx lda,
                       Scalar* B, const ttb_indx ldb);
      static void hesv(const UploType uplo, const ttb_indx n,
                       const ttb_indx nrhs, Scalar* A, const ttb_indx lda,
                       Scalar* B, const ttb_indx ldb);
      static void gesv(const ttb_indx n, const ttb_indx nrhs,
                       Scalar* A, const ttb_indx lda,
                       Scalar* B, const ttb_indx ldb);
      static ttb_indx gelsy(const ttb_indx m, const ttb_indx n,
                            const ttb_indx nrhs, Scalar* A, const ttb_indx lda,
                            Scalar* B, const ttb_indx ldb,
                            const magnitude_type rcond);
      static void heev(const char jobz, const UploType uplo, const ttb_indx n,
                       Scalar* A, const ttb_indx lda, magnitude_type* w);
    };
  }

  template <typename Scalar, typename ExecSpace>
  struct Blas<Scalar, ExecSpace,
              std::enable_if_t< is_host_space<ExecSpace>::value > > :
    public Impl::HostBlas<Scalar> {};
}

#if defined(KOKKOS_ENABLE_CUDA)
#include "Genten_Blas_Cuda.hpp"
#endif

#if defined(KOKKOS_ENABLE_HIP)
#include "Genten_Blas_HIP.hpp"
#endif

#if defined(KOKKOS_ENABLE_SYCL)
#include "Genten_Blas_SYCL.hpp"
#endif

namespace Genten {

  namespace Impl {

    // The BLAS operation to apply to a column-major matrix M so that the
    // result is op(X) (or op(X)^T if transpose_result is true), where M = X
    // if X is LayoutLeft, or M = X^T if X is LayoutRight.  If the result
    // requires conjugation without transposition, which BLAS can't do,
    // conj is set to true and the returned operation must be applied to
    // conj(M).
    template <typename Scalar, typename Layout>
    BlasOp layout_op(const BlasOp op, const bool transpose_result,
                     bool& conj) {
      // Represent op as (transpose, conjugate) flags
      bool t = op != BlasOp::NoTrans;
      const bool c = is_complex_v<Scalar> && op == BlasOp::ConjTrans;
      if (transpose_result)
        t = !t;
      if (std::is_same_v<Layout, Kokkos::LayoutRight>)
        t = !t;
      conj = !t && c;
      if (!t)
        return BlasOp::NoTrans;
      return c ? BlasOp::ConjTrans : BlasOp::Trans;
    }

    // The view type returned by maybe_conj()
    template <typename View>
    using conj_view_t =
      Kokkos::View<const typename View::non_const_value_type**,
                   typename View::array_layout, typename View::device_type>;

    // Returns A if conj is false, otherwise a conjugated copy of A (see the
    // performance note on gemm() below for when a copy is made).
    //
    // Note:  the return type must be explicit, since nvcc does not allow
    // an extended __host__ __device__ lambda (KOKKOS_LAMBDA) in a function
    // with a deduced return type.
    template <typename View>
    conj_view_t<View> maybe_conj(const View& A, const bool conj) {
      using Scalar = typename View::non_const_value_type;
      using ExecSpace = typename View::execution_space;
      using Layout = typename View::array_layout;
      using Device = typename View::device_type;
      using ConstView = conj_view_t<View>;
      if (!conj)
        return ConstView(A);
      Kokkos::View<Scalar**, Layout, Device> B(
        Kokkos::view_alloc(Kokkos::WithoutInitializing, "conj_A"),
        A.extent(0), A.extent(1));
      Kokkos::parallel_for(
        "Genten::gemm::conj",
        Kokkos::MDRangePolicy<ExecSpace,Kokkos::Rank<2>>(
          {0,0}, {A.extent(0),A.extent(1)}),
        KOKKOS_LAMBDA(const ttb_indx i, const ttb_indx j) {
          B(i,j) = ScalarTraits<Scalar>::conj(A(i,j));
        });
      return ConstView(B);
    }

    template <typename View>
    ttb_indx leading_dim(const View& v) {
      using Layout = typename View::array_layout;
      const ttb_indx ld = std::is_same_v<Layout, Kokkos::LayoutRight> ?
        v.stride(0) : v.stride(1);
      return ld > 0 ? ld : 1;
    }

  }

  // C = alpha*op(A)*op(B) + beta*C for rank-2 views A, B, C that may be
  // LayoutLeft or LayoutRight
  //
  // Performance note:  A LayoutRight matrix is passed to BLAS as its
  // (column-major) transpose, and when C is LayoutRight the product is
  // computed as C^T = op(B)^T*op(A)^T.  Each of these flips the transpose
  // flag of an operand's BLAS operation.  For complex types, if op_a (op_b)
  // is BlasOp::ConjTrans and the layout of A (B) differs from that of C, the
  // flips cancel and BLAS would have to conjugate the operand without
  // transposing it, which it can't do.  In that case only, Impl::maybe_conj()
  // allocates a conjugated copy of the operand and runs an elementwise kernel
  // to fill it (O(m*k) extra work and memory, compared to the O(m*n*k) GEMM),
  // on every call.  In all other cases (real types, NoTrans/Trans, or
  // matching layouts) the operands are passed to BLAS directly with no copy.
  //
  // With the current algorithms this situation does not arise in practice:
  // all library callers use the bool overload below (NoTrans/Trans only),
  // and the complex conjugate-transpose products (e.g., gramians) call the
  // pointer-based Blas<Scalar,ExecSpace> functions directly.  The copy path
  // is kept so that ConjTrans works for any combination of layouts for
  // future capabilities.
  template <typename ViewA, typename ViewB, typename ViewC>
  void
  gemm(const BlasOp op_a, const BlasOp op_b,
       const typename ViewC::non_const_value_type alpha,
       const ViewA& A, const ViewB& B,
       const typename ViewC::non_const_value_type beta, const ViewC& C)
  {
    using Scalar = typename ViewC::non_const_value_type;
    using ExecSpace = typename ViewC::execution_space;
    using LayoutA = typename ViewA::array_layout;
    using LayoutB = typename ViewB::array_layout;
    using LayoutC = typename ViewC::array_layout;
    GENTEN_TIME_MONITOR("GEMM");

    static_assert(std::is_same_v<typename ViewA::execution_space, ExecSpace>);
    static_assert(std::is_same_v<typename ViewB::execution_space, ExecSpace>);
    static_assert(unsigned(ViewA::rank) == 2u);
    static_assert(unsigned(ViewB::rank) == 2u);
    static_assert(unsigned(ViewC::rank) == 2u);
    static_assert(std::is_same_v<LayoutA, Kokkos::LayoutLeft> ||
                  std::is_same_v<LayoutA, Kokkos::LayoutRight>);
    static_assert(std::is_same_v<LayoutB, Kokkos::LayoutLeft> ||
                  std::is_same_v<LayoutB, Kokkos::LayoutRight>);
    static_assert(std::is_same_v<LayoutC, Kokkos::LayoutLeft> ||
                  std::is_same_v<LayoutC, Kokkos::LayoutRight>);

    const ttb_indx k =
      op_a == BlasOp::NoTrans ? A.extent(1) : A.extent(0);
    if (C.extent(0) == 0 || C.extent(1) == 0)
      return;

    using blas = Blas<Scalar,ExecSpace>;
    if constexpr (std::is_same_v<LayoutC, Kokkos::LayoutLeft>) {
      // C = alpha * op(A) * op(B) + beta * C
      bool conj_a = false, conj_b = false;
      const BlasOp oa = Impl::layout_op<Scalar,LayoutA>(op_a, false, conj_a);
      const BlasOp ob = Impl::layout_op<Scalar,LayoutB>(op_b, false, conj_b);
      const auto AA = Impl::maybe_conj(A, conj_a);
      const auto BB = Impl::maybe_conj(B, conj_b);
      blas::gemm(oa, ob, C.extent(0), C.extent(1), k,
                 alpha, AA.data(), Impl::leading_dim(AA),
                 BB.data(), Impl::leading_dim(BB),
                 beta, C.data(), Impl::leading_dim(C));
    }
    else {
      // C is stored as C^T in column-major, so compute
      // C^T = alpha * op(B)^T * op(A)^T + beta * C^T
      bool conj_a = false, conj_b = false;
      const BlasOp oa = Impl::layout_op<Scalar,LayoutA>(op_a, true, conj_a);
      const BlasOp ob = Impl::layout_op<Scalar,LayoutB>(op_b, true, conj_b);
      const auto AA = Impl::maybe_conj(A, conj_a);
      const auto BB = Impl::maybe_conj(B, conj_b);
      blas::gemm(ob, oa, C.extent(1), C.extent(0), k,
                 alpha, BB.data(), Impl::leading_dim(BB),
                 AA.data(), Impl::leading_dim(AA),
                 beta, C.data(), Impl::leading_dim(C));
    }

    Kokkos::fence();
  }

  // Same as above where trans_a/trans_b mean transpose (without conjugation
  // for complex types, use BlasOp::ConjTrans above for that)
  template <typename ViewA, typename ViewB, typename ViewC>
  void
  gemm(const bool trans_a, const bool trans_b,
       const typename ViewC::non_const_value_type alpha,
       const ViewA& A, const ViewB& B,
       const typename ViewC::non_const_value_type beta, const ViewC& C)
  {
    gemm(trans_a ? BlasOp::Trans : BlasOp::NoTrans,
         trans_b ? BlasOp::Trans : BlasOp::NoTrans,
         alpha, A, B, beta, C);
  }

}
