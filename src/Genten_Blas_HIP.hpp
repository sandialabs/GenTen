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


// HIP implementation of Genten::Blas using rocBLAS and rocSOLVER.  Included
// by Genten_Blas.hpp.

#pragma once

#include <rocblas.h>
#include <rocsolver.h>

#include "Genten_RocblasHandle.hpp"

namespace Genten {
  namespace Impl {
    namespace HipBlas {

      // Native rocBLAS type corresponding to each scalar type
      template <typename T> struct NativeType { using type = T; };
      template <> struct NativeType< Kokkos::complex<float> > {
        using type = rocblas_float_complex;
      };
      template <> struct NativeType< Kokkos::complex<double> > {
        using type = rocblas_double_complex;
      };

      template <typename T>
      auto native(T* p) { return reinterpret_cast<typename NativeType<T>::type*>(p); }
      template <typename T>
      auto native(const T* p) { return reinterpret_cast<const typename NativeType<T>::type*>(p); }

      template <typename Scalar>
      rocblas_operation op(const BlasOp o) {
        if (o == BlasOp::NoTrans) return rocblas_operation_none;
        if (o == BlasOp::Trans) return rocblas_operation_transpose;
        return is_complex_v<Scalar> ? rocblas_operation_conjugate_transpose :
          rocblas_operation_transpose;
      }

      inline rocblas_fill fill(const UploType uplo) {
        return uplo == Upper ? rocblas_fill_upper : rocblas_fill_lower;
      }

      // Overloads selecting the rocBLAS/rocSOLVER routine for each type
#define GENTEN_HIP_BLAS_OVERLOADS(S, x)                                 \
      inline rocblas_status gemm(rocblas_handle h, rocblas_operation ta, \
                                 rocblas_operation tb, rocblas_int m,   \
                                 rocblas_int n, rocblas_int k,          \
                                 const S* alpha, const S* A,            \
                                 rocblas_int lda, const S* B,           \
                                 rocblas_int ldb, const S* beta, S* C,  \
                                 rocblas_int ldc) {                     \
        return rocblas_##x##gemm(h, ta, tb, m, n, k, alpha, A, lda, B, ldb, \
                                 beta, C, ldc);                         \
      }                                                                 \
      inline rocblas_status potrf(rocblas_handle h, rocblas_fill uplo,  \
                                  rocblas_int n, S* A, rocblas_int lda, \
                                  rocblas_int* info) {                  \
        return rocsolver_##x##potrf(h, uplo, n, A, lda, info);          \
      }                                                                 \
      inline rocblas_status potrs(rocblas_handle h, rocblas_fill uplo,  \
                                  rocblas_int n, rocblas_int nrhs, S* A, \
                                  rocblas_int lda, S* B, rocblas_int ldb) { \
        return rocsolver_##x##potrs(h, uplo, n, nrhs, A, lda, B, ldb);  \
      }                                                                 \
      inline rocblas_status getrf(rocblas_handle h, rocblas_int m,      \
                                  rocblas_int n, S* A, rocblas_int lda, \
                                  rocblas_int* ipiv, rocblas_int* info) { \
        return rocsolver_##x##getrf(h, m, n, A, lda, ipiv, info);       \
      }                                                                 \
      inline rocblas_status getrs(rocblas_handle h, rocblas_operation trans, \
                                  rocblas_int n, rocblas_int nrhs, S* A, \
                                  rocblas_int lda, const rocblas_int* ipiv, \
                                  S* B, rocblas_int ldb) {              \
        return rocsolver_##x##getrs(h, trans, n, nrhs, A, lda, ipiv, B, ldb); \
      }

      GENTEN_HIP_BLAS_OVERLOADS(float, s)
      GENTEN_HIP_BLAS_OVERLOADS(double, d)
      GENTEN_HIP_BLAS_OVERLOADS(rocblas_float_complex, c)
      GENTEN_HIP_BLAS_OVERLOADS(rocblas_double_complex, z)
#undef GENTEN_HIP_BLAS_OVERLOADS

      // syrk for real types and herk for complex
      inline rocblas_status herk(rocblas_handle h, rocblas_fill uplo,
                                 rocblas_operation trans, rocblas_int n,
                                 rocblas_int k, const float* alpha,
                                 const float* A, rocblas_int lda,
                                 const float* beta, float* C,
                                 rocblas_int ldc) {
        return rocblas_ssyrk(h, uplo, trans, n, k, alpha, A, lda, beta, C, ldc);
      }
      inline rocblas_status herk(rocblas_handle h, rocblas_fill uplo,
                                 rocblas_operation trans, rocblas_int n,
                                 rocblas_int k, const double* alpha,
                                 const double* A, rocblas_int lda,
                                 const double* beta, double* C,
                                 rocblas_int ldc) {
        return rocblas_dsyrk(h, uplo, trans, n, k, alpha, A, lda, beta, C, ldc);
      }
      inline rocblas_status herk(rocblas_handle h, rocblas_fill uplo,
                                 rocblas_operation trans, rocblas_int n,
                                 rocblas_int k, const float* alpha,
                                 const rocblas_float_complex* A,
                                 rocblas_int lda, const float* beta,
                                 rocblas_float_complex* C, rocblas_int ldc) {
        return rocblas_cherk(h, uplo, trans, n, k, alpha, A, lda, beta, C, ldc);
      }
      inline rocblas_status herk(rocblas_handle h, rocblas_fill uplo,
                                 rocblas_operation trans, rocblas_int n,
                                 rocblas_int k, const double* alpha,
                                 const rocblas_double_complex* A,
                                 rocblas_int lda, const double* beta,
                                 rocblas_double_complex* C, rocblas_int ldc) {
        return rocblas_zherk(h, uplo, trans, n, k, alpha, A, lda, beta, C, ldc);
      }

      // Copy a device info value to the host
      template <typename ExecSpace>
      rocblas_int get_info(const Kokkos::View<rocblas_int,ExecSpace>& info) {
        auto info_host = Kokkos::create_mirror_view(info);
        Kokkos::deep_copy(info_host, info);
        return info_host();
      }

    }
  }

  template <typename Scalar, typename ExecSpace>
  struct Blas<Scalar, ExecSpace,
              std::enable_if_t< is_hip_space<ExecSpace>::value > > {
    using magnitude_type = magnitude_t<Scalar>;

    static void gemm(const BlasOp transa, const BlasOp transb,
                     const ttb_indx m, const ttb_indx n, const ttb_indx k,
                     const Scalar alpha, const Scalar* A, const ttb_indx lda,
                     const Scalar* B, const ttb_indx ldb,
                     const Scalar beta, Scalar* C, const ttb_indx ldc)
    {
      using namespace Impl::HipBlas;
      rocblas_status status = Impl::HipBlas::gemm(
        RocblasHandle::get(), op<Scalar>(transa), op<Scalar>(transb),
        m, n, k, native(&alpha), native(A), lda, native(B), ldb,
        native(&beta), native(C), ldc);
      Impl::blas_check(status, rocblas_status_success, "rocblas gemm");
    }

    static void herk(const UploType uplo, const BlasOp trans,
                     const ttb_indx n, const ttb_indx k,
                     const magnitude_type alpha, const Scalar* A,
                     const ttb_indx lda, const magnitude_type beta,
                     Scalar* C, const ttb_indx ldc)
    {
      using namespace Impl::HipBlas;
      const BlasOp tr = trans == BlasOp::NoTrans ? trans : BlasOp::ConjTrans;
      rocblas_status status = Impl::HipBlas::herk(
        RocblasHandle::get(), fill(uplo), op<Scalar>(tr), n, k, &alpha,
        native(A), lda, &beta, native(C), ldc);
      Impl::blas_check(status, rocblas_status_success, "rocblas syrk/herk");
    }

    static bool posv(const UploType uplo, const ttb_indx n,
                     const ttb_indx nrhs, Scalar* A, const ttb_indx lda,
                     Scalar* B, const ttb_indx ldb)
    {
      using namespace Impl::HipBlas;
      rocblas_handle h = RocblasHandle::get();
      Kokkos::View<rocblas_int,ExecSpace> info("info");
      rocblas_status status = potrf(h, fill(uplo), n, native(A), lda,
                                    info.data());
      Impl::blas_check(status, rocblas_status_success, "rocsolver potrf");
      const rocblas_int info_potrf = get_info(info);
      if (info_potrf < 0)
        Impl::lapack_check_info(info_potrf, "rocsolver potrf");
      if (info_potrf > 0)
        return false; // Matrix is not positive definite

      status = potrs(h, fill(uplo), n, nrhs, native(A), lda, native(B), ldb);
      Impl::blas_check(status, rocblas_status_success, "rocsolver potrs");
      return true;
    }

    static void hesv(const UploType, const ttb_indx, const ttb_indx, Scalar*,
                     const ttb_indx, Scalar*, const ttb_indx)
    {
      // sytrs/hetrs are not implemented in rocSOLVER
      Impl::blas_not_available("hesv (symmetric/Hermitian indefinite solve; use '--full-gram' to enable the non-symmetric solver)", "HIP");
    }

    static void gesv(const ttb_indx n, const ttb_indx nrhs,
                     Scalar* A, const ttb_indx lda,
                     Scalar* B, const ttb_indx ldb)
    {
      using namespace Impl::HipBlas;
      rocblas_handle h = RocblasHandle::get();
      Kokkos::View<rocblas_int*,ExecSpace> piv("piv", n);
      Kokkos::View<rocblas_int,ExecSpace> info("info");
      rocblas_status status = getrf(h, n, n, native(A), lda, piv.data(),
                                    info.data());
      Impl::blas_check(status, rocblas_status_success, "rocsolver getrf");
      Impl::lapack_check_info(get_info(info), "rocsolver getrf");

      status = getrs(h, rocblas_operation_none, n, nrhs, native(A), lda,
                     piv.data(), native(B), ldb);
      Impl::blas_check(status, rocblas_status_success, "rocsolver getrs");
    }

    static ttb_indx gelsy(const ttb_indx, const ttb_indx, const ttb_indx,
                          Scalar*, const ttb_indx, Scalar*, const ttb_indx,
                          const magnitude_type)
    {
      Impl::blas_not_available("gelsy (rank-deficient solve)", "HIP");
    }

    static void heev(const char, const UploType, const ttb_indx, Scalar*,
                     const ttb_indx, magnitude_type*)
    {
      Impl::blas_not_available("heev", "HIP");
    }
  };
}
