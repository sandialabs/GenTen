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


// CUDA implementation of Genten::Blas using cuBLAS and cuSOLVER.  Included
// by Genten_Blas.hpp.

#pragma once

#include <cuComplex.h>

#include "Genten_CublasHandle.hpp"
#include "Genten_CusolverHandle.hpp"

namespace Genten {
  namespace Impl {
    namespace CudaBlas {

      // Native cuBLAS type corresponding to each scalar type
      template <typename T> struct NativeType { using type = T; };
      template <> struct NativeType< Kokkos::complex<float> > {
        using type = cuComplex;
      };
      template <> struct NativeType< Kokkos::complex<double> > {
        using type = cuDoubleComplex;
      };

      template <typename T>
      auto native(T* p) { return reinterpret_cast<typename NativeType<T>::type*>(p); }
      template <typename T>
      auto native(const T* p) { return reinterpret_cast<const typename NativeType<T>::type*>(p); }

      template <typename Scalar>
      cublasOperation_t op(const BlasOp o) {
        if (o == BlasOp::NoTrans) return CUBLAS_OP_N;
        if (o == BlasOp::Trans) return CUBLAS_OP_T;
        return is_complex_v<Scalar> ? CUBLAS_OP_C : CUBLAS_OP_T;
      }

      inline cublasFillMode_t fill(const UploType uplo) {
        return uplo == Upper ? CUBLAS_FILL_MODE_UPPER : CUBLAS_FILL_MODE_LOWER;
      }

      // Overloads selecting the cuBLAS/cuSOLVER routine for each type
#define GENTEN_CUDA_BLAS_OVERLOADS(S, R, X)                              \
      inline cublasStatus_t gemm(cublasHandle_t h, cublasOperation_t ta, \
                                 cublasOperation_t tb, int m, int n, int k, \
                                 const S* alpha, const S* A, int lda,   \
                                 const S* B, int ldb, const S* beta,    \
                                 S* C, int ldc) {                       \
        return cublas##X##gemm(h, ta, tb, m, n, k, alpha, A, lda, B, ldb, \
                               beta, C, ldc);                           \
      }                                                                 \
      inline cusolverStatus_t potrf_bufferSize(cusolverDnHandle_t h,    \
                                               cublasFillMode_t uplo,   \
                                               int n, S* A, int lda,    \
                                               int* lwork) {            \
        return cusolverDn##X##potrf_bufferSize(h, uplo, n, A, lda, lwork); \
      }                                                                 \
      inline cusolverStatus_t potrf(cusolverDnHandle_t h,               \
                                    cublasFillMode_t uplo, int n, S* A, \
                                    int lda, S* work, int lwork,        \
                                    int* info) {                        \
        return cusolverDn##X##potrf(h, uplo, n, A, lda, work, lwork, info); \
      }                                                                 \
      inline cusolverStatus_t potrs(cusolverDnHandle_t h,               \
                                    cublasFillMode_t uplo, int n,       \
                                    int nrhs, const S* A, int lda, S* B, \
                                    int ldb, int* info) {               \
        return cusolverDn##X##potrs(h, uplo, n, nrhs, A, lda, B, ldb, info); \
      }                                                                 \
      inline cusolverStatus_t getrf_bufferSize(cusolverDnHandle_t h,    \
                                               int m, int n, S* A,      \
                                               int lda, int* lwork) {   \
        return cusolverDn##X##getrf_bufferSize(h, m, n, A, lda, lwork); \
      }                                                                 \
      inline cusolverStatus_t getrf(cusolverDnHandle_t h, int m, int n, \
                                    S* A, int lda, S* work, int* ipiv,  \
                                    int* info) {                        \
        return cusolverDn##X##getrf(h, m, n, A, lda, work, ipiv, info); \
      }                                                                 \
      inline cusolverStatus_t getrs(cusolverDnHandle_t h,               \
                                    cublasOperation_t trans, int n,     \
                                    int nrhs, const S* A, int lda,      \
                                    const int* ipiv, S* B, int ldb,     \
                                    int* info) {                        \
        return cusolverDn##X##getrs(h, trans, n, nrhs, A, lda, ipiv, B, ldb, \
                                    info);                              \
      }

      GENTEN_CUDA_BLAS_OVERLOADS(float, float, S)
      GENTEN_CUDA_BLAS_OVERLOADS(double, double, D)
      GENTEN_CUDA_BLAS_OVERLOADS(cuComplex, float, C)
      GENTEN_CUDA_BLAS_OVERLOADS(cuDoubleComplex, double, Z)
#undef GENTEN_CUDA_BLAS_OVERLOADS

      // syrk for real types and herk for complex
      inline cublasStatus_t herk(cublasHandle_t h, cublasFillMode_t uplo,
                                 cublasOperation_t trans, int n, int k,
                                 const float* alpha, const float* A, int lda,
                                 const float* beta, float* C, int ldc) {
        return cublasSsyrk(h, uplo, trans, n, k, alpha, A, lda, beta, C, ldc);
      }
      inline cublasStatus_t herk(cublasHandle_t h, cublasFillMode_t uplo,
                                 cublasOperation_t trans, int n, int k,
                                 const double* alpha, const double* A, int lda,
                                 const double* beta, double* C, int ldc) {
        return cublasDsyrk(h, uplo, trans, n, k, alpha, A, lda, beta, C, ldc);
      }
      inline cublasStatus_t herk(cublasHandle_t h, cublasFillMode_t uplo,
                                 cublasOperation_t trans, int n, int k,
                                 const float* alpha, const cuComplex* A,
                                 int lda, const float* beta, cuComplex* C,
                                 int ldc) {
        return cublasCherk(h, uplo, trans, n, k, alpha, A, lda, beta, C, ldc);
      }
      inline cublasStatus_t herk(cublasHandle_t h, cublasFillMode_t uplo,
                                 cublasOperation_t trans, int n, int k,
                                 const double* alpha, const cuDoubleComplex* A,
                                 int lda, const double* beta,
                                 cuDoubleComplex* C, int ldc) {
        return cublasZherk(h, uplo, trans, n, k, alpha, A, lda, beta, C, ldc);
      }

      // Copy a device info value to the host
      template <typename ExecSpace>
      int get_info(const Kokkos::View<int,ExecSpace>& info) {
        auto info_host = Kokkos::create_mirror_view(info);
        Kokkos::deep_copy(info_host, info);
        return info_host();
      }

    }
  }

  template <typename Scalar, typename ExecSpace>
  struct Blas<Scalar, ExecSpace,
              std::enable_if_t< is_cuda_space<ExecSpace>::value > > {
    using magnitude_type = magnitude_t<Scalar>;

    static void gemm(const BlasOp transa, const BlasOp transb,
                     const ttb_indx m, const ttb_indx n, const ttb_indx k,
                     const Scalar alpha, const Scalar* A, const ttb_indx lda,
                     const Scalar* B, const ttb_indx ldb,
                     const Scalar beta, Scalar* C, const ttb_indx ldc)
    {
      using namespace Impl::CudaBlas;
      cublasStatus_t status = Impl::CudaBlas::gemm(
        CublasHandle::get(), op<Scalar>(transa), op<Scalar>(transb),
        m, n, k, native(&alpha), native(A), lda, native(B), ldb,
        native(&beta), native(C), ldc);
      Impl::blas_check(status, CUBLAS_STATUS_SUCCESS, "cublas gemm");
    }

    static void herk(const UploType uplo, const BlasOp trans,
                     const ttb_indx n, const ttb_indx k,
                     const magnitude_type alpha, const Scalar* A,
                     const ttb_indx lda, const magnitude_type beta,
                     Scalar* C, const ttb_indx ldc)
    {
      using namespace Impl::CudaBlas;
      const BlasOp tr = trans == BlasOp::NoTrans ? trans : BlasOp::ConjTrans;
      cublasStatus_t status = Impl::CudaBlas::herk(
        CublasHandle::get(), fill(uplo), op<Scalar>(tr), n, k, &alpha,
        native(A), lda, &beta, native(C), ldc);
      Impl::blas_check(status, CUBLAS_STATUS_SUCCESS, "cublas syrk/herk");
    }

    static bool posv(const UploType uplo, const ttb_indx n,
                     const ttb_indx nrhs, Scalar* A, const ttb_indx lda,
                     Scalar* B, const ttb_indx ldb)
    {
      using namespace Impl::CudaBlas;
      cusolverDnHandle_t h = CusolverHandle::get();
      int lwork = 0;
      cusolverStatus_t status =
        potrf_bufferSize(h, fill(uplo), n, native(A), lda, &lwork);
      Impl::blas_check(status, CUSOLVER_STATUS_SUCCESS,
                       "cusolverDn potrf_bufferSize");

      Kokkos::View<Scalar*,ExecSpace> work("work", lwork);
      Kokkos::View<int,ExecSpace> info("info");
      status = potrf(h, fill(uplo), n, native(A), lda, native(work.data()),
                     lwork, info.data());
      Impl::blas_check(status, CUSOLVER_STATUS_SUCCESS, "cusolverDn potrf");
      const int info_potrf = get_info(info);
      if (info_potrf < 0)
        Impl::lapack_check_info(info_potrf, "cusolverDn potrf");
      if (info_potrf > 0)
        return false; // Matrix is not positive definite

      status = potrs(h, fill(uplo), n, nrhs, native(A), lda, native(B), ldb,
                     info.data());
      Impl::blas_check(status, CUSOLVER_STATUS_SUCCESS, "cusolverDn potrs");
      Impl::lapack_check_info(get_info(info), "cusolverDn potrs");
      return true;
    }

    static void hesv(const UploType, const ttb_indx, const ttb_indx, Scalar*,
                     const ttb_indx, Scalar*, const ttb_indx)
    {
      // cusolverDn sytrs does not appear to work, and there is no hetrf/hetrs
      Impl::blas_not_available("hesv (symmetric/Hermitian indefinite solve; use '--full-gram' to enable the non-symmetric solver)", "CUDA");
    }

    static void gesv(const ttb_indx n, const ttb_indx nrhs,
                     Scalar* A, const ttb_indx lda,
                     Scalar* B, const ttb_indx ldb)
    {
      using namespace Impl::CudaBlas;
      cusolverDnHandle_t h = CusolverHandle::get();
      int lwork = 0;
      cusolverStatus_t status =
        getrf_bufferSize(h, n, n, native(A), lda, &lwork);
      Impl::blas_check(status, CUSOLVER_STATUS_SUCCESS,
                       "cusolverDn getrf_bufferSize");

      Kokkos::View<Scalar*,ExecSpace> work("work", lwork);
      Kokkos::View<int*,ExecSpace> piv("piv", n);
      Kokkos::View<int,ExecSpace> info("info");
      status = getrf(h, n, n, native(A), lda, native(work.data()), piv.data(),
                     info.data());
      Impl::blas_check(status, CUSOLVER_STATUS_SUCCESS, "cusolverDn getrf");
      Impl::lapack_check_info(get_info(info), "cusolverDn getrf");

      status = getrs(h, CUBLAS_OP_N, n, nrhs, native(A), lda, piv.data(),
                     native(B), ldb, info.data());
      Impl::blas_check(status, CUSOLVER_STATUS_SUCCESS, "cusolverDn getrs");
      Impl::lapack_check_info(get_info(info), "cusolverDn getrs");
    }

    static ttb_indx gelsy(const ttb_indx, const ttb_indx, const ttb_indx,
                          Scalar*, const ttb_indx, Scalar*, const ttb_indx,
                          const magnitude_type)
    {
      Impl::blas_not_available("gelsy (rank-deficient solve)", "CUDA");
    }

    static void heev(const char, const UploType, const ttb_indx, Scalar*,
                     const ttb_indx, magnitude_type*)
    {
      Impl::blas_not_available("heev", "CUDA");
    }
  };
}
