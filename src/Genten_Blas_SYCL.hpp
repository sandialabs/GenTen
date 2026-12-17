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


// SYCL implementation of Genten::Blas using oneMKL.  Included by
// Genten_Blas.hpp.

#pragma once

#include <complex>
#include <cstdint>

#include "oneapi/mkl.hpp"

namespace Genten {
  namespace Impl {
    namespace SyclBlas {

      // Native oneMKL type corresponding to each scalar type
      template <typename T> struct NativeType { using type = T; };
      template <typename T> struct NativeType< Kokkos::complex<T> > {
        using type = std::complex<T>;
      };

      template <typename T>
      auto native(T* p) { return reinterpret_cast<typename NativeType<T>::type*>(p); }
      template <typename T>
      auto native(const T* p) { return reinterpret_cast<const typename NativeType<T>::type*>(p); }
      template <typename T>
      auto native_value(const T& x) { return *native(&x); }

      template <typename Scalar>
      oneapi::mkl::transpose op(const BlasOp o) {
        if (o == BlasOp::NoTrans) return oneapi::mkl::transpose::nontrans;
        if (o == BlasOp::Trans) return oneapi::mkl::transpose::trans;
        return is_complex_v<Scalar> ? oneapi::mkl::transpose::conjtrans :
          oneapi::mkl::transpose::trans;
      }

      inline oneapi::mkl::uplo fill(const UploType uplo) {
        return uplo == Upper ? oneapi::mkl::uplo::upper :
          oneapi::mkl::uplo::lower;
      }

      // Check a oneMKL LAPACK exception, returning e.info() if it is
      // positive (e.g., the matrix is singular or not positive definite)
      inline std::int64_t lapack_check(oneapi::mkl::lapack::exception& e,
                                       const std::int64_t lwork,
                                       const std::string& routine) {
        if (e.info() > 0 && e.detail() == 0)
          return e.info();
        if (e.info() < 0)
          Genten::error("Error in call to " + routine + ".  Entry " + std::to_string(-e.info()) + " had an illegal value!");
        else if (e.info() == lwork && e.detail() != 0)
          Genten::error("Error in call to " + routine + ".  Scratchpad size (" + std::to_string(lwork) + ") < required size (" + std::to_string(e.detail()) + ")!");
        else
          Genten::error("Unknown error in " + routine + ".");
        return 0;
      }

    }
  }

  template <typename Scalar, typename ExecSpace>
  struct Blas<Scalar, ExecSpace,
              std::enable_if_t< is_sycl_space<ExecSpace>::value > > {
    using magnitude_type = magnitude_t<Scalar>;
    using native_type = typename Impl::SyclBlas::NativeType<Scalar>::type;

    static void gemm(const BlasOp transa, const BlasOp transb,
                     const ttb_indx m, const ttb_indx n, const ttb_indx k,
                     const Scalar alpha, const Scalar* A, const ttb_indx lda,
                     const Scalar* B, const ttb_indx ldb,
                     const Scalar beta, Scalar* C, const ttb_indx ldc)
    {
      using namespace Impl::SyclBlas;
      ExecSpace space;
      sycl::queue& q = space.sycl_queue();
      oneapi::mkl::blas::column_major::gemm(
        q, op<Scalar>(transa), op<Scalar>(transb), m, n, k,
        native_value(alpha), native(A), lda, native(B), ldb,
        native_value(beta), native(C), ldc);
    }

    static void herk(const UploType uplo, const BlasOp trans,
                     const ttb_indx n, const ttb_indx k,
                     const magnitude_type alpha, const Scalar* A,
                     const ttb_indx lda, const magnitude_type beta,
                     Scalar* C, const ttb_indx ldc)
    {
      using namespace Impl::SyclBlas;
      ExecSpace space;
      sycl::queue& q = space.sycl_queue();
      const BlasOp tr = trans == BlasOp::NoTrans ? trans : BlasOp::ConjTrans;
      if constexpr (is_complex_v<Scalar>)
        oneapi::mkl::blas::column_major::herk(
          q, fill(uplo), op<Scalar>(tr), n, k, alpha, native(A), lda, beta,
          native(C), ldc);
      else
        oneapi::mkl::blas::column_major::syrk(
          q, fill(uplo), op<Scalar>(tr), n, k, alpha, A, lda, beta, C, ldc);
    }

    static bool posv(const UploType uplo, const ttb_indx n,
                     const ttb_indx nrhs, Scalar* A, const ttb_indx lda,
                     Scalar* B, const ttb_indx ldb)
    {
      using namespace Impl::SyclBlas;
      ExecSpace space;
      sycl::queue& q = space.sycl_queue();

      const std::int64_t potrf_lwork =
        oneapi::mkl::lapack::potrf_scratchpad_size<native_type>(
          q, fill(uplo), n, lda);
      Kokkos::View<Scalar*,ExecSpace> potrf_scratch("potrf_scratchpad",
                                                    potrf_lwork);
      try {
        oneapi::mkl::lapack::potrf(
          q, fill(uplo), n, native(A), lda, native(potrf_scratch.data()),
          potrf_lwork);
      }
      catch(oneapi::mkl::lapack::exception& e) {
        if (lapack_check(e, potrf_lwork, "potrf") > 0)
          return false; // Matrix is not positive definite
      }

      const std::int64_t potrs_lwork =
        oneapi::mkl::lapack::potrs_scratchpad_size<native_type>(
          q, fill(uplo), n, nrhs, lda, ldb);
      Kokkos::View<Scalar*,ExecSpace> potrs_scratch("potrs_scratchpad",
                                                    potrs_lwork);
      try {
        oneapi::mkl::lapack::potrs(
          q, fill(uplo), n, nrhs, native(A), lda, native(B), ldb,
          native(potrs_scratch.data()), potrs_lwork);
      }
      catch(oneapi::mkl::lapack::exception& e) {
        if (lapack_check(e, potrs_lwork, "potrs") > 0)
          return false;
      }
      return true;
    }

    static void hesv(const UploType, const ttb_indx, const ttb_indx, Scalar*,
                     const ttb_indx, Scalar*, const ttb_indx)
    {
      // sytrs/hetrs are not fully implemented in oneMKL
      Impl::blas_not_available("hesv (symmetric/Hermitian indefinite solve; use '--full-gram' to enable the non-symmetric solver)", "SYCL");
    }

    static void gesv(const ttb_indx n, const ttb_indx nrhs,
                     Scalar* A, const ttb_indx lda,
                     Scalar* B, const ttb_indx ldb)
    {
      using namespace Impl::SyclBlas;
      ExecSpace space;
      sycl::queue& q = space.sycl_queue();

      const std::int64_t getrf_lwork =
        oneapi::mkl::lapack::getrf_scratchpad_size<native_type>(q, n, n, lda);
      Kokkos::View<Scalar*,ExecSpace> getrf_scratch("getrf_scratchpad",
                                                    getrf_lwork);
      Kokkos::View<std::int64_t*,ExecSpace> ipiv("getrf_ipiv", n);
      try {
        oneapi::mkl::lapack::getrf(
          q, n, n, native(A), lda, ipiv.data(), native(getrf_scratch.data()),
          getrf_lwork);
      }
      catch(oneapi::mkl::lapack::exception& e) {
        if (lapack_check(e, getrf_lwork, "getrf") > 0)
          Genten::error("Error in call to getrf.  Matrix is singular.");
      }

      const std::int64_t getrs_lwork =
        oneapi::mkl::lapack::getrs_scratchpad_size<native_type>(
          q, oneapi::mkl::transpose::nontrans, n, nrhs, lda, ldb);
      Kokkos::View<Scalar*,ExecSpace> getrs_scratch("getrs_scratchpad",
                                                    getrs_lwork);
      try {
        oneapi::mkl::lapack::getrs(
          q, oneapi::mkl::transpose::nontrans, n, nrhs, native(A), lda,
          ipiv.data(), native(B), ldb, native(getrs_scratch.data()),
          getrs_lwork);
      }
      catch(oneapi::mkl::lapack::exception& e) {
        if (lapack_check(e, getrs_lwork, "getrs") > 0)
          Genten::error("Error in call to getrs.  Matrix is singular.");
      }
    }

    static ttb_indx gelsy(const ttb_indx, const ttb_indx, const ttb_indx,
                          Scalar*, const ttb_indx, Scalar*, const ttb_indx,
                          const magnitude_type)
    {
      Impl::blas_not_available("gelsy (rank-deficient solve)", "SYCL");
    }

    static void heev(const char, const UploType, const ttb_indx, Scalar*,
                     const ttb_indx, magnitude_type*)
    {
      Impl::blas_not_available("heev", "SYCL");
    }
  };
}
