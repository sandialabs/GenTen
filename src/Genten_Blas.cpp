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


// Host implementation of Genten::Blas using the Fortran BLAS/LAPACK API

#include <algorithm>
#include <vector>

#include "Genten_Blas.hpp"

#if defined(HAVE_MKL)
#include "oneapi/mkl.hpp"
#endif

#if defined(LAPACK_FOUND)

#ifdef HAVE_MKL
typedef MKL_INT ttb_blas_int;
#else
typedef ptrdiff_t ttb_blas_int;
#endif

// Fortran symbol names
#if defined(HAVE_BLAS_F2C)
#define GENTEN_BLAS(name) f2c_##name
#define GENTEN_LAPACK(name) name##_
#elif defined (__IBMCPP__)
#define GENTEN_BLAS(name) name
#define GENTEN_LAPACK(name) name
#else
#define GENTEN_BLAS(name) name##_
#define GENTEN_LAPACK(name) name##_
#endif

typedef Kokkos::complex<float> ttb_blas_cfloat;
typedef Kokkos::complex<double> ttb_blas_cdouble;

// Declare the BLAS/LAPACK routines for each scalar type.  The routine
// signatures only differ in the scalar type S and its real type R (and the
// extra real workspace the complex LAPACK routines need).
#define GENTEN_DECLARE_BLAS(S, R, gemm, herk, posv, hesv, gesv, gelsy, heev) \
  void GENTEN_BLAS(gemm)(const char* transa, const char* transb,       \
                         const ttb_blas_int* m, const ttb_blas_int* n,  \
                         const ttb_blas_int* k, const S* alpha,         \
                         const S* a, const ttb_blas_int* lda,           \
                         const S* b, const ttb_blas_int* ldb,           \
                         const S* beta, S* c, const ttb_blas_int* ldc); \
  void GENTEN_BLAS(herk)(const char* uplo, const char* trans,          \
                         const ttb_blas_int* n, const ttb_blas_int* k,  \
                         const R* alpha, const S* a,                    \
                         const ttb_blas_int* lda, const R* beta,        \
                         S* c, const ttb_blas_int* ldc);                \
  void GENTEN_LAPACK(posv)(const char* uplo, const ttb_blas_int* n,    \
                           const ttb_blas_int* nrhs, S* a,              \
                           const ttb_blas_int* lda, S* b,               \
                           const ttb_blas_int* ldb, ttb_blas_int* info); \
  void GENTEN_LAPACK(hesv)(const char* uplo, const ttb_blas_int* n,    \
                           const ttb_blas_int* nrhs, S* a,              \
                           const ttb_blas_int* lda, ttb_blas_int* ipiv, \
                           S* b, const ttb_blas_int* ldb, S* work,      \
                           const ttb_blas_int* lwork, ttb_blas_int* info); \
  void GENTEN_LAPACK(gesv)(const ttb_blas_int* n, const ttb_blas_int* nrhs, \
                           S* a, const ttb_blas_int* lda,               \
                           ttb_blas_int* ipiv, S* b,                    \
                           const ttb_blas_int* ldb, ttb_blas_int* info);

extern "C" {
  GENTEN_DECLARE_BLAS(float, float, sgemm, ssyrk, sposv, ssysv, sgesv,
                      sgelsy, ssyev)
  GENTEN_DECLARE_BLAS(double, double, dgemm, dsyrk, dposv, dsysv, dgesv,
                      dgelsy, dsyev)
  GENTEN_DECLARE_BLAS(ttb_blas_cfloat, float, cgemm, cherk, cposv, chesv,
                      cgesv, cgelsy, cheev)
  GENTEN_DECLARE_BLAS(ttb_blas_cdouble, double, zgemm, zherk, zposv, zhesv,
                      zgesv, zgelsy, zheev)

  // gelsy and syev/heev have extra real workspace for complex types
#define GENTEN_DECLARE_REAL_GELSY_SYEV(S, gelsy, syev)                  \
  void GENTEN_LAPACK(gelsy)(const ttb_blas_int* m, const ttb_blas_int* n, \
                            const ttb_blas_int* nrhs, S* a,             \
                            const ttb_blas_int* lda, S* b,              \
                            const ttb_blas_int* ldb, ttb_blas_int* jpvt, \
                            const S* rcond, ttb_blas_int* rank, S* work, \
                            const ttb_blas_int* lwork, ttb_blas_int* info); \
  void GENTEN_LAPACK(syev)(const char* jobz, const char* uplo,         \
                           const ttb_blas_int* n, S* a,                 \
                           const ttb_blas_int* lda, S* w, S* work,      \
                           const ttb_blas_int* lwork, ttb_blas_int* info);
#define GENTEN_DECLARE_COMPLEX_GELSY_HEEV(S, R, gelsy, heev)            \
  void GENTEN_LAPACK(gelsy)(const ttb_blas_int* m, const ttb_blas_int* n, \
                            const ttb_blas_int* nrhs, S* a,             \
                            const ttb_blas_int* lda, S* b,              \
                            const ttb_blas_int* ldb, ttb_blas_int* jpvt, \
                            const R* rcond, ttb_blas_int* rank, S* work, \
                            const ttb_blas_int* lwork, R* rwork,        \
                            ttb_blas_int* info);                        \
  void GENTEN_LAPACK(heev)(const char* jobz, const char* uplo,         \
                           const ttb_blas_int* n, S* a,                 \
                           const ttb_blas_int* lda, R* w, S* work,      \
                           const ttb_blas_int* lwork, R* rwork,         \
                           ttb_blas_int* info);

  GENTEN_DECLARE_REAL_GELSY_SYEV(float, sgelsy, ssyev)
  GENTEN_DECLARE_REAL_GELSY_SYEV(double, dgelsy, dsyev)
  GENTEN_DECLARE_COMPLEX_GELSY_HEEV(ttb_blas_cfloat, float, cgelsy, cheev)
  GENTEN_DECLARE_COMPLEX_GELSY_HEEV(ttb_blas_cdouble, double, zgelsy, zheev)
}

namespace {

  // Overloads selecting the BLAS/LAPACK routine for each scalar type
#define GENTEN_BLAS_OVERLOADS(S, R, gemm, herk, posv, hesv, gesv)          \
  inline void blas_gemm(const char* ta, const char* tb,                 \
                        const ttb_blas_int* m, const ttb_blas_int* n,   \
                        const ttb_blas_int* k, const S* alpha,          \
                        const S* a, const ttb_blas_int* lda,            \
                        const S* b, const ttb_blas_int* ldb,            \
                        const S* beta, S* c, const ttb_blas_int* ldc) { \
    GENTEN_BLAS(gemm)(ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc); \
  }                                                                     \
  inline void blas_herk(const char* uplo, const char* trans,            \
                        const ttb_blas_int* n, const ttb_blas_int* k,   \
                        const R* alpha, const S* a,                     \
                        const ttb_blas_int* lda, const R* beta,         \
                        S* c, const ttb_blas_int* ldc) {                \
    GENTEN_BLAS(herk)(uplo, trans, n, k, alpha, a, lda, beta, c, ldc);  \
  }                                                                     \
  inline void lapack_posv(const char* uplo, const ttb_blas_int* n,      \
                          const ttb_blas_int* nrhs, S* a,               \
                          const ttb_blas_int* lda, S* b,                \
                          const ttb_blas_int* ldb, ttb_blas_int* info) { \
    GENTEN_LAPACK(posv)(uplo, n, nrhs, a, lda, b, ldb, info);           \
  }                                                                     \
  inline void lapack_hesv(const char* uplo, const ttb_blas_int* n,      \
                          const ttb_blas_int* nrhs, S* a,               \
                          const ttb_blas_int* lda, ttb_blas_int* ipiv,  \
                          S* b, const ttb_blas_int* ldb, S* work,       \
                          const ttb_blas_int* lwork, ttb_blas_int* info) { \
    GENTEN_LAPACK(hesv)(uplo, n, nrhs, a, lda, ipiv, b, ldb, work, lwork, \
                        info);                                          \
  }                                                                     \
  inline void lapack_gesv(const ttb_blas_int* n, const ttb_blas_int* nrhs, \
                          S* a, const ttb_blas_int* lda,                \
                          ttb_blas_int* ipiv, S* b,                     \
                          const ttb_blas_int* ldb, ttb_blas_int* info) { \
    GENTEN_LAPACK(gesv)(n, nrhs, a, lda, ipiv, b, ldb, info);           \
  }

  GENTEN_BLAS_OVERLOADS(float, float, sgemm, ssyrk, sposv, ssysv, sgesv)
  GENTEN_BLAS_OVERLOADS(double, double, dgemm, dsyrk, dposv, dsysv, dgesv)
  GENTEN_BLAS_OVERLOADS(ttb_blas_cfloat, float, cgemm, cherk, cposv, chesv,
                        cgesv)
  GENTEN_BLAS_OVERLOADS(ttb_blas_cdouble, double, zgemm, zherk, zposv, zhesv,
                        zgesv)

  // gelsy and syev/heev, with real workspace for complex types (which is
  // ignored for real types)
#define GENTEN_REAL_GELSY_SYEV_OVERLOADS(S, gelsy, syev)                \
  inline void lapack_gelsy(const ttb_blas_int* m, const ttb_blas_int* n, \
                           const ttb_blas_int* nrhs, S* a,              \
                           const ttb_blas_int* lda, S* b,               \
                           const ttb_blas_int* ldb, ttb_blas_int* jpvt, \
                           const S* rcond, ttb_blas_int* rank, S* work, \
                           const ttb_blas_int* lwork, S* /* rwork */,   \
                           ttb_blas_int* info) {                        \
    GENTEN_LAPACK(gelsy)(m, n, nrhs, a, lda, b, ldb, jpvt, rcond, rank, \
                         work, lwork, info);                            \
  }                                                                     \
  inline void lapack_heev(const char* jobz, const char* uplo,           \
                          const ttb_blas_int* n, S* a,                  \
                          const ttb_blas_int* lda, S* w, S* work,       \
                          const ttb_blas_int* lwork, S* /* rwork */,    \
                          ttb_blas_int* info) {                         \
    GENTEN_LAPACK(syev)(jobz, uplo, n, a, lda, w, work, lwork, info);   \
  }
#define GENTEN_COMPLEX_GELSY_HEEV_OVERLOADS(S, R, gelsy, heev)          \
  inline void lapack_gelsy(const ttb_blas_int* m, const ttb_blas_int* n, \
                           const ttb_blas_int* nrhs, S* a,              \
                           const ttb_blas_int* lda, S* b,               \
                           const ttb_blas_int* ldb, ttb_blas_int* jpvt, \
                           const R* rcond, ttb_blas_int* rank, S* work, \
                           const ttb_blas_int* lwork, R* rwork,         \
                           ttb_blas_int* info) {                        \
    GENTEN_LAPACK(gelsy)(m, n, nrhs, a, lda, b, ldb, jpvt, rcond, rank, \
                         work, lwork, rwork, info);                     \
  }                                                                     \
  inline void lapack_heev(const char* jobz, const char* uplo,           \
                          const ttb_blas_int* n, S* a,                  \
                          const ttb_blas_int* lda, R* w, S* work,       \
                          const ttb_blas_int* lwork, R* rwork,          \
                          ttb_blas_int* info) {                         \
    GENTEN_LAPACK(heev)(jobz, uplo, n, a, lda, w, work, lwork, rwork, info); \
  }

  GENTEN_REAL_GELSY_SYEV_OVERLOADS(float, sgelsy, ssyev)
  GENTEN_REAL_GELSY_SYEV_OVERLOADS(double, dgelsy, dsyev)
  GENTEN_COMPLEX_GELSY_HEEV_OVERLOADS(ttb_blas_cfloat, float, cgelsy, cheev)
  GENTEN_COMPLEX_GELSY_HEEV_OVERLOADS(ttb_blas_cdouble, double, zgelsy, zheev)

  template <typename Scalar>
  char op_char(const Genten::BlasOp op) {
    if (op == Genten::BlasOp::NoTrans)
      return 'N';
    if (op == Genten::BlasOp::Trans)
      return 'T';
    return Genten::is_complex_v<Scalar> ? 'C' : 'T';
  }

  // Operation for herk/syrk, which only accepts N and C (complex) or T (real)
  template <typename Scalar>
  char herk_op_char(const Genten::BlasOp op) {
    if (op == Genten::BlasOp::NoTrans)
      return 'N';
    return Genten::is_complex_v<Scalar> ? 'C' : 'T';
  }

  char uplo_char(const Genten::UploType uplo) {
    return uplo == Genten::Upper ? 'U' : 'L';
  }

  // Size of a workspace returned by a workspace query
  template <typename Scalar>
  ttb_blas_int work_size(const Scalar& w) {
    return std::max(ttb_blas_int(1), ttb_blas_int(Genten::real(w)));
  }

}

#endif

namespace Genten {
namespace Impl {

#if !defined(LAPACK_FOUND)

  namespace {
    [[noreturn]] void no_lapack(const std::string& routine) {
      Genten::error("Genten::Blas::" + routine +
                    " - not found, must link with an LAPACK library.");
      throw std::string("unreachable");
    }
  }

  template <typename Scalar>
  void HostBlas<Scalar>::gemm(const BlasOp, const BlasOp, const ttb_indx,
                              const ttb_indx, const ttb_indx, const Scalar,
                              const Scalar*, const ttb_indx, const Scalar*,
                              const ttb_indx, const Scalar, Scalar*,
                              const ttb_indx)
  { no_lapack("gemm"); }

  template <typename Scalar>
  void HostBlas<Scalar>::herk(const UploType, const BlasOp, const ttb_indx,
                              const ttb_indx, const magnitude_type,
                              const Scalar*, const ttb_indx,
                              const magnitude_type, Scalar*, const ttb_indx)
  { no_lapack("herk"); }

  template <typename Scalar>
  bool HostBlas<Scalar>::posv(const UploType, const ttb_indx, const ttb_indx,
                              Scalar*, const ttb_indx, Scalar*,
                              const ttb_indx)
  { no_lapack("posv"); }

  template <typename Scalar>
  void HostBlas<Scalar>::hesv(const UploType, const ttb_indx, const ttb_indx,
                              Scalar*, const ttb_indx, Scalar*,
                              const ttb_indx)
  { no_lapack("hesv"); }

  template <typename Scalar>
  void HostBlas<Scalar>::gesv(const ttb_indx, const ttb_indx, Scalar*,
                              const ttb_indx, Scalar*, const ttb_indx)
  { no_lapack("gesv"); }

  template <typename Scalar>
  ttb_indx HostBlas<Scalar>::gelsy(const ttb_indx, const ttb_indx,
                                   const ttb_indx, Scalar*, const ttb_indx,
                                   Scalar*, const ttb_indx,
                                   const magnitude_type)
  { no_lapack("gelsy"); }

  template <typename Scalar>
  void HostBlas<Scalar>::heev(const char, const UploType, const ttb_indx,
                              Scalar*, const ttb_indx, magnitude_type*)
  { no_lapack("heev"); }

#else

  template <typename Scalar>
  void HostBlas<Scalar>::gemm(const BlasOp transa, const BlasOp transb,
                              const ttb_indx m, const ttb_indx n,
                              const ttb_indx k, const Scalar alpha,
                              const Scalar* A, const ttb_indx lda,
                              const Scalar* B, const ttb_indx ldb,
                              const Scalar beta, Scalar* C,
                              const ttb_indx ldc)
  {
    const char ta = op_char<Scalar>(transa);
    const char tb = op_char<Scalar>(transb);
    const ttb_blas_int m_ = m, n_ = n, k_ = k;
    const ttb_blas_int lda_ = lda, ldb_ = ldb, ldc_ = ldc;
    blas_gemm(&ta, &tb, &m_, &n_, &k_, &alpha, A, &lda_, B, &ldb_, &beta, C,
              &ldc_);
  }

  template <typename Scalar>
  void HostBlas<Scalar>::herk(const UploType uplo, const BlasOp trans,
                              const ttb_indx n, const ttb_indx k,
                              const magnitude_type alpha, const Scalar* A,
                              const ttb_indx lda, const magnitude_type beta,
                              Scalar* C, const ttb_indx ldc)
  {
    const char ul = uplo_char(uplo);
    const char tr = herk_op_char<Scalar>(trans);
    const ttb_blas_int n_ = n, k_ = k, lda_ = lda, ldc_ = ldc;
    blas_herk(&ul, &tr, &n_, &k_, &alpha, A, &lda_, &beta, C, &ldc_);
  }

  template <typename Scalar>
  bool HostBlas<Scalar>::posv(const UploType uplo, const ttb_indx n,
                              const ttb_indx nrhs, Scalar* A,
                              const ttb_indx lda, Scalar* B,
                              const ttb_indx ldb)
  {
    const char ul = uplo_char(uplo);
    const ttb_blas_int n_ = n, nrhs_ = nrhs, lda_ = lda, ldb_ = ldb;
    ttb_blas_int info = 0;
    lapack_posv(&ul, &n_, &nrhs_, A, &lda_, B, &ldb_, &info);
    if (info < 0)
      Impl::lapack_check_info(info, "posv");
    return info == 0;
  }

  template <typename Scalar>
  void HostBlas<Scalar>::hesv(const UploType uplo, const ttb_indx n,
                              const ttb_indx nrhs, Scalar* A,
                              const ttb_indx lda, Scalar* B,
                              const ttb_indx ldb)
  {
    const char ul = uplo_char(uplo);
    const ttb_blas_int n_ = n, nrhs_ = nrhs, lda_ = lda, ldb_ = ldb;
    std::vector<ttb_blas_int> ipiv(std::max(n,ttb_indx(1)));
    ttb_blas_int info = 0;

    // Workspace query
    ttb_blas_int lwork = -1;
    Scalar work_tmp = Scalar(0);
    lapack_hesv(&ul, &n_, &nrhs_, A, &lda_, ipiv.data(), B, &ldb_, &work_tmp,
                &lwork, &info);
    Impl::lapack_check_info(info, "sysv/hesv");

    lwork = work_size(work_tmp);
    std::vector<Scalar> work(lwork);
    lapack_hesv(&ul, &n_, &nrhs_, A, &lda_, ipiv.data(), B, &ldb_,
                work.data(), &lwork, &info);
    Impl::lapack_check_info(info, "sysv/hesv");
  }

  template <typename Scalar>
  void HostBlas<Scalar>::gesv(const ttb_indx n, const ttb_indx nrhs,
                              Scalar* A, const ttb_indx lda,
                              Scalar* B, const ttb_indx ldb)
  {
    const ttb_blas_int n_ = n, nrhs_ = nrhs, lda_ = lda, ldb_ = ldb;
    std::vector<ttb_blas_int> ipiv(std::max(n,ttb_indx(1)));
    ttb_blas_int info = 0;
    lapack_gesv(&n_, &nrhs_, A, &lda_, ipiv.data(), B, &ldb_, &info);
    Impl::lapack_check_info(info, "gesv");
  }

  template <typename Scalar>
  ttb_indx HostBlas<Scalar>::gelsy(const ttb_indx m, const ttb_indx n,
                                   const ttb_indx nrhs, Scalar* A,
                                   const ttb_indx lda, Scalar* B,
                                   const ttb_indx ldb,
                                   const magnitude_type rcond)
  {
    const ttb_blas_int m_ = m, n_ = n, nrhs_ = nrhs, lda_ = lda, ldb_ = ldb;
    std::vector<ttb_blas_int> jpvt(std::max(n,ttb_indx(1)), 0);
    std::vector<magnitude_type> rwork(std::max(2*n,ttb_indx(1)));
    ttb_blas_int rank = 0;
    ttb_blas_int info = 0;

    // Workspace query
    ttb_blas_int lwork = -1;
    Scalar work_tmp = Scalar(0);
    lapack_gelsy(&m_, &n_, &nrhs_, A, &lda_, B, &ldb_, jpvt.data(), &rcond,
                 &rank, &work_tmp, &lwork, rwork.data(), &info);
    Impl::lapack_check_info(info, "gelsy");

    lwork = work_size(work_tmp);
    std::vector<Scalar> work(lwork);
    lapack_gelsy(&m_, &n_, &nrhs_, A, &lda_, B, &ldb_, jpvt.data(), &rcond,
                 &rank, work.data(), &lwork, rwork.data(), &info);
    Impl::lapack_check_info(info, "gelsy");

    return ttb_indx(rank);
  }

  template <typename Scalar>
  void HostBlas<Scalar>::heev(const char jobz, const UploType uplo,
                              const ttb_indx n, Scalar* A, const ttb_indx lda,
                              magnitude_type* w)
  {
    const char ul = uplo_char(uplo);
    const ttb_blas_int n_ = n, lda_ = lda;
    std::vector<magnitude_type> rwork(std::max(3*n,ttb_indx(3))-2);
    ttb_blas_int info = 0;

    // Workspace query
    ttb_blas_int lwork = -1;
    Scalar work_tmp = Scalar(0);
    lapack_heev(&jobz, &ul, &n_, A, &lda_, w, &work_tmp, &lwork,
                rwork.data(), &info);
    Impl::lapack_check_info(info, "syev/heev");

    lwork = work_size(work_tmp);
    std::vector<Scalar> work(lwork);
    lapack_heev(&jobz, &ul, &n_, A, &lda_, w, work.data(), &lwork,
                rwork.data(), &info);
    Impl::lapack_check_info(info, "syev/heev");
  }

#endif

  template struct HostBlas<float>;
  template struct HostBlas<double>;
  template struct HostBlas< Kokkos::complex<float> >;
  template struct HostBlas< Kokkos::complex<double> >;

}
}
