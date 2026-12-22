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

#include <Genten_Blas.hpp>

#include <cmath>
#include <random>

#include "Genten_Test_Utils.hpp"

#include <gtest/gtest.h>

namespace Genten {
namespace UnitTests {

// Genten::Blas is available for all of these scalar types, independent of
// the scalar types GenTen is instantiated on
using blas_scalar_types =
    Impl::TypeList<float, double, Kokkos::complex<float>,
                   Kokkos::complex<double>>;
using blas_test_types = typename Impl::ToGtestTypes<
    typename Impl::TestConfigs<
        blas_scalar_types,
        typename Impl::ToTypeList<genten_test_spaces>::type>::type>::type;

template <typename Config> struct TestBlas : public ::testing::Test {
  using scalar_type = typename Config::ttb_real;
  using exec_space = typename Config::exec_space;
  using mag_type = magnitude_t<scalar_type>;
  using host_matrix =
      Kokkos::View<scalar_type **, Kokkos::LayoutLeft, Kokkos::HostSpace>;

  std::mt19937 gen{12345};

  scalar_type random_scalar() {
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    if constexpr (is_complex_v<scalar_type>)
      return scalar_type(dist(gen), dist(gen));
    else
      return scalar_type(dist(gen));
  }

  host_matrix random_matrix(const ttb_indx m, const ttb_indx n) {
    host_matrix A("A", m, n);
    for (ttb_indx j = 0; j < n; ++j)
      for (ttb_indx i = 0; i < m; ++i)
        A(i, j) = random_scalar();
    return A;
  }

  // Copy a host matrix to exec_space in the given layout
  template <typename Layout = Kokkos::LayoutLeft>
  Kokkos::View<scalar_type **, Layout, exec_space>
  to_device(const host_matrix &A) {
    Kokkos::View<scalar_type **, Layout, Kokkos::HostSpace> A_layout(
        "A_layout", A.extent(0), A.extent(1));
    for (ttb_indx j = 0; j < A.extent(1); ++j)
      for (ttb_indx i = 0; i < A.extent(0); ++i)
        A_layout(i, j) = A(i, j);
    Kokkos::View<scalar_type **, Layout, exec_space> A_dev(
        "A_dev", A.extent(0), A.extent(1));
    Kokkos::deep_copy(A_dev, A_layout);
    return A_dev;
  }

  // Copy a matrix in exec_space to a LayoutLeft host matrix
  template <typename View> host_matrix to_host(const View &A_dev) {
    auto A_layout =
        Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), A_dev);
    host_matrix A("A", A_dev.extent(0), A_dev.extent(1));
    for (ttb_indx j = 0; j < A.extent(1); ++j)
      for (ttb_indx i = 0; i < A.extent(0); ++i)
        A(i, j) = A_layout(i, j);
    return A;
  }

  // op(A)
  host_matrix apply_op(const BlasOp op, const host_matrix &A) {
    if (op == BlasOp::NoTrans)
      return A;
    host_matrix B("B", A.extent(1), A.extent(0));
    for (ttb_indx j = 0; j < A.extent(1); ++j)
      for (ttb_indx i = 0; i < A.extent(0); ++i)
        B(j, i) = op == BlasOp::Trans ? A(i, j) : Genten::conj(A(i, j));
    return B;
  }

  host_matrix multiply(const host_matrix &A, const host_matrix &B) {
    host_matrix C("C", A.extent(0), B.extent(1));
    for (ttb_indx j = 0; j < C.extent(1); ++j)
      for (ttb_indx i = 0; i < C.extent(0); ++i)
        for (ttb_indx l = 0; l < A.extent(1); ++l)
          C(i, j) += A(i, l) * B(l, j);
    return C;
  }

  // Hermitian positive definite matrix M^H*M + n*I
  host_matrix hpd_matrix(const ttb_indx n) {
    auto M = random_matrix(n, n);
    auto A = multiply(apply_op(BlasOp::ConjTrans, M), M);
    for (ttb_indx i = 0; i < n; ++i)
      A(i, i) += scalar_type(n);
    return A;
  }

  mag_type tol(const mag_type scale = 1) const {
    return 1000 * std::numeric_limits<mag_type>::epsilon() * scale;
  }

  void expect_near(const host_matrix &A, const host_matrix &B,
                   const mag_type tolerance) {
    ASSERT_EQ(A.extent(0), B.extent(0));
    ASSERT_EQ(A.extent(1), B.extent(1));
    for (ttb_indx j = 0; j < A.extent(1); ++j)
      for (ttb_indx i = 0; i < A.extent(0); ++i)
        EXPECT_LE(ScalarTraits<scalar_type>::abs(A(i, j) - B(i, j)), tolerance)
            << "entry (" << i << "," << j << ")";
  }
};

TYPED_TEST_SUITE(TestBlas, blas_test_types);

TYPED_TEST(TestBlas, Gemm) {
  using scalar_type = typename TestFixture::scalar_type;
  using exec_space = typename TestFixture::exec_space;
  using blas = Blas<scalar_type, exec_space>;
  const ttb_indx m = 5, n = 4, k = 3;
  const scalar_type alpha = this->random_scalar();
  const scalar_type beta = this->random_scalar();
  const BlasOp ops[] = {BlasOp::NoTrans, BlasOp::Trans, BlasOp::ConjTrans};
  for (auto op_a : ops) {
    for (auto op_b : ops) {
      auto A = this->random_matrix(op_a == BlasOp::NoTrans ? m : k,
                                   op_a == BlasOp::NoTrans ? k : m);
      auto B = this->random_matrix(op_b == BlasOp::NoTrans ? k : n,
                                   op_b == BlasOp::NoTrans ? n : k);
      auto C = this->random_matrix(m, n);
      auto A_dev = this->to_device(A);
      auto B_dev = this->to_device(B);
      auto C_dev = this->to_device(C);
      blas::gemm(op_a, op_b, m, n, k, alpha, A_dev.data(), A_dev.stride(1),
                 B_dev.data(), B_dev.stride(1), beta, C_dev.data(),
                 C_dev.stride(1));
      Kokkos::fence();

      auto C_expected =
          this->multiply(this->apply_op(op_a, A), this->apply_op(op_b, B));
      for (ttb_indx j = 0; j < n; ++j)
        for (ttb_indx i = 0; i < m; ++i)
          C_expected(i, j) = alpha * C_expected(i, j) + beta * C(i, j);
      this->expect_near(this->to_host(C_dev), C_expected, this->tol(10));
    }
  }
}

template <typename Fixture, typename LayoutA, typename LayoutB,
          typename LayoutC>
void test_view_gemm(Fixture &fixture) {
  const ttb_indx m = 5, n = 4, k = 3;
  using scalar_type = typename Fixture::scalar_type;
  const scalar_type alpha = fixture.random_scalar();
  const scalar_type beta = fixture.random_scalar();
  const BlasOp ops[] = {BlasOp::NoTrans, BlasOp::Trans, BlasOp::ConjTrans};
  for (auto op_a : ops) {
    for (auto op_b : ops) {
      auto A = fixture.random_matrix(op_a == BlasOp::NoTrans ? m : k,
                                     op_a == BlasOp::NoTrans ? k : m);
      auto B = fixture.random_matrix(op_b == BlasOp::NoTrans ? k : n,
                                     op_b == BlasOp::NoTrans ? n : k);
      auto C = fixture.random_matrix(m, n);
      auto A_dev = fixture.template to_device<LayoutA>(A);
      auto B_dev = fixture.template to_device<LayoutB>(B);
      auto C_dev = fixture.template to_device<LayoutC>(C);
      Genten::gemm(op_a, op_b, alpha, A_dev, B_dev, beta, C_dev);

      auto C_expected = fixture.multiply(fixture.apply_op(op_a, A),
                                         fixture.apply_op(op_b, B));
      for (ttb_indx j = 0; j < n; ++j)
        for (ttb_indx i = 0; i < m; ++i)
          C_expected(i, j) = alpha * C_expected(i, j) + beta * C(i, j);
      fixture.expect_near(fixture.to_host(C_dev), C_expected,
                          fixture.tol(10));
    }
  }
}

TYPED_TEST(TestBlas, ViewGemm) {
  using L = Kokkos::LayoutLeft;
  using R = Kokkos::LayoutRight;
  test_view_gemm<TestFixture, L, L, L>(*this);
  test_view_gemm<TestFixture, L, L, R>(*this);
  test_view_gemm<TestFixture, L, R, L>(*this);
  test_view_gemm<TestFixture, L, R, R>(*this);
  test_view_gemm<TestFixture, R, L, L>(*this);
  test_view_gemm<TestFixture, R, L, R>(*this);
  test_view_gemm<TestFixture, R, R, L>(*this);
  test_view_gemm<TestFixture, R, R, R>(*this);
}

TYPED_TEST(TestBlas, Herk) {
  using scalar_type = typename TestFixture::scalar_type;
  using exec_space = typename TestFixture::exec_space;
  using mag_type = typename TestFixture::mag_type;
  using blas = Blas<scalar_type, exec_space>;
  const ttb_indx n = 4, k = 6;
  for (auto trans : {BlasOp::NoTrans, BlasOp::ConjTrans}) {
    for (auto uplo : {Upper, Lower}) {
      auto A = this->random_matrix(trans == BlasOp::NoTrans ? n : k,
                                   trans == BlasOp::NoTrans ? k : n);
      auto C = this->hpd_matrix(n);
      auto A_dev = this->to_device(A);
      auto C_dev = this->to_device(C);
      const mag_type alpha = 2.0, beta = 0.5;
      blas::herk(uplo, trans, n, k, alpha, A_dev.data(), A_dev.stride(1),
                 beta, C_dev.data(), C_dev.stride(1));
      Kokkos::fence();
      auto C_result = this->to_host(C_dev);

      // op(A)*op(A)^H
      auto opA = this->apply_op(trans, A);
      auto C_expected =
          this->multiply(opA, this->apply_op(BlasOp::ConjTrans, opA));
      for (ttb_indx j = 0; j < n; ++j)
        for (ttb_indx i = 0; i < n; ++i) {
          const bool referenced = uplo == Upper ? i <= j : i >= j;
          C_expected(i, j) = referenced
                                 ? alpha * C_expected(i, j) + beta * C(i, j)
                                 : C(i, j);
        }
      this->expect_near(C_result, C_expected, this->tol(10));
    }
  }
}

TYPED_TEST(TestBlas, Posv) {
  using scalar_type = typename TestFixture::scalar_type;
  using exec_space = typename TestFixture::exec_space;
  using blas = Blas<scalar_type, exec_space>;
  const ttb_indx n = 5, nrhs = 3;
  for (auto uplo : {Upper, Lower}) {
    auto A = this->hpd_matrix(n);
    auto X = this->random_matrix(n, nrhs);
    auto B = this->multiply(A, X);
    auto A_dev = this->to_device(A);
    auto B_dev = this->to_device(B);
    const bool is_pd = blas::posv(uplo, n, nrhs, A_dev.data(),
                                  A_dev.stride(1), B_dev.data(),
                                  B_dev.stride(1));
    Kokkos::fence();
    EXPECT_TRUE(is_pd);
    this->expect_near(this->to_host(B_dev), X, this->tol(10));
  }

  // An indefinite matrix
  auto A = this->hpd_matrix(n);
  A(2, 2) = -A(2, 2);
  auto B = this->random_matrix(n, nrhs);
  auto A_dev = this->to_device(A);
  auto B_dev = this->to_device(B);
  EXPECT_FALSE(blas::posv(Upper, n, nrhs, A_dev.data(), A_dev.stride(1),
                          B_dev.data(), B_dev.stride(1)));
}

TYPED_TEST(TestBlas, Gesv) {
  using scalar_type = typename TestFixture::scalar_type;
  using exec_space = typename TestFixture::exec_space;
  using blas = Blas<scalar_type, exec_space>;
  const ttb_indx n = 5, nrhs = 3;
  auto A = this->random_matrix(n, n);
  for (ttb_indx i = 0; i < n; ++i)
    A(i, i) += scalar_type(n);
  auto X = this->random_matrix(n, nrhs);
  auto B = this->multiply(A, X);
  auto A_dev = this->to_device(A);
  auto B_dev = this->to_device(B);
  blas::gesv(n, nrhs, A_dev.data(), A_dev.stride(1), B_dev.data(),
             B_dev.stride(1));
  Kokkos::fence();
  this->expect_near(this->to_host(B_dev), X, this->tol(10));
}

TYPED_TEST(TestBlas, Hesv) {
  using scalar_type = typename TestFixture::scalar_type;
  using exec_space = typename TestFixture::exec_space;
  using blas = Blas<scalar_type, exec_space>;
  if (!is_host_space<exec_space>::value)
    GTEST_SKIP() << "hesv is only available on the host";
  const ttb_indx n = 5, nrhs = 3;
  for (auto uplo : {Upper, Lower}) {
    // Hermitian indefinite matrix
    auto A = this->hpd_matrix(n);
    for (ttb_indx i = 0; i < n; i += 2)
      A(i, i) = -A(i, i);
    auto X = this->random_matrix(n, nrhs);
    auto B = this->multiply(A, X);
    auto A_dev = this->to_device(A);
    auto B_dev = this->to_device(B);
    blas::hesv(uplo, n, nrhs, A_dev.data(), A_dev.stride(1), B_dev.data(),
               B_dev.stride(1));
    this->expect_near(this->to_host(B_dev), X, this->tol(100));
  }
}

TYPED_TEST(TestBlas, Gelsy) {
  using scalar_type = typename TestFixture::scalar_type;
  using exec_space = typename TestFixture::exec_space;
  using mag_type = typename TestFixture::mag_type;
  using blas = Blas<scalar_type, exec_space>;
  if (!is_host_space<exec_space>::value)
    GTEST_SKIP() << "gelsy is only available on the host";
  const ttb_indx n = 5, nrhs = 3;

  // Full rank
  auto A = this->hpd_matrix(n);
  auto X = this->random_matrix(n, nrhs);
  auto B = this->multiply(A, X);
  auto A_dev = this->to_device(A);
  auto B_dev = this->to_device(B);
  const mag_type rcond = 100 * std::numeric_limits<mag_type>::epsilon();
  ttb_indx rank = blas::gelsy(n, n, nrhs, A_dev.data(), A_dev.stride(1),
                              B_dev.data(), B_dev.stride(1), rcond);
  EXPECT_EQ(rank, n);
  this->expect_near(this->to_host(B_dev), X, this->tol(100));

  // Rank deficient:  A = M*M^H with M n x r
  const ttb_indx r = 3;
  auto M = this->random_matrix(n, r);
  A = this->multiply(M, this->apply_op(BlasOp::ConjTrans, M));
  B = this->multiply(A, X);
  A_dev = this->to_device(A);
  B_dev = this->to_device(B);
  rank = blas::gelsy(n, n, nrhs, A_dev.data(), A_dev.stride(1), B_dev.data(),
                     B_dev.stride(1), mag_type(1e3) * rcond);
  EXPECT_EQ(rank, r);
  // The minimum-norm solution reproduces B
  this->expect_near(this->multiply(A, this->to_host(B_dev)), B,
                    this->tol(100));
}

TYPED_TEST(TestBlas, Heev) {
  using scalar_type = typename TestFixture::scalar_type;
  using exec_space = typename TestFixture::exec_space;
  using mag_type = typename TestFixture::mag_type;
  using blas = Blas<scalar_type, exec_space>;
  if (!is_host_space<exec_space>::value)
    GTEST_SKIP() << "heev is only available on the host";
  const ttb_indx n = 5;
  for (auto uplo : {Upper, Lower}) {
    auto A = this->hpd_matrix(n);
    auto V_dev = this->to_device(A);
    Kokkos::View<mag_type *, exec_space> w("w", n);
    blas::heev('V', uplo, n, V_dev.data(), V_dev.stride(1), w.data());
    auto V = this->to_host(V_dev);
    auto w_host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), w);

    // A*V = V*diag(w), with eigenvalues in ascending order
    auto AV = this->multiply(A, V);
    for (ttb_indx j = 0; j < n; ++j) {
      if (j > 0) {
        EXPECT_LE(w_host(j - 1), w_host(j));
      }
      for (ttb_indx i = 0; i < n; ++i)
        V(i, j) *= w_host(j);
    }
    this->expect_near(AV, V, this->tol(100));
  }
}

} // namespace UnitTests
} // namespace Genten
