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

#pragma once

#include <Genten_Util.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>

// Scalar type used by this (non-templated) file
typedef Genten::DefaultScalarType ttb_real;


namespace Genten {
namespace UnitTests {

template <typename NewType, typename DummyType> struct TestingTypesPack {};

template <typename NewType, typename... Args>
struct TestingTypesPack<NewType, ::testing::Types<Args...>> {
  using type = ::testing::Types<Args..., NewType>;
};

using testing_types_pack_0 = ::testing::Types<>;

#if defined(HAVE_CUDA)
using testing_types_pack_1 =
    TestingTypesPack<Kokkos::Cuda, testing_types_pack_0>::type;
#else
using testing_types_pack_1 = testing_types_pack_0;
#endif

#if defined(HAVE_HIP)
using testing_types_pack_2 =
    TestingTypesPack<Kokkos::Experimental::HIP, testing_types_pack_1>::type;
#else
using testing_types_pack_2 = testing_types_pack_1;
#endif

#if defined(HAVE_SYCL)
using testing_types_pack_3 =
    TestingTypesPack<Kokkos::Experimental::SYCL, testing_types_pack_2>::type;
#else
using testing_types_pack_3 = testing_types_pack_2;
#endif

#if defined(HAVE_OPENMP)
using testing_types_pack_4 =
    TestingTypesPack<Kokkos::OpenMP, testing_types_pack_3>::type;
#else
using testing_types_pack_4 = testing_types_pack_3;
#endif

#if defined(HAVE_THREADS)
using testing_types_pack_5 =
    TestingTypesPack<Kokkos::Threads, testing_types_pack_4>::type;
#else
using testing_types_pack_5 = testing_types_pack_4;
#endif

#if defined(HAVE_SERIAL)
using testing_types_pack_6 =
    TestingTypesPack<Kokkos::Serial, testing_types_pack_5>::type;
#else
using testing_types_pack_6 = testing_types_pack_5;
#endif

using genten_test_types = testing_types_pack_6;

#define INFO_MSG(msg) Impl::info_message(msg, __LINE__, __FILE__)

#define TEST_MSG(msg) Impl::test_message(msg, __LINE__, __FILE__)

#define GENTEN_EQ(lhs, rhs, msg)                                               \
  Impl::test_message(msg, __LINE__, __FILE__);                                 \
  ASSERT_EQ(lhs, rhs)

#define GENTEN_NE(lhs, rhs, msg)                                               \
  Impl::test_message(msg, __LINE__, __FILE__);                                 \
  ASSERT_NE(lhs, rhs)

#define GENTEN_TRUE(cond, msg)                                                 \
  Impl::test_message(msg, __LINE__, __FILE__);                                 \
  ASSERT_TRUE(cond)

#define GENTEN_FALSE(cond, msg)                                                \
  Impl::test_message(msg, __LINE__, __FILE__);                                 \
  ASSERT_FALSE(cond)

#define GENTEN_FLOAT_EQ(lhs, rhs, msg)                                         \
  Impl::test_message(msg, __LINE__, __FILE__);                                 \
  GENTEN_ASSERT_REAL_EQ(lhs, rhs)

// Assert two real values are equal to the relative tolerance
// Impl::real_eq_tol(), appropriate for the scalar type ttb_real.  Use this
// instead of ASSERT_FLOAT_EQ, whose tolerance is fixed by the type float.
#define GENTEN_ASSERT_REAL_EQ(lhs, rhs)                                        \
  ASSERT_PRED_FORMAT2(::Genten::UnitTests::Impl::assert_real_eq, lhs, rhs)

// Same as GENTEN_ASSERT_REAL_EQ, but for values that are sums of n terms
// computed in different ways (e.g., inner products or MTTKRPs of large
// tensors), whose rounding errors grow with n.  The relative tolerance is
// Impl::real_eq_tol(n).
#define GENTEN_ASSERT_REAL_EQ_N(lhs, rhs, n)                                   \
  ASSERT_PRED_FORMAT3(::Genten::UnitTests::Impl::assert_real_eq_n, lhs, rhs, n)

#define GENTEN_THROW(statement, expected_exception, msg)                       \
  Impl::test_message(msg, __LINE__, __FILE__);                                 \
  ASSERT_THROW(statement, expected_exception)

#define GENTEN_ANY_THROW(statement, msg)                                       \
  Impl::test_message(msg, __LINE__, __FILE__);                                 \
  ASSERT_ANY_THROW(statement)

#define GENTEN_LE(lhs, rhs, msg)                                               \
  Impl::test_message(msg, __LINE__, __FILE__);                                 \
  ASSERT_LE(lhs, rhs)

#define GENTEN_GE(lhs, rhs, msg)                                               \
  Impl::test_message(msg, __LINE__, __FILE__);                                 \
  ASSERT_GE(lhs, rhs)

#define EQ(a, b) Impl::float_eq(a, b)

#define FLOAT_EQ(a, b, tol) Impl::float_eq(a, b, tol)

namespace Impl {

enum class MsgColor { Green, Yellow };

const char *terminal_color(const MsgColor msg_color);
std::string make_verbose_message(const char *msg, const int line,
                                 const char *file_name);

void info_message(const char *msg, const int line, const char *file_name) {
  printf("%s[   INFO   ] \033[m", terminal_color(MsgColor::Green));
  printf("%s\n", make_verbose_message(msg, line, file_name).c_str());
}

void test_message(const char *msg, const int line, const char *file_name) {
  printf("%s[   TEST   ] \033[m", terminal_color(MsgColor::Yellow));
  printf("%s\n", make_verbose_message(msg, line, file_name).c_str());
}

const char *terminal_color(const MsgColor msg_color) {
  static const bool print_in_color = isatty((fileno(stdout)));
  if (not print_in_color) {
    return "\033[m";
  }

  switch (msg_color) {
  case MsgColor::Green: {
    return "\033[0;32m";
  }

  case MsgColor::Yellow: {
    return "\033[0;33m";
  }
  }

  return "";
}

std::string make_verbose_message(const char *msg, const int line,
                                 const char *file_name) {
  std::ostringstream oss;
  oss << msg << " (File: " << file_name << ", Line: " << line << ")";

  return oss.str();
}

// Machine epsilon of the scalar type the tests use
constexpr double eps = std::numeric_limits<ttb_real>::epsilon();

// Scale a tolerance chosen for double precision to the precision of ttb_real.
// Use power = 1 for tolerances on rounding errors, and power = 1/2 for
// tolerances on errors that scale as sqrt(eps), such as forward finite
// differences.  For double, the tolerance is returned unchanged.
inline ttb_real scale_tol(const double tol_double, const double power = 1.0) {
  return tol_double *
    std::pow(eps / std::numeric_limits<double>::epsilon(), power);
}

// Relative tolerance used by GENTEN_ASSERT_REAL_EQ.  The tests historically
// used ASSERT_FLOAT_EQ, which with double values checks agreement to about
// 4 single-precision ULPs.  Keep that tolerance for double, but use a modest
// multiple of machine epsilon for lower precision types, where 4 ULPs is too
// tight for values computed in different ways (e.g., summation orders).
inline double real_eq_tol() {
  return std::max(4.0 * std::numeric_limits<float>::epsilon(), 100.0 * eps);
}

// Relative tolerance used by GENTEN_ASSERT_REAL_EQ_N for sums of n terms.  The
// rounding error of such sums typically grows like sqrt(n)*eps.
inline double real_eq_tol(const double n) {
  return std::max(real_eq_tol(), std::sqrt(n) * eps);
}

template <typename T1, typename T2>
::testing::AssertionResult real_eq_tol_impl(const char *lhs_expr,
                                            const char *rhs_expr,
                                            const T1 &lhs, const T2 &rhs,
                                            const double rel_tol) {
  const double a = lhs;
  const double b = rhs;
  const double diff = std::fabs(a - b);
  const double tol = rel_tol * std::max(std::fabs(a), std::fabs(b));
  if (a == b || diff <= tol)
    return ::testing::AssertionSuccess();
  return ::testing::AssertionFailure()
         << "Expected " << lhs_expr << " and " << rhs_expr
         << " to be equal to relative tolerance " << rel_tol << "\n  "
         << lhs_expr << " = " << std::setprecision(17) << a << "\n  "
         << rhs_expr << " = " << b << "\n  relative difference = "
         << diff / std::max(std::fabs(a), std::fabs(b));
}

template <typename T1, typename T2>
::testing::AssertionResult assert_real_eq(const char *lhs_expr,
                                          const char *rhs_expr,
                                          const T1 &lhs, const T2 &rhs) {
  return real_eq_tol_impl(lhs_expr, rhs_expr, lhs, rhs, real_eq_tol());
}

template <typename T1, typename T2, typename T3>
::testing::AssertionResult assert_real_eq_n(const char *lhs_expr,
                                            const char *rhs_expr,
                                            const char * /* n_expr */,
                                            const T1 &lhs, const T2 &rhs,
                                            const T3 &n) {
  return real_eq_tol_impl(lhs_expr, rhs_expr, lhs, rhs,
                          real_eq_tol(double(n)));
}

KOKKOS_INLINE_FUNCTION
ttb_real max_abs(const ttb_real a, const ttb_real b) {
  return std::fabs(a) > std::fabs(b) ? std::fabs(a) : std::fabs(b);
}

KOKKOS_INLINE_FUNCTION
ttb_real rel_diff(const ttb_real a, const ttb_real b) {
  return std::fabs(a - b) / max_abs(ttb_real(1.0), max_abs(a, b));
}

KOKKOS_INLINE_FUNCTION
bool float_eq(const ttb_real a, const ttb_real b) {
  return rel_diff(a, b) < ttb_real(10.0) * MACHINE_EPSILON;
}

KOKKOS_INLINE_FUNCTION
bool float_eq(const ttb_real a, const ttb_real b, const ttb_real tol) {
  return rel_diff(a, b) < tol;
}

} // namespace Impl
} // namespace UnitTests
} // namespace Genten
