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

#include <type_traits>

#include "Kokkos_Core.hpp"
#include "Kokkos_Complex.hpp"

namespace Genten {

  // Traits for the scalar types GenTen is instantiated on (real types and
  // Kokkos::complex of real types).  The magnitude type is the real type
  // used for tolerances, norms, fits, etc.
  template <typename T>
  struct ScalarTraits {
    static_assert(std::is_floating_point_v<T>,
                  "Genten scalar types must be real or Kokkos::complex");
    using value_type = T;
    using magnitude_type = T;
    static constexpr bool is_complex = false;

    KOKKOS_INLINE_FUNCTION static constexpr T conj(const T& x) { return x; }
    KOKKOS_INLINE_FUNCTION static constexpr T real(const T& x) { return x; }
    KOKKOS_INLINE_FUNCTION static constexpr T imag(const T&) { return T(0); }
    KOKKOS_INLINE_FUNCTION static T abs(const T& x) { return Kokkos::abs(x); }
    KOKKOS_INLINE_FUNCTION static constexpr T abs2(const T& x) { return x*x; }
  };

  template <typename T>
  struct ScalarTraits< Kokkos::complex<T> > {
    static_assert(std::is_floating_point_v<T>,
                  "Genten scalar types must be real or Kokkos::complex");
    using value_type = Kokkos::complex<T>;
    using magnitude_type = T;
    static constexpr bool is_complex = true;

    KOKKOS_INLINE_FUNCTION static value_type conj(const value_type& x) {
      return Kokkos::conj(x);
    }
    KOKKOS_INLINE_FUNCTION static constexpr T real(const value_type& x) {
      return x.real();
    }
    KOKKOS_INLINE_FUNCTION static constexpr T imag(const value_type& x) {
      return x.imag();
    }
    KOKKOS_INLINE_FUNCTION static T abs(const value_type& x) {
      return Kokkos::abs(x);
    }
    KOKKOS_INLINE_FUNCTION static constexpr T abs2(const value_type& x) {
      return x.real()*x.real() + x.imag()*x.imag();
    }
  };

  // The real (magnitude) type corresponding to a scalar type
  template <typename T>
  using magnitude_t = typename ScalarTraits<T>::magnitude_type;

  // Whether a type is complex (usable with any type, not just scalar types)
  template <typename T>
  inline constexpr bool is_complex_v = false;
  template <typename T>
  inline constexpr bool is_complex_v< Kokkos::complex<T> > = true;

  // Element-wise operations that work for real and complex scalars.  For real
  // types conj() returns its argument (unlike Kokkos::conj(), which returns a
  // complex).
  template <typename T>
  KOKKOS_INLINE_FUNCTION T conj(const T& x) { return ScalarTraits<T>::conj(x); }
  template <typename T>
  KOKKOS_INLINE_FUNCTION magnitude_t<T> real(const T& x) {
    return ScalarTraits<T>::real(x);
  }
  template <typename T>
  KOKKOS_INLINE_FUNCTION magnitude_t<T> imag(const T& x) {
    return ScalarTraits<T>::imag(x);
  }
  // |x|^2
  template <typename T>
  KOKKOS_INLINE_FUNCTION magnitude_t<T> abs2(const T& x) {
    return ScalarTraits<T>::abs2(x);
  }

}
