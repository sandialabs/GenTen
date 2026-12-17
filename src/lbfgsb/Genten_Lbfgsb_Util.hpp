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
#include <vector>

#include "Kokkos_Core.hpp"

namespace Genten {
namespace Impl {

// L-BFGS-B only works in double precision.  This holds a double-precision host
// copy of a (rank-1) solution/gradient view of any scalar type.  When the
// view's scalar type is double, the host mirror is used directly and no
// conversion is done.
template <typename ViewType>
class LbfgsbHostVector {
public:
  using scalar_type = typename ViewType::non_const_value_type;
  using mirror_type = typename ViewType::host_mirror_type;
  static constexpr bool is_double = std::is_same<scalar_type,double>::value;

  LbfgsbHostVector(const ViewType& v) : mirror(Kokkos::create_mirror_view(v))
  {
    if constexpr (!is_double)
      buf.resize(v.extent(0));
  }

  double* data() {
    if constexpr (is_double)
      return mirror.data();
    else
      return buf.data();
  }

  // Copy v into this
  void copy_from(const ViewType& v) {
    Kokkos::deep_copy(mirror, v);
    if constexpr (!is_double) {
      const std::size_t n = mirror.extent(0);
      for (std::size_t i=0; i<n; ++i)
        buf[i] = static_cast<double>(mirror(i));
    }
  }

  // Copy this into v
  void copy_to(const ViewType& v) {
    if constexpr (!is_double) {
      const std::size_t n = mirror.extent(0);
      for (std::size_t i=0; i<n; ++i)
        mirror(i) = static_cast<scalar_type>(buf[i]);
    }
    Kokkos::deep_copy(v, mirror);
  }

private:
  mirror_type mirror;
  std::vector<double> buf;
};

}
}
