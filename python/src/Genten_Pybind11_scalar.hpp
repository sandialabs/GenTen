#pragma once

// Helpers for exposing GenTen data structures for each scalar type GenTen
// was configured with (see SCALAR_TYPES) to python.

#include "Genten_Pybind11_include.hpp"
#include <pybind11/complex.h>

#include "Genten_Util.hpp"
#include "Genten_ScalarTraits.hpp"
#include "Genten_Array.hpp"
#include "Genten_FacMatrix.hpp"

#include <complex>
#include <cstdint>
#include <cstring>
#include <deque>
#include <string>

namespace Genten {
namespace Python {

namespace py = pybind11;

// The numpy element type corresponding to a GenTen scalar type.  numpy and
// pybind11 use std::complex for complex values, which has the same layout as
// Kokkos::complex (Kokkos::complex may require stricter alignment though).
template <typename T> struct NumpyScalar { using type = T; };
template <typename T> struct NumpyScalar< Kokkos::complex<T> > {
  using type = std::complex<T>;
};
template <typename T> using numpy_scalar_t = typename NumpyScalar<T>::type;

static_assert(sizeof(Kokkos::complex<float>) == sizeof(std::complex<float>));
static_assert(sizeof(Kokkos::complex<double>) == sizeof(std::complex<double>));

// Whether a buffer holds values of scalar type T
template <typename T>
bool has_scalar_format(const py::buffer_info& info) {
  return info.format == py::format_descriptor<numpy_scalar_t<T>>::format();
}

// Whether memory at ptr can be used directly as values of scalar type T
// (numpy only guarantees the alignment of the component type for complex
// values, which may be less than Kokkos::complex requires)
template <typename T>
bool can_alias(const void* ptr) {
  return reinterpret_cast<std::uintptr_t>(ptr) % alignof(T) == 0;
}

// Copy n values with the given stride (in bytes) from a buffer into a new
// array, element-wise through the numpy scalar type so the buffer's alignment
// does not matter
template <typename T>
ArrayT<T,DefaultHostExecutionSpace>
copy_values(const void* ptr, const ttb_indx n,
            const ttb_indx stride = sizeof(T)) {
  ArrayT<T,DefaultHostExecutionSpace> a(n);
  const char* p = static_cast<const char*>(ptr);
  for (ttb_indx i=0; i<n; ++i) {
    numpy_scalar_t<T> v;
    std::memcpy(&v, p + i*stride, sizeof(v));
    if constexpr (is_complex_v<T>)
      a[i] = T(v.real(), v.imag());
    else
      a[i] = v;
  }
  return a;
}

// Copy a 2-D buffer with the given strides (in bytes) into a factor matrix
template <typename T>
void copy_matrix(const FacMatrixT<T,DefaultHostExecutionSpace>& A,
                 const void* ptr, const ttb_indx s0, const ttb_indx s1) {
  const char* p = static_cast<const char*>(ptr);
  for (ttb_indx i=0; i<A.nRows(); ++i)
    for (ttb_indx j=0; j<A.nCols(); ++j) {
      numpy_scalar_t<T> v;
      std::memcpy(&v, p + i*s0 + j*s1, sizeof(v));
      if constexpr (is_complex_v<T>)
        A.entry(i,j) = T(v.real(), v.imag());
      else
        A.entry(i,j) = v;
    }
}

// Name of the python class for a GenTen class and scalar type T.  The
// default scalar type uses the plain name (e.g., "Tensor") and other types
// append the scalar type name (e.g., "Tensor_float", "Tensor_complex_double").
// The returned pointer remains valid for the life of the program, since
// pybind11 may keep it.
template <typename T>
const char* class_name(const std::string& base) {
  static std::deque<std::string> names;
  if constexpr (std::is_same_v<T, DefaultScalarType>)
    names.push_back(base);
  else
    names.push_back(base + "_" + ScalarTypeTraits<T>::name);
  return names.back().c_str();
}

}
}
