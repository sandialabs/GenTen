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

#include <string>
#include <vector>
#include <iosfwd>

#include "Genten_Sptensor.hpp"
#include "Genten_Tensor.hpp"
#include "Genten_Ptree.hpp"
#include "Genten_SmallVector.hpp"

namespace Genten {

// Type to temporarily hold coo data for MPI distribution
template <typename ttb_real>
struct SpDataType {
  ttb_indx coo[6] = {-1u, -1u, -1u, -1u, -1u, -1u};
  ttb_real val;
};

// Info from reading a sparse tensor header.
//
// Binary files of real values start with the 4 characters "sptn" (sparse)
// or "dntn" (dense).  Files of complex values have the same layout but start
// with "sptc" or "dntc", and each value is stored as its real part followed
// by its imaginary part, each of float_bits bits.  Real files can be read into
// complex scalar types (with zero imaginary parts), but complex files can only
// be read into complex scalar types.
struct SptnFileHeader {
  using nd_type = uint32_t;
  using nnz_type = uint64_t;
  using dim_type = uint64_t;
  using sub_size_type = uint64_t;
  using float_size_type = uint32_t;

  SptnFileHeader() = default;
  template <typename ttb_real>
  SptnFileHeader(const SptensorT<ttb_real,DefaultHostExecutionSpace>& X,
                 const float_size_type float_size);
  SptnFileHeader(const ptree& tree);

  nd_type ndims = 0;
  float_size_type float_bits = 0; // bits for each (real or imaginary) part
  bool is_complex = false;
  small_vector<dim_type> dim_lengths;
  small_vector<sub_size_type> dim_bits;
  nnz_type nnz = 0;
  std::uint64_t data_starting_byte = 0;

  std::uint64_t bytesInDataLine() const;
  std::uint64_t indByteOffset(ttb_indx ind) const;
  std::uint64_t dataByteOffset() const;
  std::uint64_t totalBytesToRead() const;

  small_vector<std::uint64_t> getOffsetRanges(ttb_indx nranks) const;
  std::pair<std::uint64_t, std::uint64_t>
  getLocalOffsetRange(ttb_indx rank, ttb_indx nranks) const;
  std::vector<ttb_indx> getGlobalDims() const;
  ttb_indx getGlobalNnz() const;

  void readBinary(std::istream& in);
  void writeBinary(std::ostream& out);
};

// Info from reading a dense tensor header
struct DntnFileHeader {
  using nd_type = uint32_t;
  using nnz_type = uint64_t;
  using dim_type = uint64_t;
  using float_size_type = uint32_t;

  DntnFileHeader() = default;
  template <typename ttb_real>
  DntnFileHeader(const TensorT<ttb_real,DefaultHostExecutionSpace>& X,
                 const float_size_type float_size);
  DntnFileHeader(const ptree& tree);

  nd_type ndims = 0;
  float_size_type float_bits = 0; // bits for each (real or imaginary) part
  bool is_complex = false;
  small_vector<dim_type> dim_lengths;
  nnz_type nnz = 0;
  std::uint64_t data_starting_byte = 0;

  std::uint64_t bytesInDataLine() const {
    return (is_complex ? 2 : 1) * float_bits / 8;
  }
  std::uint64_t totalBytesToRead() const { return bytesInDataLine() * nnz; }
  small_vector<std::uint64_t> getOffsetRanges(ttb_indx nranks) const;
  std::pair<std::uint64_t, std::uint64_t>
  getLocalOffsetRange(ttb_indx rank, ttb_indx nranks) const;
  std::vector<ttb_indx> getGlobalDims() const;
  ttb_indx getGlobalNnz() const;
  ttb_indx getGlobalElementOffset(ttb_indx rank, ttb_indx nranks) const;

  void readBinary(std::istream& in);
  void writeBinary(std::ostream& out);
};

// Verify values of a binary file (complex if file_is_complex) can be read
// into the scalar type ttb_real
template <typename ttb_real>
void check_binary_complex(const bool file_is_complex) {
  if (file_is_complex && !is_complex_v<ttb_real>)
    Genten::error(std::string("Binary tensor file contains complex values, which cannot be read into the real scalar type ") + ScalarTypeTraits<ttb_real>::name + " (choose a complex scalar type)");
}

std::ostream& operator<<(std::ostream& os, const SptnFileHeader& h);
std::ostream& operator<<(std::ostream& os, const DntnFileHeader& h);

template <typename ttb_real, typename ExecSpace>
class TensorReader {
public:
  TensorReader(const std::string& filename,
               const ttb_indx index_base = 0,
               const bool compressed = false,
               const ptree& tree = ptree());

  void read();

#ifdef HAVE_DIST
  std::vector<SpDataType<ttb_real>>
  parallelReadBinarySparse(std::vector<ttb_indx>& global_dims,
                           ttb_indx& nnz) const;

  std::vector<ttb_real>
  parallelReadBinaryDense(std::vector<ttb_indx>& global_dims,
                          ttb_indx& nnz,
                          ttb_indx& offset) const;
#endif

#if defined(HAVE_TPETRA) && defined(HAVE_SEACAS)
  std::vector<ttb_real>
  parallelReadExodusDense(std::vector<ttb_indx>& global_dims,
                          ttb_indx& nnz,
                          ttb_indx& offset) const;
#endif

  bool isSparse() const { return is_sparse; }
  bool isDense() const { return is_dense; }
  bool isBinary() const { return is_binary; }
  bool isText() const { return is_text; }
  bool isExodus() const { return is_exodus; }
  SptensorT<ttb_real,ExecSpace> getSparseTensor() { return X_sparse; }
  TensorT<ttb_real,ExecSpace> getDenseTensor() { return X_dense; }

  SptnFileHeader readBinarySparseHeader() const;
  DntnFileHeader readBinaryDenseHeader() const;

private:
  std::string filename;
  ttb_indx index_base;
  bool compressed;

  bool is_sparse;
  bool is_dense;
  bool is_binary;
  bool is_text;
  bool is_exodus;

  SptensorT<ttb_real,ExecSpace> X_sparse;
  TensorT<ttb_real,ExecSpace> X_dense;

  bool user_header;
  SptnFileHeader sparseHeader;
  DntnFileHeader denseHeader;

  void queryFile();
};

template <typename ttb_real, typename ExecSpace>
class TensorWriter {
public:
  TensorWriter(const std::string& filename,
               const ttb_indx index_base = 0,
               const bool compressed = false);

  void writeBinary(const SptensorT<ttb_real,ExecSpace>& X,
                   const bool write_header = true) const;
  void writeBinary(const TensorT<ttb_real,ExecSpace>& X,
                   const bool write_header = true) const;

  void writeText(const SptensorT<ttb_real,ExecSpace>& X) const;
  void writeText(const TensorT<ttb_real,ExecSpace>& X) const;
private:
  std::string filename;
  ttb_indx index_base;
  bool compressed;
};

}
