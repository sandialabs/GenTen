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

/*!
  @file Genten_IOtext.cpp
  @brief Implement methods for I/O of Genten classes.
*/

#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <algorithm>
#include <cctype>

#include "Genten_FacMatrix.hpp"
#include "Genten_IOtext.hpp"
#include "Genten_Ktensor.hpp"
#include "Genten_Sptensor.hpp"
#include "Genten_Tensor.hpp"
#include "Genten_Util.hpp"

#include "CMakeInclude.h"
#ifdef HAVE_BOOST
#define BOOST_BIND_GLOBAL_PLACEHOLDERS
#include <boost/iostreams/filtering_stream.hpp>
#include <boost/iostreams/copy.hpp>
#include <boost/iostreams/filter/gzip.hpp>
#endif

//----------------------------------------------------------------------
//  INTERNAL METHODS WITH FILE SCOPE
//----------------------------------------------------------------------

//! Parse the tokens of a data type line.
/*!
 *  The data type line is a single keyword (e.g., 'tensor', 'sptensor',
 *  'ktensor', 'matrix') followed by optional modifiers in any order:
 *    - 'indices-start-at-zero' or 'indices-start-at-one' designates the
 *      index base (if missing the default is to start at zero);
 *    - 'complex' designates that each value is written as two numbers,
 *      the real and imaginary parts.  This is a GenTen extension of the
 *      Tensor Toolbox text format, which only supports real data.
 *
 *  @param[in] tokens  Tokens of the data type line.
 *  @param[in] sMsgPrefix  Prefix for error messages.
 *  @param[out] bStartAtZero  True if indices start with zero,
 *                            false if indices start with one.
 *  @param[out] bHasIndexBase  True if the index base was given.
 *  @param[out] bComplex  True if the values are complex.
 *  @throws string  If an unknown modifier is found.
 */
static void parse_type_modifiers (const std::vector<std::string> & tokens,
                                  const char * const sMsgPrefix,
                                  bool & bStartAtZero,
                                  bool & bHasIndexBase,
                                  bool & bComplex)
{
  bStartAtZero = true;
  bHasIndexBase = false;
  bComplex = false;
  for (std::size_t i = 1; i < tokens.size(); ++i)
  {
    if (tokens[i] == "complex" && !bComplex)
      bComplex = true;
    else if (tokens[i] == "indices-start-at-zero" && !bHasIndexBase)
    {
      bStartAtZero = true;
      bHasIndexBase = true;
    }
    else if (tokens[i] == "indices-start-at-one" && !bHasIndexBase)
    {
      bStartAtZero = false;
      bHasIndexBase = true;
    }
    else
    {
      std::ostringstream  sErrMsg;
      sErrMsg << sMsgPrefix << " - bad format for first line: word '"
              << tokens[i] << "' must be 'indices-start-at-zero',"
              << " 'indices-start-at-one' or 'complex', each given at"
              << " most once";
      Genten::error(sErrMsg.str());
    }
  }
}

//! Get type of file to be imported, the index base and whether it is complex.
/*!
 *  Read and verify the data type line (see parse_type_modifiers()).
 *
 *  @param[in] fIn  File stream pointing at start of data type header.
 *                  The file is not closed by this method.
 *  @param[out] sType  Data file type, which must be checked by the caller.
 *  @param[out] bStartAtZero  True if indices start with zero,
 *                            false if indices start with one.
 *  @param[out] bComplex  True if the values are complex.
 *  @throws string  If file read error or unknown format.
 */
static void  get_import_type (std::istream  & fIn,
                              std::string   & sType,
                              bool     & bStartAtZero,
                              bool     & bComplex)
{
  std::string  s;
  if (Genten::getLineContent(fIn,s) == 0)
  {
    Genten::error("Genten::get_import_type - cannot read from file.");
  }
  std::vector<std::string>  tokens;
  Genten::splitStr(s, tokens);
  if (tokens.size() == 0)
  {
    Genten::error("Genten::get_import_type - bad format for first line.");
  }

  bool bHasIndexBase;
  parse_type_modifiers(tokens, "Genten::get_import_type", bStartAtZero,
                       bHasIndexBase, bComplex);
  sType = tokens[0];
  return;
}

//! Verify complex data in a file can be stored in the scalar type.
/*!
 *  Real data can be read into a complex scalar type (the imaginary parts
 *  are zero), but complex data cannot be read into a real scalar type.
 */
template <typename ttb_real>
static void check_import_complex (const bool bComplex,
                                  const char * const sMsgPrefix)
{
  if (bComplex && !Genten::is_complex_v<ttb_real>)
  {
    std::ostringstream  sErrMsg;
    sErrMsg << sMsgPrefix << " - file contains complex data, which cannot"
            << " be read into the real scalar type "
            << Genten::ScalarTypeTraits<ttb_real>::name
            << " (choose a complex scalar type)";
    Genten::error(sErrMsg.str());
  }
}

//! Modifier written on the data type line for the scalar type.
template <typename ttb_real>
static const char* complex_modifier ()
{
  return Genten::is_complex_v<ttb_real> ? " complex" : "";
}

//! Read one value from a stream.
/*!
 *  If bComplex is true, two numbers are read, the real and imaginary
 *  parts, otherwise one number is read.  check_import_complex() must have
 *  verified bComplex is consistent with the scalar type.
 *
 *  @return  True if the value was read successfully.
 */
template <typename ttb_real>
static bool read_value (std::istream & ss,
                        ttb_real     & val,
                        const bool     bComplex)
{
  if constexpr (Genten::is_complex_v<ttb_real>)
  {
    Genten::magnitude_t<ttb_real> re = 0, im = 0;
    if (!(ss >> re))
      return false;
    if (bComplex && !(ss >> im))
      return false;
    val = ttb_real(re, im);
    return true;
  }
  else
  {
    (void) bComplex;
    return static_cast<bool>(ss >> val);
  }
}

//! Parse one value from a character string, advancing the pointer.
/*!
 *  Like read_value(), but uses strtod for performance when reading large
 *  sparse tensors.
 */
template <typename ttb_real>
static ttb_real parse_value (char * & ss, const bool bComplex)
{
  if constexpr (Genten::is_complex_v<ttb_real>)
  {
    using mag_t = Genten::magnitude_t<ttb_real>;
    const mag_t re = mag_t(std::strtod(ss, &ss));
    const mag_t im = bComplex ? mag_t(std::strtod(ss, &ss)) : mag_t(0);
    return ttb_real(re, im);
  }
  else
  {
    (void) bComplex;
    return ttb_real(std::strtod(ss, &ss));
  }
}

//! Write one value to a stream.
/*!
 *  Complex values are written as two numbers, the real and imaginary
 *  parts, separated by a space.
 */
template <typename ttb_real>
static void write_value (std::ostream & fOut, const ttb_real & val)
{
  if constexpr (Genten::is_complex_v<ttb_real>)
    fOut << Genten::real(val) << " " << Genten::imag(val);
  else
    fOut << val;
}

// Determine whether the given stream only contains whitespace
static bool is_white_space(std::istream& is)
{
  std::string s;
  is >> s;
  return std::all_of(s.begin(),s.end(),isspace);
}

//! Read a line and parse a single positive integer.
/*!
 *  Read and verify a line containing a specific number of positive integers.
 *
 *  @param[in] fIn        File stream pointing at start of data type header.
 *                        One line is read by this method.
 *  @param[out] naResult  Array for values read, already sized to the
 *                        expected number of integers.
 *  @throws string  If file read error.
 */
static void  read_positive_ints (      std::istream        & fIn,
                                       Genten::IndxArray & naResult,
                                       const char * const     sMsgPrefix)
{
  std::string s;
  if (Genten::getLineContent(fIn,s) == 0)
  {
    std::ostringstream  sErrMsg;
    sErrMsg << sMsgPrefix << " - cannot read line from file.";
    Genten::error(sErrMsg.str());
  }

  std::istringstream ss(s);

  for (ttb_indx  i = 0; i < naResult.size(); i++)
  {
    if (!(ss >> naResult[i]))
    {
      std::ostringstream  sErrMsg;
      sErrMsg << sMsgPrefix << " - line does not contain enough integers"
              << ", expecting " << naResult.size();
      Genten::error(sErrMsg.str());
    }
    if (naResult[i] <= 0)
    {
      std::ostringstream  sErrMsg;
      sErrMsg << sMsgPrefix << " - line must contain positive integers"
              << ", [" << i << "] is not";
      Genten::error(sErrMsg.str());
    }
  }
  if (ss.eof() == false && !is_white_space(ss))
  {
    std::ostringstream  sErrMsg;
    sErrMsg << sMsgPrefix << " - line contains too many integers"
            << " (or extra characters)"
            << ", expecting " << naResult.size();
    // Print a warning instead of an error
    std::cout << "Warning!  " << sErrMsg.str() << std::endl;
    //Genten::error(sErrMsg.str());
  }

  return;
}

//! Verify the stream is at its end.
/*!
 *  @param[in] fIn  File stream to check.
 *  @throws string  If stream is not at its end.
 */
static void  verifyEOF (      std::istream &     fIn,
                              const char * const  sMsgPrefix)
{
  std::string  s;
  if (Genten::getLineContent(fIn,s) > 0)
  {
    std::ostringstream  sErrMsg;
    sErrMsg << sMsgPrefix << " - extra lines found after last element";
    Genten::error(sErrMsg.str());
  }
  return;
}

#ifdef HAVE_BOOST
static std::pair<std::shared_ptr<boost::iostreams::filtering_stream<boost::iostreams::output>>,
                 std::shared_ptr<std::ofstream>>
createCompressedOutputFileStream(const std::string& filename)
{
  auto file = std::make_shared<std::ofstream>(filename, std::ios_base::out | std::ios_base::binary);
  if (!*file)
    Genten::error("Cannot open output file: " + filename);
  auto out = std::make_shared<boost::iostreams::filtering_stream<boost::iostreams::output> >();
  out->push(boost::iostreams::gzip_compressor());
  out->push(*file);
  return std::make_pair(out,file);
}
#else
static std::pair<std::shared_ptr<std::ostream>,
                 std::shared_ptr<std::ofstream>>
createCompressedOutputFileStream(const std::string& filename)
{
  Genten::error("Compression option requires Boost enabled.");
  return std::make_pair<std::shared_ptr<std::ostream>,std::shared_ptr<std::ofstream> >(nullptr,nullptr);
}
#endif

//----------------------------------------------------------------------
//  METHODS FOR Tensor (type "tensor")
//----------------------------------------------------------------------

template <typename ttb_real>
void Genten::import_tensor (std::istream& fIn,
                            Genten::TensorT<ttb_real,Genten::DefaultHostExecutionSpace>& X)
{
  std::string  sType;
  bool    bStartAtZero;
  bool    bComplex;
  get_import_type(fIn, sType, bStartAtZero, bComplex);
  if (sType != "tensor")
  {
    Genten::error("Genten::import_tensor - data type header is not 'tensor'.");
  }
  check_import_complex<ttb_real>(bComplex, "Genten::import_tensor");
  //TBD support bStartAtZero

  Genten::IndxArray  naModes(1);
  read_positive_ints (fIn, naModes, "Genten::import_tensor, line 2");
  Genten::IndxArray  naSizes(naModes[0]);
  read_positive_ints (fIn, naSizes, "Genten::import_tensor, line 3");

  X = Genten::TensorT<ttb_real,Genten::DefaultHostExecutionSpace>(naSizes);

  // Read the element values.
  std::string s;
  for (ttb_indx  i = 0; i < naSizes.prod(); i++)
  {
    if (getLineContent(fIn,s) == 0)
    {
      std::ostringstream  sErrMsg;
      sErrMsg << "Genten::import_tensor - error reading element " << i;
      Genten::error(sErrMsg.str());
    }
    std::istringstream ss(s);
    if (!read_value(ss, X[i], bComplex))
    {
      std::ostringstream  sErrMsg;
      sErrMsg << "Genten::import_tensor - error parsing element " << i;
      Genten::error(sErrMsg.str());
    }
    if (ss.eof() == false && !is_white_space(ss))
    {
      std::ostringstream  sErrMsg;
      sErrMsg << "Genten::import_tensor - too many values"
              << " (or extra characters) in element " << i;
      Genten::error(sErrMsg.str());
    }
  }

  verifyEOF(fIn, "Genten::import_tensor");
  return;
}

template <typename ttb_real>
void Genten::import_tensor (const std::string& fName,
                            Genten::TensorT<ttb_real,Genten::DefaultHostExecutionSpace>& X,
                            const bool bCompressed)
{
  if (bCompressed)
  {
    auto in = createCompressedInputFileStream(fName);
    import_tensor(*(in.first), X);
  }
  else
  {
    std::ifstream fIn(fName.c_str());
    if (!fIn.is_open())
    {
      Genten::error("Genten::import_tensor - cannot open input file.");
    }
    import_tensor(fIn, X);
    fIn.close();
  }
  return;
}

template <typename ttb_real>
void Genten::export_tensor (const std::string& fName,
                            const Genten::TensorT<ttb_real,Genten::DefaultHostExecutionSpace>& X,
                            const bool bUseScientific,
                            const int nDecimalDigits,
                            const bool bCompressed)
{
  if (bCompressed)
  {
    auto out = createCompressedOutputFileStream(fName);
    export_tensor(*(out.first), X, bUseScientific, nDecimalDigits);
#ifdef HAVE_BOOST
    boost::iostreams::close(*(out.first));
    out.second->close();
#endif
  }
  else
  {
    std::ofstream fOut(fName.c_str());
    if (fOut.is_open() == false)
    {
      Genten::error("Genten::export_tensor - cannot create output file.");
    }

    export_tensor(fOut, X, bUseScientific, nDecimalDigits);
    fOut.close();
  }
  return;
}

template <typename ttb_real>
void Genten::export_tensor (std::ostream & fOut,
                            const Genten::TensorT<ttb_real,Genten::DefaultHostExecutionSpace>& XX,
                            const bool bUseScientific,
                            const int nDecimalDigits)
{
  Genten::TensorT<ttb_real,Genten::DefaultHostExecutionSpace> X;
  if (X.has_left_impl())
    X = XX;
  else
    X = XX.switch_layout(Genten::TensorLayout::Left);

  // Write the data type header.
  fOut << "tensor" << complex_modifier<ttb_real>() << std::endl;

  // Write the header lines containing sizes.
  fOut << X.ndims() << std::endl;
  for (ttb_indx  i = 0; i < X.ndims(); i++)
  {
    if (i > 0)
      fOut << " ";
    fOut << X.size(i);
  }
  fOut << std::endl;

  // Apply formatting rules for elements.
  if (bUseScientific)
    fOut << std::setiosflags(std::ios::scientific);
  else
    fOut << std::fixed;
  fOut << std::setprecision(nDecimalDigits);

  // Write the elements, one per line.
  for (ttb_indx  i = 0; i < X.numel(); i++)
  {
    write_value(fOut, X[i]);
    fOut << std::endl;
  }

  return;
}

template <typename ttb_real, typename ExecSpace>
void Genten::print_tensor (const Genten::TensorT<ttb_real,ExecSpace>& X,
                           std::ostream& fOut,
                           const std::string& name)
{
  fOut << "-----------------------------------" << std::endl;
  if (name.empty())
    fOut << "tensor" << std::endl;
  else
    fOut << name << std::endl;
  fOut << "-----------------------------------" << std::endl;

  ttb_indx  nDims = X.ndims();

  fOut << "Ndims = " << nDims << std::endl;
  fOut << "Size = [ ";
  for (ttb_indx  i = 0; i < nDims; i++)
  {
    fOut << X.size(i) << " ";
  }
  fOut << "]" << std::endl;

  // Write out each element, varying indices according to ind2sub.
  Genten::IndxArray idx(nDims);
  for (ttb_indx  i = 0; i < (X.size()).prod(); i++)
  {
    X.ind2sub(idx,i);
    fOut << "X(";
    for (ttb_indx  j = 0; j < nDims; j++)
    {
      fOut << idx[j];
      if (j == (nDims - 1))
      {
        fOut << ") = ";
      }
      else
      {
        fOut << ",";
      }
    }
    fOut << X[i] << std::endl;
  }

  fOut << "-----------------------------------" << std::endl;
  return;
}

//----------------------------------------------------------------------
//  METHODS FOR Sptensor (type "sptensor")
//----------------------------------------------------------------------

template <typename ttb_real>
void Genten::import_sptensor (std::istream& fIn,
                              Genten::SptensorT<ttb_real,Genten::DefaultHostExecutionSpace>& X,
                              const ttb_indx index_base,
                              const bool verbose)
{
  // Read the first line, this tells us if we have a header, and if not,
  // how many modes there are
  std::string s;
  if (getLineContent(fIn,s) == 0)
  {
    std::ostringstream  sErrMsg;
    sErrMsg << "Genten::import_sptensor - tensor must have at "
            << "least one nonzero or a header!";
    Genten::error(sErrMsg.str());
  }
  std::vector<std::string>  tokens;
  Genten::splitStr(s, tokens);

  if (tokens.size() == 0)
  {
    std::ostringstream  sErrMsg;
    sErrMsg << "Genten::import_sptensor - invalid line:  " << s;
    Genten::error(sErrMsg.str());
  }

  ttb_indx offset = index_base;
  ttb_indx nModes = 0;
  ttb_indx nnz = 0;
  std::vector< ttb_indx> dims;
  std::vector< ttb_indx> sub_row;
  ttb_real val_row = ttb_real(0.0);
  bool bComplex = false;
  std::vector< std::vector<ttb_indx> > subs;
  std::vector< ttb_real > vals;
  bool compute_dims = true;

  // Get tensor dimensions and index base from header if we have one
  if (tokens[0] == "sptensor")
  {
    bool bStartAtZero, bHasIndexBase;
    parse_type_modifiers(tokens, "Genten::import_sptensor", bStartAtZero,
                         bHasIndexBase, bComplex);
    if (bHasIndexBase)
      offset = bStartAtZero ? 0 : 1;
    check_import_complex<ttb_real>(bComplex, "Genten::import_sptensor");

    // Read the number of modes, dimensions, and number of nonzeros
    Genten::IndxArray  naModes(1);
    read_positive_ints (fIn, naModes, "Genten::import_sptensor, line 2");
    Genten::IndxArray  naSizes(naModes[0]);
    read_positive_ints (fIn, naSizes, "Genten::import_sptensor, line 3");
    Genten::IndxArray  naNnz(1);
    read_positive_ints (fIn, naNnz, "Genten::import_sptensor, line 4");

    // Reserve space based on the supplied tensor dimensions
    nModes = naModes[0];
    sub_row.resize(nModes);
    dims.resize(nModes);
    for (ttb_indx i=0; i<nModes; ++i)
      dims[i] = naSizes[i];
    compute_dims = false;
    subs.reserve(naNnz[0]);
    vals.reserve(naNnz[0]);
  }

  // Otherwise this is the first nonzero and we compute the dimensions as we go.
  // Without a header, values are real (a complex tensor requires the header
  // to designate it, since the number of modes is deduced from the number of
  // columns).
  else
  {
    nModes = tokens.size()-1;
    sub_row.resize(nModes);
    dims.resize(nModes);
    for (ttb_indx i=0; i<nModes; ++i)
    {
      sub_row[i] = std::stol(tokens[i]) - offset;
      dims[i] = sub_row[i]+1;
    }
    compute_dims = true;
    subs.push_back(sub_row);
    val_row = ttb_real(std::stod(tokens[nModes]));
    vals.push_back(val_row);
    ++nnz;
  }

  while (getLineContent(fIn,s))
  {
    ++nnz;
    // Don't use the above token parsing because it is too slow when
    // reading large tensors.  Instead use strtol and strtod, which already
    // handle white-space.
    char *ss = const_cast<char*>(s.c_str());
    for (ttb_indx i=0; i<nModes; ++i)
    {
      sub_row[i] = std::strtol(ss, &ss, 10) - offset;
      if (compute_dims)
        dims[i] = std::max(dims[i], sub_row[i]+1);
    }
    val_row = parse_value<ttb_real>(ss, bComplex);
    subs.push_back(sub_row);
    vals.push_back(val_row);
  }

  verifyEOF(fIn, "Genten::import_sptensor");

  X = Genten::SptensorT<ttb_real,Genten::DefaultHostExecutionSpace>(dims, vals, subs);

  if (verbose) {
    std::cout << "Read tensor with " << nnz << " nonzeros, dimensions [ ";
    for (ttb_indx i=0; i<nModes; ++i)
      std::cout << dims[i] << " ";
    std::cout << "], and starting index " << offset << std::endl;
  }
}

template <typename ttb_real>
void Genten::import_sptensor (const std::string& fName,
                              Genten::SptensorT<ttb_real,Genten::DefaultHostExecutionSpace>& X,
                              const ttb_indx index_base,
                              const bool bCompressed,
                              const bool verbose)
{
  if (bCompressed)
  {
    auto in = createCompressedInputFileStream(fName);
    import_sptensor(*(in.first), X, index_base, verbose);
  }
  else
  {
    std::ifstream fIn(fName.c_str());
    if (!fIn.is_open())
    {
      Genten::error("Genten::import_sptensor - cannot open input file.");
    }
    import_sptensor(fIn, X, index_base, verbose);
    fIn.close();
  }
}

template <typename ttb_real>
void Genten::export_sptensor (const std::string& fName,
                              const Genten::SptensorT<ttb_real,Genten::DefaultHostExecutionSpace>& X,
                              const bool bUseScientific,
                              const int nDecimalDigits,
                              const bool bStartAtZero,
                              const bool bCompressed)
{
  if (bCompressed)
  {
    auto out = createCompressedOutputFileStream(fName);
    export_sptensor(*(out.first), X, bUseScientific, nDecimalDigits,
                    bStartAtZero);
#ifdef HAVE_BOOST
    boost::iostreams::close(*(out.first));
    out.second->close();
#endif
  }
  else
  {
    std::ofstream fOut(fName.c_str());
    if (fOut.is_open() == false)
    {
      Genten::error("Genten::export_sptensor - cannot create output file.");
    }

    export_sptensor(fOut, X, bUseScientific, nDecimalDigits, bStartAtZero);
    fOut.close();
  }
  return;
}

template <typename ttb_real>
void Genten::export_sptensor (std::ostream& fOut,
                              const Genten::SptensorT<ttb_real,Genten::DefaultHostExecutionSpace>& X,
                              const bool bUseScientific,
                              const int nDecimalDigits,
                              const bool bStartAtZero)
{
  // Write the data type header.
  if (bStartAtZero)
    fOut << "sptensor";
  else
    fOut << "sptensor indices-start-at-one";
  fOut << complex_modifier<ttb_real>() << std::endl;

  // Write the header lines containing sizes.
  fOut << X.ndims() << std::endl;
  for (ttb_indx  i = 0; i < X.ndims(); i++)
  {
    if (i > 0)
      fOut << " ";
    fOut << X.size(i);
  }
  fOut << std::endl;
  fOut << X.nnz() << std::endl;

  // Apply formatting rules for elements.
  if (bUseScientific)
    fOut << std::setiosflags(std::ios::scientific);
  else
    fOut << std::fixed;
  fOut << std::setprecision(nDecimalDigits);

  // Write the nonzero elements, one per line.
  for (ttb_indx  i = 0; i < X.nnz(); i++)
  {
    for (ttb_indx  j = 0; j < X.ndims(); j++)
    {
      if (bStartAtZero)
        fOut << X.subscript(i,j) << " ";
      else
        fOut << X.subscript(i,j) + 1 << " ";
    }
    write_value(fOut, X.value(i));
    fOut << std::endl;
  }

  return;
}

template <typename ttb_real, typename ExecSpace>
void Genten::print_sptensor (const Genten::SptensorT<ttb_real,ExecSpace>& X,
                             std::ostream& fOut,
                             const std::string& name)
{
  fOut << "-----------------------------------" << std::endl;
  if (name.empty())
    fOut << "sptensor" << std::endl;
  else
    fOut << name << std::endl;
  fOut << "-----------------------------------" << std::endl;

  ttb_indx  nDims = X.ndims();

  fOut << "Ndims = " << nDims << std::endl;
  fOut << "Size = [ ";
  for (ttb_indx  i = 0; i < nDims; i++)
  {
    fOut << X.size(i) << " ";
  }
  fOut << "]" << std::endl;

  fOut << "NNZ = " << X.nnz() << std::endl;

  // Write out each element.
  for (ttb_indx  i = 0; i < X.nnz(); i++)
  {
    fOut << "X(";
    for (ttb_indx  j = 0; j < nDims; j++)
    {
      fOut << X.subscript(i,j);
      if (j == (nDims - 1))
      {
        fOut << ") = ";
      }
      else
      {
        fOut << ",";
      }
    }
    fOut << X.value(i) << std::endl;
  }

  fOut << "-----------------------------------" << std::endl;
  return;
}


//----------------------------------------------------------------------
//  METHODS FOR FacMatrix (type "matrix")
//----------------------------------------------------------------------

template <typename ttb_real>
void Genten::import_matrix (const std::string         & fName,
                            Genten::FacMatrixT<ttb_real,Genten::DefaultHostExecutionSpace> & X)
{
  std::ifstream fIn(fName.c_str());
  import_matrix(fIn, X);

  verifyEOF(fIn, "Genten::import_matrix");
  fIn.close();
  return;
}

template <typename ttb_real>
void Genten::import_matrix (std::ifstream       & fIn,
                            Genten::FacMatrixT<ttb_real,Genten::DefaultHostExecutionSpace> & X)
{
  if (fIn.is_open() == false)
  {
    Genten::error("Genten::import_matrix - cannot open input file.");
  }

  std::string  sType;
  bool    bStartAtZero;
  bool    bComplex;
  get_import_type(fIn, sType, bStartAtZero, bComplex);
  if ((sType != "facmatrix") && (sType != "matrix"))
  {
    Genten::error("Genten::import_matrix - data type header is not 'matrix'.");
  }
  check_import_complex<ttb_real>(bComplex, "Genten::import_matrix");
  //TBD support bStartAtZero

  // Process second and third lines.
  Genten::IndxArray  naModes(1);
  read_positive_ints (fIn, naModes, "Genten::import_matrix, number of dimensions should be 2");
  if (naModes[0] != 2)
  {
    Genten::error("Genten::import_matrix - illegal number of dimensions");
  }
  Genten::IndxArray  naTmp(2);
  read_positive_ints (fIn, naTmp, "Genten::import_matrix, line 3");
  ttb_indx nRows = naTmp[0];
  ttb_indx nCols = naTmp[1];

  X = Genten::FacMatrixT<ttb_real,Genten::DefaultHostExecutionSpace>(nRows, nCols);

  // Read the remaining lines, expecting one row of values per line.
  // Extra lines are ignored (allowing for multiple matrices in one file).
  std::string s;
  for (ttb_indx  i = 0; i < nRows; i++)
  {
    if (getLineContent(fIn,s) == 0)
    {
      std::ostringstream  sErrMsg;
      sErrMsg << "Genten::import_matrix - error reading row " << i
              << " of " << nRows;
      Genten::error(sErrMsg.str());
    }
    std::istringstream ss(s);
    for (ttb_indx  j = 0; j < nCols; j++)
    {
      if (!read_value(ss, X.entry(i,j), bComplex))
      {
        std::ostringstream  sErrMsg;
        sErrMsg << "Genten::import_matrix - error reading column " << j
                << " of row " << i << " (out of " << nRows << " rows)";
        Genten::error(sErrMsg.str());
      }
    }
    if (ss.eof() == false && !is_white_space(ss))
    {
      std::ostringstream  sErrMsg;
      sErrMsg << "Genten::import_matrix - too many values"
              << " (or extra characters) in row " << i;
      Genten::error(sErrMsg.str());
    }
  }

  return;
}

template <typename ttb_real>
void Genten::export_matrix (const std::string    & fName,
                            const Genten::FacMatrixT<ttb_real,Genten::DefaultHostExecutionSpace> & X)
{
  export_matrix (fName, X, true, 15);
  return;
}

template <typename ttb_real>
void Genten::export_matrix (const std::string    & fName,
                            const Genten::FacMatrixT<ttb_real,Genten::DefaultHostExecutionSpace> & X,
                            const bool           & bUseScientific,
                            const int            & nDecimalDigits)
{
  std::ofstream fOut(fName.c_str());
  if (fOut.is_open() == false)
  {
    Genten::error("Genten::export_matrix - cannot create output file.");
  }

  export_matrix(fOut, X, bUseScientific, nDecimalDigits);
  fOut.close();
  return;
}

template <typename ttb_real>
void Genten::export_matrix (      std::ofstream  & fOut,
                                  const Genten::FacMatrixT<ttb_real,Genten::DefaultHostExecutionSpace> & X,
                                  const bool           & bUseScientific,
                                  const int            & nDecimalDigits)
{
  if (fOut.is_open() == false)
  {
    Genten::error("Genten::export_matrix - cannot create output file.");
  }

  // Write the data type header.
  fOut << "matrix" << complex_modifier<ttb_real>() << std::endl;

  // Write the number of modes and size of each mode,
  // consistent with Matlab Genten.
  fOut << "2" << std::endl;
  fOut << X.nRows() << " " << X.nCols() << std::endl;

  // Apply formatting rules for elements.
  if (bUseScientific)
    fOut << std::setiosflags(std::ios::scientific);
  else
    fOut << std::fixed;
  fOut << std::setprecision(nDecimalDigits);

  // Write elements for each row on one line.
  for (ttb_indx  i = 0; i < X.nRows(); i++)
  {
    for (ttb_indx  j = 0; j < X.nCols(); j++)
    {
      if (j > 0)
        fOut << " ";
      write_value(fOut, X.entry(i,j));
    }
    fOut << std::endl;
  }

  return;
}

template <typename ttb_real, typename ExecSpace>
void Genten::print_matrix (const Genten::FacMatrixT<ttb_real,ExecSpace> & X,
                           std::ostream& fOut,
                           const std::string& name)
{
  fOut << "-----------------------------------" << std::endl;
  if (name.empty())
    fOut << "matrix" << complex_modifier<ttb_real>() << std::endl;
  else
    fOut << name << std::endl;
  fOut << "-----------------------------------" << std::endl;

  fOut << "Size = [ " << X.nRows() << " " << X.nCols() << " ]" << std::endl;

  for (ttb_indx  j = 0; j < X.nCols(); j++)
  {
    for (ttb_indx  i = 0; i < X.nRows(); i++)
    {
      fOut << "X(" << i << "," << j << ") = " << X.entry(i,j) << std::endl;
    }
  }

  fOut << "-----------------------------------" << std::endl;
  return;
}


//----------------------------------------------------------------------
//  METHODS FOR Ktensor (type "ktensor")
//----------------------------------------------------------------------

template <typename ttb_real>
void Genten::import_ktensor (const std::string  & fName,
                             Genten::KtensorT<ttb_real,Genten::DefaultHostExecutionSpace> & X)
{
  std::ifstream fIn(fName.c_str());
  import_ktensor (fIn, X);

  verifyEOF(fIn, "Genten::import_ktensor");
  fIn.close();
  return;
}

template <typename ttb_real>
void Genten::import_ktensor (std::ifstream & fIn,
                             Genten::KtensorT<ttb_real,Genten::DefaultHostExecutionSpace>  & X)
{
  if (fIn.is_open() == false)
  {
    Genten::error("Genten::import_ktensor - cannot open input file.");
  }

  std::string  sType;
  bool    bStartAtZero;
  bool    bComplex;
  get_import_type(fIn, sType, bStartAtZero, bComplex);
  if (sType != "ktensor")
  {
    Genten::error("Genten::import_ktensor - data type header is not 'ktensor'.");
  }
  check_import_complex<ttb_real>(bComplex, "Genten::import_ktensor");
  //TBD support bStartAtZero

  Genten::IndxArray  naModes(1);
  read_positive_ints (fIn, naModes, "Genten::import_ktensor, line 2");
  Genten::IndxArray  naSizes(naModes[0]);
  read_positive_ints (fIn, naSizes, "Genten::import_ktensor, line 3");
  Genten::IndxArray  naComps(1);
  read_positive_ints (fIn, naComps, "Genten::import_ktensor, line 4");

  X = Genten::KtensorT<ttb_real,Genten::DefaultHostExecutionSpace>(naComps[0], naModes[0]);

  // Read the factor weights.
  std::string  s;
  if (getLineContent(fIn,s) == 0)
  {
    Genten::error("Genten::import_ktensor - cannot read line with weights");
  }
  Genten::ArrayT<ttb_real,Genten::DefaultHostExecutionSpace>  daWeights(naComps[0]);
  std::istringstream ss(s);
  for (ttb_indx  i = 0; i < naComps[0]; i++)
  {
    if (!read_value(ss, daWeights[i], bComplex))
    {
      std::ostringstream  sErrMsg;
      sErrMsg << "Genten::import_ktensor - error reading weight " << i;
      Genten::error(sErrMsg.str());
    }
    if (Genten::real(daWeights[i]) < 0.0)
    {
      Genten::error("Genten::import_ktensor - factor weight cannot be negative");
    }
  }
  if (ss.eof() == false && !is_white_space(ss))
  {
    std::ostringstream  sErrMsg;
    sErrMsg << "Genten::import_ktensor - too many values"
            << " (or extra characters) in weights vector";
    Genten::error(sErrMsg.str());
  }
  X.setWeights(daWeights);

  // Read the factor matrices.
  for (ttb_indx  i = 0; i < naModes[0]; i++)
  {
    Genten::FacMatrixT<ttb_real,Genten::DefaultHostExecutionSpace> nextFactor;
    import_matrix (fIn, nextFactor);
    if (   (nextFactor.nRows() != naSizes[i])
           || (nextFactor.nCols() != naComps[0]) )
    {
      std::ostringstream  sErrMsg;
      sErrMsg << "Genten::import_ktensor - factor matrix " << i
              << " is not the correct size"
              << ", expecting " << naSizes[i] << " by " << naComps[0];
      Genten::error(sErrMsg.str());
    }
    X.set_factor(i, nextFactor);
  }

  return;
}

template <typename ttb_real>
void Genten::export_ktensor (const std::string  & fName,
                             const Genten::KtensorT<ttb_real,Genten::DefaultHostExecutionSpace> & X)
{
  export_ktensor (fName, X, true, 15);
  return;
}

template <typename ttb_real>
void Genten::export_ktensor (const std::string  & fName,
                             const Genten::KtensorT<ttb_real,Genten::DefaultHostExecutionSpace> & X,
                             const bool         & bUseScientific,
                             const int          & nDecimalDigits)
{
  std::ofstream fOut(fName.c_str());
  if (fOut.is_open() == false)
  {
    Genten::error("Genten::export_ktensor - cannot create output file.");
  }

  export_ktensor(fOut, X, bUseScientific, nDecimalDigits);
  fOut.close();
  return;
}

template <typename ttb_real>
void Genten::export_ktensor (      std::ofstream & fOut,
                                   const Genten::KtensorT<ttb_real,Genten::DefaultHostExecutionSpace>  & X,
                                   const bool          & bUseScientific,
                                   const int           & nDecimalDigits)
{
  if (fOut.is_open() == false)
  {
    Genten::error("Genten::export_ktensor - cannot create output file.");
  }

  // Write the data type header.
  fOut << "ktensor" << complex_modifier<ttb_real>() << std::endl;

  // Write the header lines containing sizes.
  fOut << X.ndims() << std::endl;
  for (ttb_indx  i = 0; i < X.ndims(); i++)
  {
    if (i > 0)
      fOut << " ";
    fOut << X[i].nRows();
  }
  fOut << std::endl;
  fOut << X.ncomponents() << std::endl;

  // Apply formatting rules for elements.
  if (bUseScientific)
    fOut << std::setiosflags(std::ios::scientific);
  else
    fOut << std::fixed;
  fOut << std::setprecision(nDecimalDigits);

  // Write the weights on one line.
  for (ttb_indx  i = 0; i < X.ncomponents(); i++)
  {
    if (i > 0)
      fOut << " ";
    write_value(fOut, X.weights(i));
  }
  fOut << std::endl;

  // Write the factor matrices.
  for (ttb_indx  i = 0; i < X.ndims(); i++)
  {
    export_matrix(fOut, X[i], bUseScientific, nDecimalDigits);
  }

  return;
}

template <typename ttb_real, typename ExecSpace>
void Genten::print_ktensor (const Genten::KtensorT<ttb_real,ExecSpace>& X,
                            std::ostream& fOut,
                            const std::string& name)
{
  fOut << "-----------------------------------" << std::endl;
  if (name.empty())
    fOut << "ktensor" << complex_modifier<ttb_real>() << std::endl;
  else
    fOut << name << std::endl;
  fOut << "-----------------------------------" << std::endl;

  ttb_indx nd = X.ndims();
  ttb_indx nc = X.ncomponents();
  fOut << "Ndims = " << nd <<"    Ncomps = " << nc << std::endl;

  fOut << "Size = [ ";
  for (ttb_indx  k = 0; k < nd; k++)
  {
    fOut << X[k].nRows() << ' ';
  }
  fOut << "]" << std::endl;

  fOut << "Weights = [ ";
  for (ttb_indx  k = 0; k < nc; k++)
  {
    fOut << X.weights(k) << ' ';
  }
  fOut << "]" << std::endl;

  for (ttb_indx  k = 0; k < nd; k++)
  {
    fOut << "Factor " << k << std::endl;
    for (ttb_indx  j = 0; j < X[k].nCols(); j++)
    {
      for (ttb_indx  i = 0; i < X[k].nRows(); i++)
      {
        fOut << "f" << k << "(" << i << "," << j << ") = "
             << X[k].entry(i,j) << std::endl;
      }
    }
  }

  fOut << "-----------------------------------" << std::endl;
  return;
}

//----------------------------------------------------------------------
//  UTILITY METHODS
//----------------------------------------------------------------------

//! Read the next line with useful content from an opened stream.
/*!
 *  Read a line from an opened stream, dropping the '\n' character.
 *  Skip over lines containing comments that begin with "//".
 *  For platform independence, check if the last character is '\r'
 *  (Windows text file) and remove if it is.
 *
 *  For better read performance, this no longer checks for blank lines,
 *  which can easily double the cost of reading the tensor.
 *  If that is important, we can maybe make it optional.
 *
 *  @param[in]  fIn  Input stream.
 *  @param[out] str  String variable where content is put.
 *  @return          number of lines read, including the content line,
 *                   or zero if EOF reacehd.
 */
int Genten::getLineContent (std::istream  & fIn,
                            std::string   & str)
{
  int  nNumLines = 0;
  while (true)
  {
    getline(fIn, str);
    if (fIn.eof() == true)
    {
      str = "";
      return( 0 );
    }
    nNumLines++;

    // Remove end-of-line character(s).
    int  nLast = (int) str.size();
    if (str[nLast-1] == '\r')
      str.erase(nLast-1, 1);

    // Remove comment lines
    if ((str[0] != '/') || (str[1] != '/'))
      return( nNumLines );
  }
}

//! Split a string based on white space characters into tokens.
/*!
 *  Find tokens separated by white space (blank and tab).  Consecutive
 *  white space characters are treated as a single separator.
 *
 *  @param[in] str      String to split.
 *  @param[out] tokens  Vector of token strings.
 *  @param[in] sDelims  String of single-character delimiters,
 *                      defaults to blank and tab.
 */
void Genten::splitStr (const std::string         &  str,
                       std::vector<std::string> &  tokens,
                       const std::string         &  sDelims)
{
  size_t  nStart;
  size_t  nEnd = 0;
  while (nEnd < str.size())
  {
    nStart = nEnd;
    // Skip past any initial delimiter characters.
    while (   (nStart < str.size())
              && (sDelims.find(str[nStart]) != std::string::npos))
    {
      nStart++;
    }
    nEnd = nStart;

    // Find the end of the token.
    while (   (nEnd < str.size())
              && (sDelims.find(str[nEnd]) == std::string::npos))
    {
      nEnd++;
    }

    // Save the token if nonempty.
    if (nEnd - nStart != 0)
    {
      tokens.push_back (std::string(str, nStart, nEnd - nStart));
    }
  }

  return;
}

std::pair<std::shared_ptr<std::istream>,std::shared_ptr<std::istream>>
Genten::createCompressedInputFileStream(const std::string& filename)
{
#ifdef HAVE_BOOST
  auto file = std::make_shared<std::ifstream>(filename, std::ios_base::in | std::ios_base::binary);
  if (!*file)
    Genten::error("Cannot open input file: " + filename);
  auto in = std::make_shared<boost::iostreams::filtering_stream<boost::iostreams::input> >();
  in->push(boost::iostreams::gzip_decompressor());
  in->push(*file);
  return std::make_pair<std::shared_ptr<std::istream>,std::shared_ptr<std::istream> >(in,file);
#else
  Genten::error("Compression option requires Boost enabled.");
  return std::make_pair<std::shared_ptr<std::istream>,std::shared_ptr<std::istream> >(nullptr,nullptr);
#endif
}

#define INST_SCALAR_MACRO(SCALAR) \
  template void import_tensor<SCALAR>(std::istream& fIn, \
                      Genten::TensorT<SCALAR,Genten::DefaultHostExecutionSpace>& X); \
  template void import_tensor<SCALAR>(const std::string& fName, \
                      Genten::TensorT<SCALAR,Genten::DefaultHostExecutionSpace>& X, \
                      const bool bCompressed); \
  template void export_tensor<SCALAR>(const std::string& fName, \
                      const Genten::TensorT<SCALAR,Genten::DefaultHostExecutionSpace>& X, \
                      const bool bUseScientific, \
                      const int nDecimalDigits, \
                      const bool bCompressed); \
  template void export_tensor<SCALAR>(std::ostream& fOut, \
                      const Genten::TensorT<SCALAR,Genten::DefaultHostExecutionSpace>& X, \
                      const bool bUseScientific, \
                      const int nDecimalDigits); \
  template void import_sptensor<SCALAR>(std::istream& fIn, \
                        Genten::SptensorT<SCALAR,Genten::DefaultHostExecutionSpace>& X, \
                        const ttb_indx index_base, \
                        const bool verbose); \
  template void import_sptensor<SCALAR>(const std::string& fName, \
                        Genten::SptensorT<SCALAR,Genten::DefaultHostExecutionSpace>& X, \
                        const ttb_indx index_base, \
                        const bool bCompressed, \
                        const bool verbose); \
  template void export_sptensor<SCALAR>(const std::string& fName, \
                        const Genten::SptensorT<SCALAR,Genten::DefaultHostExecutionSpace>& X, \
                        const bool bUseScientific, \
                        const int nDecimalDigits, \
                        const bool bStartAtZero, \
                        const bool bCompressed); \
  template void export_sptensor<SCALAR>(std::ostream& fOut, \
                        const Genten::SptensorT<SCALAR,Genten::DefaultHostExecutionSpace>& X, \
                        const bool bUseScientific, \
                        const int nDecimalDigits, \
                        const bool bStartAtZero); \
  template void import_matrix<SCALAR>(const std::string    & fName, \
                     Genten::FacMatrixT<SCALAR,Genten::DefaultHostExecutionSpace> & X); \
  template void import_matrix<SCALAR>(std::ifstream  & fIn, \
                      Genten::FacMatrixT<SCALAR,Genten::DefaultHostExecutionSpace> & X); \
  template void export_matrix<SCALAR>(const std::string    & fName, \
                      const Genten::FacMatrixT<SCALAR,Genten::DefaultHostExecutionSpace> & X); \
  template void export_matrix<SCALAR>(const std::string    & fName, \
                      const Genten::FacMatrixT<SCALAR,Genten::DefaultHostExecutionSpace> & X, \
                      const bool           & bUseScientific, \
                      const int            & nDecimalDigits); \
  template void export_matrix<SCALAR>(      std::ofstream  & fOut, \
                            const Genten::FacMatrixT<SCALAR,Genten::DefaultHostExecutionSpace> & X, \
                            const bool           & bUseScientific, \
                            const int            & nDecimalDigits); \
  template void import_ktensor<SCALAR>(const std::string  & fName, \
                       Genten::KtensorT<SCALAR,Genten::DefaultHostExecutionSpace> & X); \
  template void import_ktensor<SCALAR>(std::ifstream & fIn, \
                       Genten::KtensorT<SCALAR,Genten::DefaultHostExecutionSpace>  & X); \
  template void export_ktensor<SCALAR>(const std::string  & fName, \
                       const Genten::KtensorT<SCALAR,Genten::DefaultHostExecutionSpace> & X); \
  template void export_ktensor<SCALAR>(const std::string  & fName, \
                       const Genten::KtensorT<SCALAR,Genten::DefaultHostExecutionSpace> & X, \
                       const bool         & bUseScientific, \
                       const int          & nDecimalDigits); \
  template void export_ktensor<SCALAR>(      std::ofstream & fOut, \
                             const Genten::KtensorT<SCALAR,Genten::DefaultHostExecutionSpace>  & X, \
                             const bool          & bUseScientific, \
                             const int           & nDecimalDigits); \

GENTEN_INST_SCALAR(INST_SCALAR_MACRO)

#define INST_MACRO(SCALAR,SPACE)                                               \
  template void print_tensor (const Genten::TensorT<SCALAR,SPACE>& X,          \
                              std::ostream& fOut,                       \
                              const std::string& name);                 \
  template void print_sptensor (const Genten::SptensorT<SCALAR,SPACE>& X,      \
                                std::ostream& fOut,                     \
                                const std::string& name);               \
  template void print_ktensor (const Genten::KtensorT<SCALAR,SPACE>& X,        \
                               std::ostream& fOut,                      \
                               const std::string& name);                \
  template void print_matrix (const Genten::FacMatrixT<SCALAR,SPACE>& X,       \
                              std::ostream& fOut,                       \
                              const std::string& name);

GENTEN_INST(INST_MACRO)
