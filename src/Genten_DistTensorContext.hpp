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
// DATA, OR PROFITS; OR BUSINESS TTB_INDXERRUPTION) HOWEVER CAUSED AND ON ANY
// THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
// (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
// OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
// ************************************************************************
//@HEADER

#pragma once

#include <random>

#include "Genten_Ptree.hpp"
#include "Genten_SmallVector.hpp"
#include "Genten_DistContext.hpp"
#include "Genten_Pmap.hpp"
#include "Genten_Sptensor.hpp"
#include "Genten_Tensor.hpp"
#include "Genten_AlgParams.hpp"
#include "Genten_TensorIO.hpp"

#include "CMakeInclude.h"
#if defined(HAVE_DIST)
#include <cmath>
#include <memory>
#include "Genten_Tpetra.hpp"
#include "Genten_DistFacMatrix.hpp"
#endif

namespace Genten {

#if defined(HAVE_DIST)

// Forward declarations
template <typename ttb_real> struct SpDataType;

// Class to describe and manipulate tensor data in a distributed context
template <typename ttb_real, typename ExecSpace>
class DistTensorContext {
public:
  DistTensorContext() = default;
  ~DistTensorContext() = default;

  DistTensorContext(DistTensorContext&&) = default;
  DistTensorContext(const DistTensorContext&) = default;
  DistTensorContext& operator=(DistTensorContext&&) = default;
  DistTensorContext& operator=(const DistTensorContext&) = default;

  template <typename ExecSpaceSrc>
  DistTensorContext(const DistTensorContext<ttb_real,ExecSpaceSrc>& src);

  std::tuple< SptensorT<ttb_real,ExecSpace>, TensorT<ttb_real,ExecSpace> >
  distributeTensor(const ptree& tree,
                   const AlgParams& algParams);
  std::tuple< SptensorT<ttb_real,ExecSpace>, TensorT<ttb_real,ExecSpace> >
  distributeTensor(const std::string& file,
                   const ttb_indx index_base,
                   const bool compressed,
                   const ptree& tree,
                   const AlgParams& algParams);
  template <typename ExecSpaceSrc>
  SptensorT<ttb_real,ExecSpace> distributeTensor(const SptensorT<ttb_real,ExecSpaceSrc>& X,
                                        const AlgParams& algParams = AlgParams());
  template <typename ExecSpaceSrc>
  TensorT<ttb_real,ExecSpace> distributeTensor(const TensorT<ttb_real,ExecSpaceSrc>& X,
                                      const AlgParams& algParams = AlgParams());
  template <typename ExecSpaceSrc>
  TensorT<ttb_real,ExecSpace> distributeTensor(const TensorT<ttb_real,ExecSpaceSrc>& X,
				      const std::vector<small_vector<ttb_indx>>& global_blocking,
				      const small_vector<ttb_indx>& parallel_map,
                                      const AlgParams& algParams = AlgParams());

  // Parallel info
  ttb_indx ndims() const { return global_dims_.size(); }
  const std::vector<ttb_indx>& dims() const { return global_dims_; }
  static ttb_indx nprocs() { return DistContext::nranks(); }
  static ttb_indx gridRank() { return DistContext::rank(); }
  const std::vector<small_vector<ttb_indx>>& blocking() const { return global_blocking_; }

  // Processor map for communication
  const ProcessorMap& pmap() const { return *pmap_; }
  std::shared_ptr<const ProcessorMap> pmap_ptr() const { return pmap_; }

#ifdef HAVE_TPETRA
  Teuchos::RCP<const tpetra_map_type<ExecSpace> >
  getFactorMap(unsigned n) const {
    return factorMap[n];
  }
  Teuchos::RCP<const tpetra_map_type<ExecSpace> >
  getOverlapFactorMap(unsigned n) const {
    return overlapFactorMap[n];
  }
#endif

  // Sptensor operations
  magnitude_t<ttb_real> globalNorm(const SptensorT<ttb_real,ExecSpace>& X) const;
  ttb_indx globalNNZ(const SptensorT<ttb_real,ExecSpace>& X) const;
  ttb_real globalNumelFloat(const SptensorT<ttb_real,ExecSpace>& X) const;
  template <typename ExecSpaceDst>
  SptensorT<ttb_real,ExecSpaceDst> importToRoot(const SptensorT<ttb_real,ExecSpace>& u) const;

  // Tensor operations
  magnitude_t<ttb_real> globalNorm(const TensorT<ttb_real,ExecSpace>& X) const;
  ttb_indx globalNNZ(const TensorT<ttb_real,ExecSpace>& X) const;
  ttb_real globalNumelFloat(const TensorT<ttb_real,ExecSpace>& X) const;

  // Ktensor operations
  magnitude_t<ttb_real> globalNorm(const KtensorT<ttb_real,ExecSpace>& X) const;
  template <typename ExecSpaceSrc>
  KtensorT<ttb_real,ExecSpace> exportFromRoot(const KtensorT<ttb_real,ExecSpaceSrc>& u) const;
  template <typename ExecSpaceDst>
  KtensorT<ttb_real,ExecSpaceDst> importToRoot(const KtensorT<ttb_real,ExecSpace>& u) const;
  template <typename ExecSpaceDst>
  KtensorT<ttb_real,ExecSpaceDst> importToAll(const KtensorT<ttb_real,ExecSpace>& u) const;
  void allReduce(KtensorT<ttb_real,ExecSpace>& u,
                 const bool divide_by_grid_size = false) const;
  void exportToFile(const KtensorT<ttb_real,ExecSpace>& u,
                    const std::string& file_name) const;

  // Factor matrix operations
  template <typename ExecSpaceSrc>
  FacMatrixT<ttb_real,ExecSpace> exportFromRoot(const ttb_indx dim, const FacMatrixT<ttb_real,ExecSpaceSrc>& u) const;
  template <typename ExecSpaceDst>
  FacMatrixT<ttb_real,ExecSpaceDst> importToRoot(const ttb_indx dim, const FacMatrixT<ttb_real,ExecSpace>& u) const;

  // Initial guess computations
  KtensorT<ttb_real,ExecSpace> readInitialGuess(const std::string& file_name) const;
  KtensorT<ttb_real,ExecSpace> randomInitialGuess(const SptensorT<ttb_real,ExecSpace>& X,
                                         const ttb_indx rank,
                                         const ttb_indx seed,
                                         const bool prng,
                                         const bool scale_guess_by_norm_x,
                                         const std::string& dist_method) const;
  KtensorT<ttb_real,ExecSpace> randomInitialGuess(const TensorT<ttb_real,ExecSpace>& X,
                                         const ttb_indx rank,
                                         const ttb_indx seed,
                                         const bool prng,
                                         const bool scale_guess_by_norm_x,
                                         const std::string& dist_method) const;
  KtensorT<ttb_real,ExecSpace> computeInitialGuess(const SptensorT<ttb_real,ExecSpace>& X,
                                          const ptree& input) const;

private:
  SptensorT<ttb_real,ExecSpace>
  distributeTensorImpl(const SptensorT<ttb_real,DefaultHostExecutionSpace>& X, const AlgParams& algParams);
  TensorT<ttb_real,ExecSpace>
  distributeTensorImpl(const TensorT<ttb_real,DefaultHostExecutionSpace>& X, const AlgParams& algParams,
                       const std::vector<small_vector<ttb_indx>>& global_blocking=std::vector<small_vector<ttb_indx>>(),
                       const small_vector<ttb_indx>& parallel_map=small_vector<ttb_indx>());


  SptensorT<ttb_real,ExecSpace> distributeTensorData(
    const std::vector<SpDataType<ttb_real>>& Tvec,
    const std::vector<ttb_indx>& TensorDims,
    const std::vector<small_vector<ttb_indx>>& blocking,
    const ProcessorMap& pmap,
    const AlgParams& algParams);
  TensorT<ttb_real,ExecSpace> distributeTensorData(
    const std::vector<ttb_real>& Tvec,
    const ttb_indx global_nnz, const ttb_indx global_offset,
    const std::vector<ttb_indx>& TensorDims,
    const std::vector<small_vector<ttb_indx>>& blocking,
    const TensorLayout layout,
    const ProcessorMap& pmap,
    const AlgParams& algParams,
    bool redistribute_needed = true);

  std::vector<ttb_indx> local_dims_;
  std::vector<ttb_indx> global_dims_;
  std::vector<ttb_indx> ktensor_local_dims_;
  std::vector<ttb_indx> ktensor_local_offsets_;
  std::shared_ptr<ProcessorMap> pmap_;
  std::vector<small_vector<ttb_indx>> global_blocking_;

  Dist_Update_Method::type dist_method;

#ifdef HAVE_TPETRA
  Teuchos::RCP<const Teuchos::Comm<int> > tpetra_comm;
  std::vector< Teuchos::RCP<const tpetra_map_type<ExecSpace> > > factorMap;
  std::vector< Teuchos::RCP<const tpetra_map_type<ExecSpace> > > overlapFactorMap;
#endif

  MPI_Datatype mpiElemType_ = DistContext::toMpiType<ttb_real>();

  template <typename T, typename ExecSpaceSrc> friend class DistTensorContext;
};

template <typename ttb_real, typename ExecSpace>
template <typename ExecSpaceSrc>
DistTensorContext<ttb_real,ExecSpace>::
DistTensorContext(const DistTensorContext<ttb_real,ExecSpaceSrc>& src) :
  local_dims_(src.local_dims_),
  global_dims_(src.global_dims_),
  ktensor_local_dims_(src.ktensor_local_dims_),
  ktensor_local_offsets_(src.ktensor_local_offsets_),
  pmap_(src.pmap_),
  global_blocking_(src.global_blocking_)
{
#ifdef HAVE_TPETRA
  tpetra_comm = src.tpetra_comm;
  const ttb_indx ndims = src.factorMap.size();
  factorMap.resize(ndims);
  overlapFactorMap.resize(ndims);
  auto create_and_copy_map = [](const tpetra_map_type<ExecSpaceSrc>& map) {
    auto gids_src = map.getMyGlobalIndices();
    Kokkos::View<tpetra_go_type*,ExecSpace> gids("gids", gids_src.extent(0));
    deep_copy(gids, gids_src);
    return Teuchos::rcp(new tpetra_map_type<ExecSpace>(
        map.getGlobalNumElements(), gids, map.getIndexBase(), map.getComm()));
  };
  for (ttb_indx dim=0; dim<ndims; ++dim) {
    factorMap[dim]          = create_and_copy_map(*src.factorMap[dim]);
    overlapFactorMap[dim]   = create_and_copy_map(*src.overlapFactorMap[dim]);
  }
#endif
}

template <typename ttb_real, typename ExecSpace>
template <typename ExecSpaceSrc>
SptensorT<ttb_real,ExecSpace>
DistTensorContext<ttb_real,ExecSpace>::
distributeTensor(const SptensorT<ttb_real,ExecSpaceSrc>& X, const AlgParams& algParams)
{
  dist_method = algParams.dist_update_method;
  SptensorT<ttb_real,DefaultHostExecutionSpace> X_host = create_mirror_view(X);
  deep_copy(X_host, X);
  return distributeTensorImpl(X_host, algParams);
}

template <typename ttb_real, typename ExecSpace>
template <typename ExecSpaceSrc>
TensorT<ttb_real,ExecSpace>
DistTensorContext<ttb_real,ExecSpace>::
distributeTensor(const TensorT<ttb_real,ExecSpaceSrc>& X, const AlgParams& algParams)
{
  dist_method = algParams.dist_update_method;
  TensorT<ttb_real,DefaultHostExecutionSpace> X_host = create_mirror_view(X);
  deep_copy(X_host, X);
  return distributeTensorImpl(X_host, algParams);
}

template <typename ttb_real, typename ExecSpace>
template <typename ExecSpaceDst>
SptensorT<ttb_real,ExecSpaceDst>
DistTensorContext<ttb_real,ExecSpace>::
importToRoot(const SptensorT<ttb_real,ExecSpace>& u) const
{
  const int num_procs = pmap_->gridSize();
  const int rank = pmap_->gridRank();
  const int my_nnz = u.nnz();
  const int nd = u.ndims();

  // Get number of nonzeros on each processor
  std::vector<int> nnzs(num_procs);
  MPI_Gather(&my_nnz, 1, MPI_INT, nnzs.data(), 1, MPI_INT, 0, pmap_->gridComm());

  // Compute data sizes to receive from each processor
  std::vector<int> counts(num_procs);
  std::vector<int> displs(num_procs);
  ttb_indx total_nnz = 0;
  if (rank == 0) {
    for (int i=0; i<num_procs; ++i) {
      total_nnz += nnzs[i];
      counts[i] = nnzs[i]*sizeof(SpDataType<ttb_real>);
    }
  
    displs[0] = 0;
    for (int i=1; i<num_procs; ++i)
      displs[i] = displs[i-1] + counts[i-1];
  }

  // Copy u to host
  SptensorT<ttb_real,DefaultHostExecutionSpace> uh = create_mirror_view(Genten::DefaultHostExecutionSpace(), u);
  deep_copy(uh,u);

  // Copy tensor into send buffer (using GIDs)
#ifdef HAVE_TPETRA
  const bool use_tpetra = (tpetra_comm != Teuchos::null);
#else
  const bool use_tpetra = false;
#endif
  std::vector<SpDataType<ttb_real>> Tvec(my_nnz);
  if (use_tpetra) {
    for (int i=0; i<my_nnz; ++i) {
      Tvec[i].val = uh.value(i);
      for (int j=0; j<nd; ++j)
        Tvec[i].coo[j] = uh.globalSubscript(i,j);
    }
  }
  else {
    // It would be nice if we had GIDs for non-tpetra, or had lower_bound set correctly,
    // but that doesn't appear to be the case, so we need to recompute it
    std::vector<int> lower(nd);
    for (int i=0; i<nd; ++i)
      lower[i] = global_blocking_[i][pmap_->gridCoord(i)];
    for (int i=0; i<my_nnz; ++i) {
      Tvec[i].val = uh.value(i);
      for (int j=0; j<nd; ++j)
        Tvec[i].coo[j] = uh.subscript(i,j)+lower[j];
    }
  }

  // Gather tensors from all procs
  std::vector<SpDataType<ttb_real>> gatheredTensor(total_nnz);
  MPI_Gatherv(Tvec.data(), Tvec.size()*sizeof(SpDataType<ttb_real>), MPI_BYTE,
              gatheredTensor.data(), counts.data(), displs.data(),
              MPI_BYTE, 0, pmap_->gridComm());

  // Get global dimensions
  IndxArray global_size(nd);
  for (int i=0; i<nd; ++i)
    global_size[i] = global_dims_[i];

  // Create gathered tensor
  SptensorT<ttb_real,DefaultHostExecutionSpace> vh;
  if (rank == 0) {
    vh = SptensorT<ttb_real,DefaultHostExecutionSpace>(global_size, total_nnz);
    for (ttb_indx i=0; i<total_nnz; ++i) {
      vh.value(i) = gatheredTensor[i].val;
      for (int j=0; j<nd; ++j) {
        vh.subscript(i,j) = gatheredTensor[i].coo[j];
      }
    }
  }
  SptensorT<ttb_real,ExecSpaceDst> v = create_mirror_view(ExecSpaceDst(), vh);
  deep_copy(v, vh);

  return v;
}

template <typename ttb_real, typename ExecSpace>
template <typename ExecSpaceSrc>
TensorT<ttb_real,ExecSpace>
DistTensorContext<ttb_real,ExecSpace>::
distributeTensor(const TensorT<ttb_real,ExecSpaceSrc>& X, const std::vector<small_vector<ttb_indx>>& global_blocking, const small_vector<ttb_indx>& parallel_map, const AlgParams& algParams)
{
  dist_method = algParams.dist_update_method;
  TensorT<ttb_real,DefaultHostExecutionSpace> X_host = create_mirror_view(X);
  deep_copy(X_host, X);
  return distributeTensorImpl(X_host, algParams, global_blocking, parallel_map);
}

template <typename ttb_real, typename ExecSpace>
template <typename ExecSpaceSrc>
KtensorT<ttb_real,ExecSpace>
DistTensorContext<ttb_real,ExecSpace>::
exportFromRoot(const KtensorT<ttb_real,ExecSpaceSrc>& u) const
{
  const ttb_indx nd = u.ndims();
  const ttb_indx nc = u.ncomponents();

  // Handle case when u is empty
  if (nc == 0 || nd == 0) {
    return KtensorT<ttb_real,ExecSpace>();
  }

  gt_assert(ttb_indx(global_dims_.size()) == nd);

  Genten::KtensorT<ttb_real,ExecSpace> exp = Genten::KtensorT<ttb_real,ExecSpace>(nc, nd);
  deep_copy(exp.weights(), u.weights());

  // Broadcast ktensor values from 0 to all procs
  for (ttb_indx i=0; i<nd; ++i)
    pmap_->gridBcast(u[i].view().data(), u[i].view().span(), 0);
  pmap_->gridBcast(
    u.weights().values().data(), u.weights().values().span(),0);
  pmap_->gridBarrier();

  for (ttb_indx n=0; n<nd; ++n) {
    const ttb_indx num_my_rows = ktensor_local_dims_[n];
    const ttb_indx my_offset = ktensor_local_offsets_[n];

    // Copy our portion of u into exp
    FacMatrixT<ttb_real,ExecSpace> mat(num_my_rows, nc);
    auto rng = std::make_pair(my_offset, my_offset+num_my_rows);
    auto sub = Kokkos::subview(u[n].view(), rng, Kokkos::ALL);
    Kokkos::deep_copy(mat.view(), sub);
    exp.set_factor(n, mat);
  }

  exp.setProcessorMap(&pmap());
  return exp;
}

namespace {

template <typename T> bool isValueSame(T x) {
  T p[]{-x, x};
  MPI_Allreduce(MPI_IN_PLACE, p, 2, DistContext::toMpiType<T>(), MPI_MIN,
                DistContext::commWorld());
  return p[0] == -p[1];
}

// This check requires parallel communication so turn it off in optimized builds
#ifdef NDEBUG
template <typename ttb_real, typename ExecSpace>
bool weightsAreSame(const KtensorT<ttb_real,ExecSpace>&) {
  return true;
}
#else
template <typename ttb_real, typename ExecSpace>
bool weightsAreSame(const KtensorT<ttb_real,ExecSpace> &u) {
  auto w = u.weights();
  const ttb_indx wspan = w.values().span();
  if (!isValueSame(wspan)) {
    return false;
  }
  auto w_h = create_mirror_view(w);
  deep_copy(w_h, w);
  for (std::size_t i = 0; i < wspan; ++i) {
    if (!isValueSame(w_h[i])) {
      return false;
    }
  }
  return true;
}
#endif

} // namespace

template <typename ttb_real, typename ExecSpace>
template <typename ExecSpaceDst>
KtensorT<ttb_real,ExecSpaceDst>
DistTensorContext<ttb_real,ExecSpace>::
importToRoot(const KtensorT<ttb_real,ExecSpace>& u) const
{
  const ttb_indx nd = u.ndims();
  const ttb_indx nc = u.ncomponents();
  gt_assert(ttb_indx(global_dims_.size()) == nd);

  IndxArrayT<ExecSpaceDst> sizes_idx(nd);
  auto sizes_idx_host = create_mirror_view(sizes_idx);
  for (ttb_indx i=0; i<nd; ++i) {
    sizes_idx_host[i] = global_dims_[i];
  }
  deep_copy(sizes_idx, sizes_idx_host);

  KtensorT<ttb_real,ExecSpaceDst> out(nc, nd, sizes_idx);
  out.setMatrices(0.0);

  if (!weightsAreSame(u)) {
    throw std::string(
        "Ktensor weights are expected to be the same on all ranks");
  }
  deep_copy(out.weights(), u.weights());

  std::vector<int> recvcounts(pmap_->gridSize(), 0);
  std::vector<int> displs(pmap_->gridSize(), 0);
  for (ttb_indx n=0; n<nd; ++n) {
    const ttb_indx num_my_rows = ktensor_local_dims_[n];
    const ttb_indx my_offset = ktensor_local_offsets_[n];
    gt_assert(num_my_rows == u[n].nRows());

    // Send sizes and offsets to proc 0
    int my_send_size = num_my_rows*u[n].view().stride(0);
    int my_send_offset = my_offset*u[n].view().stride(0);
    MPI_Gather(&my_send_size, 1, MPI_INT, recvcounts.data(), 1, MPI_INT, 0,
               pmap_->gridComm());
    MPI_Gather(&my_send_offset, 1, MPI_INT, displs.data(), 1, MPI_INT, 0,
               pmap_->gridComm());

    // Now send the data
    MPI_Gatherv(u[n].view().data(), my_send_size,
                DistContext::toMpiType<ttb_real>(),
                out[n].view().data(), recvcounts.data(), displs.data(),
                DistContext::toMpiType<ttb_real>(), 0,
                pmap_->gridComm());
    pmap_->gridBarrier();

  }

  return out;
}

template <typename ttb_real, typename ExecSpace>
template <typename ExecSpaceDst>
KtensorT<ttb_real,ExecSpaceDst>
DistTensorContext<ttb_real,ExecSpace>::
importToAll(const KtensorT<ttb_real,ExecSpace>& u) const
{
  const ttb_indx nd = u.ndims();
  const ttb_indx nc = u.ncomponents();
  gt_assert(ttb_indx(global_dims_.size()) == nd);

  IndxArrayT<ExecSpaceDst> sizes_idx(nd);
  auto sizes_idx_host = create_mirror_view(sizes_idx);
  for (ttb_indx i=0; i<nd; ++i) {
    sizes_idx_host[i] = global_dims_[i];
  }
  deep_copy(sizes_idx, sizes_idx_host);

  KtensorT<ttb_real,ExecSpaceDst> out(nc, nd, sizes_idx);
  out.setMatrices(0.0);

  if (!weightsAreSame(u)) {
    throw std::string(
        "Ktensor weights are expected to be the same on all ranks");
  }
  deep_copy(out.weights(), u.weights());


  std::vector<int> recvcounts(pmap_->gridSize(), 0);
  std::vector<int> displs(pmap_->gridSize(), 0);
  for (ttb_indx n=0; n<nd; ++n) {
    const ttb_indx num_my_rows = ktensor_local_dims_[n];
    const ttb_indx my_offset = ktensor_local_offsets_[n];
    gt_assert(num_my_rows == u[n].nRows());

    // Send sizes and offsets to all procs
    int my_send_size = num_my_rows*u[n].view().stride(0);
    int my_send_offset = my_offset*u[n].view().stride(0);
    MPI_Allgather(&my_send_size, 1, MPI_INT, recvcounts.data(), 1, MPI_INT,
                  pmap_->gridComm());
    MPI_Allgather(&my_send_offset, 1, MPI_INT, displs.data(), 1, MPI_INT,
                  pmap_->gridComm());

    // Now send the data
    MPI_Allgatherv(u[n].view().data(), my_send_size,
                   DistContext::toMpiType<ttb_real>(),
                   out[n].view().data(), recvcounts.data(), displs.data(),
                   DistContext::toMpiType<ttb_real>(),
                   pmap_->gridComm());
    pmap_->gridBarrier();
  }

  return out;
}

template <typename ttb_real, typename ExecSpace>
template <typename ExecSpaceSrc>
FacMatrixT<ttb_real,ExecSpace>
DistTensorContext<ttb_real,ExecSpace>::
exportFromRoot(const ttb_indx dim, const FacMatrixT<ttb_real,ExecSpaceSrc>& u) const
{
  // Broadcast factor matrix values from 0 to all procs
  pmap_->gridBcast(u.view().data(), u.view().span(), 0);
  pmap_->gridBarrier();

  // Copy our portion of u into exp
  const ttb_indx num_my_rows = ktensor_local_dims_[dim];
  const ttb_indx my_offset = ktensor_local_offsets_[dim];
  FacMatrixT<ttb_real,ExecSpace> exp = FacMatrixT<ttb_real,ExecSpace>(num_my_rows, u.nCols());
  auto rng = std::make_pair(my_offset, my_offset+num_my_rows);
  auto sub = Kokkos::subview(u.view(), rng, Kokkos::ALL);
  Kokkos::deep_copy(exp.view(), sub);

  return exp;
}

template <typename ttb_real, typename ExecSpace>
template <typename ExecSpaceDst>
FacMatrixT<ttb_real,ExecSpaceDst>
DistTensorContext<ttb_real,ExecSpace>::
importToRoot(const ttb_indx dim, const FacMatrixT<ttb_real,ExecSpace>& u) const
{
  FacMatrixT<ttb_real,ExecSpaceDst> out(global_dims_[dim], u.nCols());

  const ttb_indx num_my_rows = ktensor_local_dims_[dim];
  const ttb_indx my_offset = ktensor_local_offsets_[dim];
  gt_assert(num_my_rows == u.nRows());

  // Send sizes and offsets to proc 0
  std::vector<int> recvcounts(pmap_->gridSize(), 0);
  std::vector<int> displs(pmap_->gridSize(), 0);
  int my_send_size = num_my_rows*u.view().stride(0);
  int my_send_offset = my_offset*u.view().stride(0);
  MPI_Gather(&my_send_size, 1, MPI_INT, recvcounts.data(), 1, MPI_INT, 0,
             pmap_->gridComm());
  MPI_Gather(&my_send_offset, 1, MPI_INT, displs.data(), 1, MPI_INT, 0,
             pmap_->gridComm());

  // Now send the data
  MPI_Gatherv(u.view().data(), my_send_size,
              DistContext::toMpiType<ttb_real>(),
              out.view().data(), recvcounts.data(), displs.data(),
              DistContext::toMpiType<ttb_real>(), 0,
              pmap_->gridComm());
  pmap_->gridBarrier();

  return out;
}

#else

template <typename ttb_real, typename ExecSpace>
class DistTensorContext {
public:
  DistTensorContext() = default;
  ~DistTensorContext() = default;

  DistTensorContext(DistTensorContext&&) = default;
  DistTensorContext(const DistTensorContext&) = default;
  DistTensorContext& operator=(DistTensorContext&&) = default;
  DistTensorContext& operator=(const DistTensorContext&) = default;

  template <typename ExecSpaceSrc>
  DistTensorContext(const DistTensorContext<ttb_real,ExecSpaceSrc>& src) :
    global_dims_(src.global_dims_),
    pmap_(src.pmap_),
    ktensor_local_dims_(src.ktensor_local_dims_) {}

  std::tuple< SptensorT<ttb_real,ExecSpace>, TensorT<ttb_real,ExecSpace> >
  distributeTensor(const ptree& tree,
                   const AlgParams& algParams);
  std::tuple< SptensorT<ttb_real,ExecSpace>, TensorT<ttb_real,ExecSpace> >
  distributeTensor(const std::string& file,
                   const ttb_indx index_base,
                   const bool compressed,
                   const ptree& tree,
                   const AlgParams& algParams);
  template <typename ExecSpaceSrc>
  SptensorT<ttb_real,ExecSpace> distributeTensor(const SptensorT<ttb_real,ExecSpaceSrc>& X,
                                        const AlgParams& algParams = AlgParams())
  {
    dist_method = algParams.dist_update_method;
    const ttb_indx ndims = X.ndims();
    global_dims_.resize(ndims);
    ktensor_local_dims_.resize(ndims);
    for (ttb_indx i=0; i<ndims; ++i) {
      global_dims_[i] = X.size(i);
      ktensor_local_dims_[i] = X.size(i);
    }
    SptensorT<ttb_real,ExecSpace> X_dst = create_mirror_view(ExecSpace(), X);
    deep_copy(X_dst, X);
    return X_dst;
  }
  template <typename ExecSpaceSrc>
  TensorT<ttb_real,ExecSpace> distributeTensor(const TensorT<ttb_real,ExecSpaceSrc>& X,
                                      const AlgParams& algParams = AlgParams())
  {
    dist_method = algParams.dist_update_method;
    const ttb_indx ndims = X.ndims();
    global_dims_.resize(ndims);
    ktensor_local_dims_.resize(ndims);
    for (ttb_indx i=0; i<ndims; ++i) {
      global_dims_[i] = X.size(i);
      ktensor_local_dims_[i] = X.size(i);
    }
    TensorT<ttb_real,ExecSpace> X_dst = create_mirror_view(ExecSpace(), X);
    deep_copy(X_dst, X);
    return X_dst;
  }
  template <typename ExecSpaceSrc>
  TensorT<ttb_real,ExecSpace> distributeTensor(const TensorT<ttb_real,ExecSpaceSrc>& X,
				      const std::vector<small_vector<ttb_indx>>& /*global_blocking*/,
				      const small_vector<ttb_indx>& /*parallel_map*/,
                                      const AlgParams& algParams = AlgParams())
  {
    return distributeTensor(X, algParams);
  }

  // Parallel info
  ttb_indx ndims() const { return global_dims_.size(); }
  const std::vector<ttb_indx>& dims() const { return global_dims_; }
  ttb_indx nprocs() const { return 1; }
  ttb_indx gridRank() const { return 0; }

  // Processor map for communication
  const ProcessorMap& pmap() const { return *pmap_; }
  std::shared_ptr<const ProcessorMap> pmap_ptr() const { return pmap_; }

  // Sptensor operations
  magnitude_t<ttb_real> globalNorm(const SptensorT<ttb_real,ExecSpace>& X) const { return X.norm(); }
  ttb_indx globalNNZ(const SptensorT<ttb_real,ExecSpace>& X) const { return X.nnz(); }
  ttb_real globalNumelFloat(const SptensorT<ttb_real,ExecSpace>& X) const { return X.numel_float(); }
  template <typename ExecSpaceDst>
  SptensorT<ttb_real,ExecSpaceDst> importToRoot(const SptensorT<ttb_real,ExecSpace>& u) const {
    SptensorT<ttb_real,ExecSpaceDst> v = create_mirror_view(ExecSpaceDst(), u);
    deep_copy(v, u);
    return v;
  }

  // Tensor operations
  magnitude_t<ttb_real> globalNorm(const TensorT<ttb_real,ExecSpace>& X) const { return X.norm(); }
  ttb_indx globalNNZ(const TensorT<ttb_real,ExecSpace>& X) const { return X.nnz(); }
  ttb_real globalNumelFloat(const TensorT<ttb_real,ExecSpace>& X) const { return X.numel_float(); }

  // Ktensor operations
  magnitude_t<ttb_real> globalNorm(const KtensorT<ttb_real,ExecSpace>& u) const { return std::sqrt(u.normFsq()); }
  template <typename ExecSpaceSrc>
  KtensorT<ttb_real,ExecSpace> exportFromRoot(const KtensorT<ttb_real,ExecSpaceSrc>& u) const {
    KtensorT<ttb_real,ExecSpace> v = create_mirror_view(ExecSpace(), u);
    deep_copy(v, u);
    return v;
  }
  template <typename ExecSpaceDst>
  KtensorT<ttb_real,ExecSpaceDst> importToRoot(const KtensorT<ttb_real,ExecSpace>& u) const {
    KtensorT<ttb_real,ExecSpaceDst> v = create_mirror_view(ExecSpaceDst(), u);
    deep_copy(v, u);
    return v;
  }
  template <typename ExecSpaceDst>
  KtensorT<ttb_real,ExecSpaceDst> importToAll(const KtensorT<ttb_real,ExecSpace>& u) const {
    KtensorT<ttb_real,ExecSpaceDst> v = create_mirror_view(ExecSpaceDst(), u);
    deep_copy(v, u);
    return v;
  }
  void allReduce(KtensorT<ttb_real,ExecSpace>& u,
                 const bool divide_by_grid_size = false) const {}
  void exportToFile(const KtensorT<ttb_real,ExecSpace>& out,
                    const std::string& file_name) const;

  // Factor matrix operations
  template <typename ExecSpaceSrc>
  FacMatrixT<ttb_real,ExecSpace> exportFromRoot(const ttb_indx dim, const FacMatrixT<ttb_real,ExecSpaceSrc>& u) const {
    FacMatrixT<ttb_real,ExecSpace> v = create_mirror_view(ExecSpace(), u);
    deep_copy(v, u);
    return v;
  }
  template <typename ExecSpaceDst>
  FacMatrixT<ttb_real,ExecSpaceDst> importToRoot(const ttb_indx dim, const FacMatrixT<ttb_real,ExecSpace>& u) const {
    FacMatrixT<ttb_real,ExecSpaceDst> v = create_mirror_view(ExecSpaceDst(), u);
    deep_copy(v, u);
    return v;
  }

  KtensorT<ttb_real,ExecSpace> readInitialGuess(const std::string& file_name) const;
  KtensorT<ttb_real,ExecSpace> randomInitialGuess(const SptensorT<ttb_real,ExecSpace>& X,
                                         const ttb_indx rank,
                                         const ttb_indx seed,
                                         const bool prng,
                                         const bool scale_guess_by_norm_x,
                                         const std::string& dist_method) const;
  KtensorT<ttb_real,ExecSpace> randomInitialGuess(const TensorT<ttb_real,ExecSpace>& X,
                                         const ttb_indx rank,
                                         const ttb_indx seed,
                                         const bool prng,
                                         const bool scale_guess_by_norm_x,
                                         const std::string& dist_method) const;
  KtensorT<ttb_real,ExecSpace> computeInitialGuess(const SptensorT<ttb_real,ExecSpace>& X,
                                          const ptree& input) const;

private:
  std::vector<ttb_indx> global_dims_;
  std::shared_ptr<ProcessorMap> pmap_;
  std::vector<ttb_indx> ktensor_local_dims_;

  Dist_Update_Method::type dist_method;

  template <typename T, typename ExecSpaceSrc> friend class DistTensorContext;
};

#endif

} // namespace Genten
