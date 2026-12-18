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

#include <cmath>
#include <limits>

#include "Genten_Ktensor.hpp"
#include "Genten_MixedFormatOps.hpp"
#include "Genten_HessVec.hpp"
#include "Genten_Pmap.hpp"
#include "Genten_DistKtensorUpdate.hpp"
#include "Genten_GCP_Goal.hpp"

namespace Genten {

  // Encapsulation of objective function and derivatives of (Gaussian) CP model
  // optimization problem
  template <typename Tensor>
  class CP_Model {

  public:

    typedef typename Tensor::value_type ttb_real;

    typedef magnitude_t<ttb_real> magnitude_type;
    typedef Tensor tensor_type;
    typedef typename tensor_type::exec_space exec_space;
    typedef KtensorT<ttb_real,exec_space> ktensor_type;

    // For complex scalar types, the objective is a real function of the
    // complex factor matrices, and the gradient is with respect to the real
    // inner product Re<x,y>, i.e., G = 2*df/d(conj(A)) for factor matrix A.

    CP_Model(const tensor_type& X, const ktensor_type& M,
             const AlgParams& algParms);

    ~CP_Model();

    // Compute information that is common to both value() and gradient()
    // when a new design vector is computed
    void update(const ktensor_type& M);

    // Compute value of the objective function:
    //      ||X-M||^2/||X||^2 = (||X||^2 + ||M||^2 - 2*<X,M>)/||X||^2
    magnitude_type value(const ktensor_type& M) const;

    // Compute gradient of objective function:
    //       G[m] = 2*(-X_(m)*Z_m*diag(w) + A_m*[diag(w)*Z_m^T*Z_m*diag(w)])/||X||^2
    void gradient(ktensor_type& G, const ktensor_type& M) const;

    // Compute value and gradient together, allowing reuse of some information
    // between the two
    magnitude_type value_and_gradient(ktensor_type& G, const ktensor_type& M) const;

    // Compute Hessian-vector product
    /* This method is not const because it may call a finite-difference
       approximation, which requires calling update() */
    void hess_vec(ktensor_type& U, const ktensor_type& M,
                  const ktensor_type& V);

    // Apply the preconditioner to the given vector
    void prec_vec(ktensor_type& U, const ktensor_type& M,
                  const ktensor_type& V);

    // Whether the ktensor is replicated across sub-grids
    const DistKtensorUpdate<ttb_real,exec_space> *getDistKtensorUpdate() const {
      return dku;
    }

  protected:

    tensor_type X;
    AlgParams algParams;

    magnitude_type nrm_X_sq;
    std::vector< FacMatrixT<ttb_real,exec_space> > gram;
    std::vector< FacMatrixT<ttb_real,exec_space> > hada;
    // conj(hada) for the gradient (the same matrices as hada for real types)
    std::vector< FacMatrixT<ttb_real,exec_space> > hada_grad;
    ArrayT<ttb_real,exec_space> ones;
    magnitude_type w;

    DistKtensorUpdate<ttb_real,exec_space> *dku;
    mutable ktensor_type M_overlap, G_overlap, V_overlap, U_overlap;

    GCP_Goal<ttb_real,exec_space> *goal;
    ktensor_type G_goal;
    mutable ktensor_type G_goal_overlap;
    magnitude_type s;

    // Real part of <X,M>, where G[nd-1] is the MTTKRP of X with M along the
    // last mode
    magnitude_type innerprod_mttkrp(const ktensor_type& G,
                                    const ktensor_type& M) const;
  };

  template <typename Tensor>
  CP_Model<Tensor>::
  CP_Model(const tensor_type& x,
           const ktensor_type& M,
           const AlgParams& algParms) :
      X(x), algParams(algParms)
  {
    const ttb_indx nc = M.ncomponents();
    const ttb_indx nd = M.ndims();
    const magnitude_type nrm_X = X.global_norm();
    nrm_X_sq = nrm_X*nrm_X;
    w = magnitude_type(1.0)/nrm_X_sq;

    if constexpr (is_complex_v<ttb_real>) {
      if (algParams.hess_vec_method != Hess_Vec_Method::FiniteDifference)
        Genten::error("Only the finite-difference Hessian-vector product is supported for complex scalar types");
      if (algParams.hess_vec_prec_method != Hess_Vec_Prec_Method::None)
        Genten::error("Hessian-vector preconditioners are not supported for complex scalar types");
    }

    // Note gram and hada are not distributed, so we don't set the pmap
    gram.resize(nd);
    hada.resize(nd);
    hada_grad.resize(nd);
    for (ttb_indx i=0; i<nd; ++i) {
      gram[i] = FacMatrixT<ttb_real,exec_space>(nc,nc);
      hada[i] = FacMatrixT<ttb_real,exec_space>(nc,nc);
      if constexpr (is_complex_v<ttb_real>)
        hada_grad[i] = FacMatrixT<ttb_real,exec_space>(nc,nc);
      else
        hada_grad[i] = hada[i];
    }
    ones = ArrayT<ttb_real,exec_space>(nc, ttb_real(1.0));

    dku = createKtensorUpdate(x, M, algParams);
    M_overlap = dku->createOverlapKtensor(M);
    G_overlap = dku->createOverlapKtensor(M);
    V_overlap = dku->createOverlapKtensor(M);
    U_overlap = dku->createOverlapKtensor(M);
    for (ttb_indx  i = 0; i < x.ndims(); i++)
    {
      if (x.size(i) != M_overlap[i].nRows())
        Genten::error("Genten::CP_Model - M and x have different size");
    }

    goal = nullptr;
    if constexpr (is_complex_v<ttb_real>) {
      if (algParams.goal_method != GCP_Goal_Method::None)
        Genten::error("Goal functions are not supported for complex scalar types");
    }
    else
      goal = goalFactory(X, M_overlap, algParams);
    if (goal != nullptr) {
      // Scale statistical and goal terms so each so each contribute
      // equally to the objective function at the initial guess
      this->update(M);
      const magnitude_type nrm_M_sq =
        Genten::real(gram[nd-1].innerprod(hada[nd-1], ones));
      const magnitude_type ip = Genten::real(innerprod(X,M_overlap));
      const magnitude_type f = nrm_X_sq + nrm_M_sq - magnitude_type(2.0)*ip;

      const magnitude_type t = Genten::real(goal->value(M_overlap));
      const ttb_indx q = goal->numGoals();

      if (t == 0.0) {
        w = magnitude_type(1.0)/nrm_X_sq;
        s = 1.0;
      }
      else {
        w = magnitude_type(1.0)/(f*(q+1));
        s = magnitude_type(q)/(t*(q+1));
      }

      G_goal = clone(M);
      G_goal_overlap = dku->createOverlapKtensor(G_goal);
    }
  }

  template <typename Tensor>
  CP_Model<Tensor>::
  ~CP_Model()
  {
    delete dku;
  }

  template <typename Tensor>
  void
  CP_Model<Tensor>::
  update(const ktensor_type& M)
  {
    // Gram matrix for each mode
    const ttb_indx nd = M.ndims();
    for (ttb_indx n=0; n<nd; ++n)
      gram[n].gramian(M[n], true, Upper);

    // Hadamard product of gram matrices, scaled by conj(w_r)*w_q for the
    // weights w (gram[m] = A_m^H*A_m for complex types)
    const auto weights_conj = Genten::conj(M).weights();
    for (ttb_indx n=0; n<nd; ++n) {
      hada[n].oprod(weights_conj, M.weights());
      for (ttb_indx m=0; m<nd; ++m) {
        if (n != m)
          hada[n].times(gram[m]);
      }
      if constexpr (is_complex_v<ttb_real>) {
        deep_copy(hada_grad[n], hada[n]);
        hada_grad[n].conj();
      }
    }

    if (dku->overlapAliasesArg())
      M_overlap = dku->createOverlapKtensor(M);
    dku->doImport(M_overlap, M);
    if (goal != nullptr)
      goal->update(M_overlap);
  }

  template <typename Tensor>
  typename CP_Model<Tensor>::magnitude_type
  CP_Model<Tensor>::
  value(const ktensor_type& M) const
  {
    // ||M||^2 = <M,M>
    const ttb_indx nd = M.ndims();
    const magnitude_type nrm_M_sq =
      Genten::real(gram[nd-1].innerprod(hada[nd-1], ones));

    // Re(<X,M>).  Unfortunately can't use MTTKRP trick since we don't want to
    // compute MTTKRP in update()
    const magnitude_type ip = Genten::real(innerprod(X,M_overlap));

    magnitude_type f = w * (nrm_X_sq + nrm_M_sq - magnitude_type(2.0)*ip);

    if (algParams.penalty != 0.0) {
      for (ttb_indx n=0; n<nd; ++n)
        f += w * algParams.penalty * M[n].normFsq();
    }

    if (goal != nullptr)
      f += Genten::real(goal->value(M_overlap))*s;

    return f;
  }

  template <typename Tensor>
  typename CP_Model<Tensor>::magnitude_type
  CP_Model<Tensor>::
  innerprod_mttkrp(const ktensor_type& G, const ktensor_type& M) const
  {
    // G[nd-1] = X_(nd-1)*conj(KR) includes the (conjugated) weights of M, so
    // Re(<X,M>) = Re(sum_{i,r} conj(M[nd-1](i,r))*G[nd-1](i,r))
    const ttb_indx nd = M.ndims();
    if constexpr (is_complex_v<ttb_real>) {
      const auto Mc = Genten::conj(M);
      return Genten::real(Mc[nd-1].innerprod(G[nd-1], ones));
    }
    else
      return M[nd-1].innerprod(G[nd-1], ones);
  }

  template <typename Tensor>
  void
  CP_Model<Tensor>::
  gradient(ktensor_type& G, const ktensor_type& M) const
  {
    const ttb_indx nd = M.ndims();

    if (dku->overlapAliasesArg())
      G_overlap = dku->createOverlapKtensor(G);
    mttkrp_all(X, M_overlap, G_overlap, algParams);
    dku->doExport(G, G_overlap);

    for (ttb_indx n=0; n<nd; ++n) {
      G[n].gemm(false, false, ttb_real(2.0*w), M[n], hada_grad[n],
                -ttb_real(2.0*w));

      if (algParams.penalty != 0.0)
        G[n].plus(M[n], ttb_real(algParams.penalty*2.0*w));
    }

    // Add goal contribution
    if (goal != nullptr) {
      goal->gradient(G_goal_overlap, M_overlap);
      dku->doExport(G_goal, G_goal_overlap);
      for (ttb_indx n=0; n<nd; ++n)
        G[n].plus(G_goal[n],ttb_real(s));
    }
  }

  template <typename Tensor>
  typename CP_Model<Tensor>::magnitude_type
  CP_Model<Tensor>::
  value_and_gradient(ktensor_type& G, const ktensor_type& M) const
  {
    const ttb_indx nd = M.ndims();

    // MTTKRP
    if (dku->overlapAliasesArg())
      G_overlap = dku->createOverlapKtensor(G);
    mttkrp_all(X, M_overlap, G_overlap, algParams);
    dku->doExport(G, G_overlap);

    // Re(<X,M>) using 'MTTKRP' trick
    const magnitude_type ip = innerprod_mttkrp(G, M);

    // ||M||^2 = <M,M>
    const magnitude_type nrm_M_sq =
      Genten::real(gram[nd-1].innerprod(hada[nd-1], ones));

    // Compute objective
    magnitude_type f = w * (nrm_X_sq + nrm_M_sq - magnitude_type(2.0)*ip);

    // Compute gradient
    for (ttb_indx n=0; n<nd; ++n) {
      G[n].gemm(false, false, ttb_real(2.0*w), M[n], hada_grad[n],
                -ttb_real(2.0*w));

      if (algParams.penalty != 0.0) {
        f += w * algParams.penalty * M[n].normFsq();
        G[n].plus(M[n], ttb_real(algParams.penalty*2.0*w));
      }
    }

    // Add goal contribution
    if (goal != nullptr) {
      f += Genten::real(goal->value(M_overlap))*s;

      goal->gradient(G_goal_overlap, M_overlap);
      dku->doExport(G_goal, G_goal_overlap);
      for (ttb_indx n=0; n<nd; ++n)
        G[n].plus(G_goal[n],ttb_real(s));
    }

    return f;
  }

  template <typename Tensor>
  void
  CP_Model<Tensor>::
  hess_vec(ktensor_type& U, const ktensor_type& M, const ktensor_type& V)
  {
    const ttb_indx nd = M.ndims();

    // Only finite-differences are supported for complex types (checked in
    // the constructor), so the other methods are only compiled for real types
    if (algParams.hess_vec_method == Hess_Vec_Method::Full &&
        !is_complex_v<ttb_real>) {
      if constexpr (!is_complex_v<ttb_real>) {
        if (dku->overlapAliasesArg()) {
          V_overlap = dku->createOverlapKtensor(V);
          U_overlap = dku->createOverlapKtensor(U);
        }
        Genten::hess_vec(X, M, V, U, M_overlap, V_overlap, U_overlap, *dku,
                         algParams);
        for (ttb_indx n=0; n<nd; ++n)
          U[n].times(ttb_real(2.0*w));
      }
    }
    else if (algParams.hess_vec_method == Hess_Vec_Method::GaussNewton &&
             !is_complex_v<ttb_real>) {
      if constexpr (!is_complex_v<ttb_real>) {
        gauss_newton_hess_vec(X, M, V, U, algParams);
        for (ttb_indx n=0; n<nd; ++n)
          U[n].times(ttb_real(2.0*w));
      }
    }
    else if (algParams.hess_vec_method == Hess_Vec_Method::FiniteDifference)
    {
      // Finite-difference step:  1e-7 for double, scaled by the square root
      // of the ratio of machine epsilons for other precisions (forward
      // differences are most accurate for h ~ sqrt(eps))
      const double eps_ratio =
        double(std::numeric_limits<magnitude_type>::epsilon()) /
        std::numeric_limits<double>::epsilon();
      const ttb_real h = 1.0e-7 * std::sqrt(eps_ratio);
      const ttb_indx nc = M.ncomponents();

      KtensorT<ttb_real,exec_space> Mp(nc, nd, X.size(), M.getProcessorMap()),
        Up(nc, nd, X.size(), U.getProcessorMap());
      Mp.setWeights(ttb_real(1.0));
      U.setWeights(ttb_real(1.0));
      for (ttb_indx n=0; n<nd; ++n) {
        deep_copy(Mp[n], M[n]);
        Mp[n].update(h, V[n], ttb_real(1.0));
      }

      update(M);
      gradient(U, M);
      update(Mp);
      gradient(Up, Mp);

      for (ttb_indx n=0; n<nd; ++n)
        U[n].update(ttb_real(1.0)/h, Up[n], -ttb_real(1.0)/h);
    }
    else
      Genten::error("Unknown Hessian method");

    // Add goal contribution
    if (goal != nullptr) {
      if (dku->overlapAliasesArg())
        V_overlap = dku->createOverlapKtensor(V);
      dku->doImport(V_overlap, V);
      goal->hessvec(G_goal_overlap, M_overlap, V_overlap);
      dku->doExport(G_goal, G_goal_overlap);
      for (ttb_indx n=0; n<nd; ++n)
        U[n].plus(G_goal[n],ttb_real(s));
    }
  }

    template <typename Tensor>
  void
  CP_Model<Tensor>::
  prec_vec(ktensor_type& U, const ktensor_type& M, const ktensor_type& V)
  {
    if (algParams.hess_vec_prec_method == Hess_Vec_Prec_Method::ApproxBlockDiag &&
        !is_complex_v<ttb_real>) {
      // Not supported for complex types (checked in the constructor)
      if constexpr (!is_complex_v<ttb_real>)
        blk_diag_prec_vec(X, M, V, U, algParams);
    }
    else if (algParams.hess_vec_prec_method == Hess_Vec_Prec_Method::None)
      deep_copy(U, V);
    else
      Genten::error("Unknown hess-vec preconditioner method");
  }

}
