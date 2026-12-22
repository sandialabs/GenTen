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

#include "ROL_Objective.hpp"
#include "Genten_RolKokkosVector.hpp"
#include "Genten_RolKtensorVector.hpp"
#include "Genten_CP_Model.hpp"
#include "Genten_PCP_Model.hpp"
#include "Genten_PerfHistory.hpp"
#include "Genten_SystemTimer.hpp"

#include "Teuchos_TimeMonitor.hpp"

// Choose implementation of ROL::Vector (KtensorVector or KokkosVector)
#define USE_KTENSOR_VECTOR 0

// Whether to copy the ROL::Vector into a new Ktensor before accessing data.
// This adds cost for the copy, but allows mttkrp to use a padded Ktensor
// when using RolKokkosVector.
#define COPY_KTENSOR 0

namespace Genten {

  //! Implementation of ROL::Objective for CP problem
  //
  // For complex scalar types, the objective is a real function of the complex
  // factor matrices, using the magnitude type as ROL's (real) scalar type.
  template <typename Tensor>
  class CP_RolObjective :
    public ROL::Objective<magnitude_t<typename Tensor::value_type>> {

  public:

    typedef typename Tensor::value_type ttb_real;
    typedef magnitude_t<ttb_real> real_type;

    typedef Tensor tensor_type;
    typedef typename tensor_type::exec_space exec_space;
    typedef KtensorT<ttb_real,exec_space> ktensor_type;
#if USE_KTENSOR_VECTOR
    typedef RolKtensorVector<ttb_real,exec_space> vector_type;
#else
    typedef RolKokkosVector<ttb_real,exec_space> vector_type;
#endif

    CP_RolObjective(const tensor_type& x, const ktensor_type& m,
                    const AlgParams& algParms, PerfHistory& history);

    virtual ~CP_RolObjective();

    virtual void update(const ROL::Vector<real_type>& xx, ROL::UpdateType type,
                        int iter) override;

    virtual void update(const ROL::Vector<real_type> &xx, bool flag, int iter) override;

    virtual real_type value(const ROL::Vector<real_type>& x,
                            real_type& tol) override;

    virtual void gradient(ROL::Vector<real_type>& g,
                          const ROL::Vector<real_type>& x,
                          real_type &tol) override;

    virtual void hessVec(ROL::Vector<real_type>& hv,
                         const ROL::Vector<real_type>& v,
                         const ROL::Vector<real_type>& x,
                         real_type& tol ) override;

    virtual void precond(ROL::Vector<real_type>& pv,
                         const ROL::Vector<real_type>& v,
                         const ROL::Vector<real_type>& x,
                         real_type& tol ) override;

    ROL::Ptr<vector_type> createDesignVector() const
    {
      if (cp_model != nullptr)
        return ROL::makePtr<vector_type>(M, false, cp_model->getDistKtensorUpdate());
      else
        return ROL::makePtr<vector_type>(M, false, pcp_model->getDistKtensorUpdate());
    }

  protected:

    ktensor_type M, V, G;
    CP_Model<tensor_type> *cp_model;
    // The Poisson model is only supported for real types (for complex types
    // pcp_model is always null, and its type is just a placeholder)
    using pcp_model_type =
      std::conditional_t<is_complex_v<ttb_real>, CP_Model<tensor_type>,
                         PCP_Model<tensor_type>>;
    pcp_model_type *pcp_model;
    PerfHistory& history;
    SystemTimer timer;
    real_type nrm_X_sq;

  };

  template <typename Tensor>
  CP_RolObjective<Tensor>::
  CP_RolObjective(const tensor_type& x,
                  const ktensor_type& m,
                  const AlgParams& algParams,
                  PerfHistory& h) :
    M(m), cp_model(nullptr), pcp_model(nullptr), history(h), timer(1)
  {
#if COPY_KTENSOR
      const ttb_indx nc = M.ncomponents();
      const ttb_indx nd = M.ndims();
      V = ktensor_type(nc, nd, x.size(), M.getProcessorMap());
      G = ktensor_type(nc, nd, x.size(), M.getProcessorMap());
#endif

    // create and pass a ktensor to cp_model/pcp_model through the KokkosVector to
    // ensure the same padding as vectors that will be used in the algorithm
    vector_type mv(M); // this doesn't copy the values
    mv.copyFromKtensor(M);
    if (algParams.loss_function_type == "gaussian")
      cp_model = new CP_Model<tensor_type>(x,  mv.getKtensor(), algParams);
    else if (algParams.loss_function_type == "poisson") {
      if constexpr (is_complex_v<ttb_real>)
        Genten::error("cp-opt does not support the Poisson loss for complex scalar types");
      else
        pcp_model = new pcp_model_type(x,  mv.getKtensor(), algParams);
    }
    else
      Genten::error("cp-opt only supports Gaussian and Poisson loss types");

      timer.start(0);
      nrm_X_sq = x.global_norm();
      nrm_X_sq = nrm_X_sq*nrm_X_sq;

      history.addEmpty();
      history.lastEntry().iteration = 0;
  }

  template <typename Tensor>
  CP_RolObjective<Tensor>::
  ~CP_RolObjective()
  {
    if (cp_model != nullptr)
      delete cp_model;
    if (pcp_model != nullptr)
      delete pcp_model;
  }

  // Compute information that is common to both value() and gradient()
  // when a new design vector is computed
  template <typename Tensor>
  void
  CP_RolObjective<Tensor>::
  update(const ROL::Vector<real_type>& xx, ROL::UpdateType type, int iter)
  {
    GENTEN_TIME_MONITOR("CP_RolObjective::update");

    const vector_type& x = dynamic_cast<const vector_type&>(xx);

    // Convert input vector to a Ktensor
    M = x.getKtensor();
#if COPY_KTENSOR
    x.copyToKtensor(M);
#endif

    // std::cout << "calling update with type == ";
    // if (type == ROL::UpdateType::Initial)
    //   std::cout << "initial";
    // else if (type == ROL::UpdateType::Accept)
    //   std::cout << "accept";
    // else if (type == ROL::UpdateType::Revert)
    //   std::cout << "revert";
    // else if (type == ROL::UpdateType::Trial)
    //   std::cout << "trial";
    // else if (type == ROL::UpdateType::Temp)
    //   std::cout << "temp";
    // std::cout << std::endl;

    if (cp_model != nullptr)
      cp_model->update(M);
    else
      pcp_model->update(M);

    // If the step was accepted, record the time and add a new working entry
    if (type == ROL::UpdateType::Accept) {
      const ttb_indx iter = history.lastEntry().iteration;
      history.lastEntry().cum_time = timer.getTotalTime(0);
      history.addEmpty();
      history.lastEntry().iteration = iter+1;
    }
  }

  template <typename Tensor>
  void
  CP_RolObjective<Tensor>::
  update(const ROL::Vector<real_type>& xx, bool flag, int iter)
  {
    update(xx, ROL::UpdateType::Accept, iter);
  }

  // Compute value of the objective function:
  //      0.5 * ||X-M||^2 = 0.5* (||X||^2 + ||M||^2) - <X,M>
  template <typename Tensor>
  typename CP_RolObjective<Tensor>::real_type
  CP_RolObjective<Tensor>::
  value(const ROL::Vector<real_type>& xx, real_type& tol)
  {
    GENTEN_TIME_MONITOR("CP_RolObjective::value");

    const vector_type& x = dynamic_cast<const vector_type&>(xx);

    // Convert input vector to a Ktensor
    M = x.getKtensor();
#if COPY_KTENSOR
    x.copyToKtensor(M);
#endif

    real_type res;
    if (cp_model != nullptr)
      res = cp_model->value(M);
    else
      res = pcp_model->value(M);

    history.lastEntry().residual = res;
    history.lastEntry().fit = real_type(1.0) - res;

    return res;
  }

  // Compute gradient of objective function:
  //       G[m] = -X_(m)*Z_m*diag(w) + A_m*[diag(w)*Z_m^T*Z_m*diag(w)]
  template <typename Tensor>
  void
  CP_RolObjective<Tensor>::
  gradient(ROL::Vector<real_type>& gg, const ROL::Vector<real_type>& xx,
           real_type &tol)
  {
    GENTEN_TIME_MONITOR("CP_RolObjective::gradient");

    const vector_type& x = dynamic_cast<const vector_type&>(xx);
    vector_type& g = dynamic_cast<vector_type&>(gg);

    // Convert input vector to a Ktensor
    M = x.getKtensor();
    G = g.getKtensor();
#if COPY_KTENSOR
    x.copyToKtensor(M);
#endif

    if (cp_model != nullptr)
      cp_model->gradient(G, M);
    else
      pcp_model->gradient(G,M);

    // Convert Ktensor to vector
#if COPY_KTENSOR
    g.copyFromKtensor(G);
#endif

    history.lastEntry().grad_norm = g.normInf();
  }

  template <typename Tensor>
  void
  CP_RolObjective<Tensor>::
  hessVec(ROL::Vector<real_type>& hhv, const ROL::Vector<real_type>& vv,
          const ROL::Vector<real_type>& xx, real_type &tol)
  {
    GENTEN_TIME_MONITOR("CP_RolObjective::hessVec");

    const vector_type& x = dynamic_cast<const vector_type&>(xx);
    const vector_type& v = dynamic_cast<const vector_type&>(vv);
    vector_type& hv = dynamic_cast<vector_type&>(hhv);

    // Convert input vector to a Ktensor
    M = x.getKtensor();
    V = v.getKtensor();
    G = hv.getKtensor();
#if COPY_KTENSOR
    x.copyToKtensor(M);
    v.copyToKtensor(V);
#endif

    if (cp_model != nullptr)
      cp_model->hess_vec(G, M, V);
    else
      pcp_model->hess_vec(G, M, V);

    // Convert Ktensor to vector
#if COPY_KTENSOR
    hv.copyFromKtensor(G);
#endif
  }

  template <typename Tensor>
  void
  CP_RolObjective<Tensor>::
  precond(ROL::Vector<real_type>& ppv, const ROL::Vector<real_type>& vv,
          const ROL::Vector<real_type>& xx, real_type &tol)
  {
    GENTEN_TIME_MONITOR("CP_RolObjective::precond");

    const vector_type& x = dynamic_cast<const vector_type&>(xx);
    const vector_type& v = dynamic_cast<const vector_type&>(vv);
    vector_type& pv = dynamic_cast<vector_type&>(ppv);

    // Convert input vector to a Ktensor
    M = x.getKtensor();
    V = v.getKtensor();
    G = pv.getKtensor();
#if COPY_KTENSOR
    x.copyToKtensor(M);
    v.copyToKtensor(V);
#endif

    if (cp_model != nullptr)
      cp_model->prec_vec(G, M, V);
    else
      pcp_model->prec_vec(G, M, V);

    // Convert Ktensor to vector
#if COPY_KTENSOR
    pv.copyFromKtensor(G);
#endif
  }

}
