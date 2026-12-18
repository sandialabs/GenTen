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

#include "Genten_Tensor.hpp"
#include "Genten_Ktensor.hpp"
#include "Genten_AlgParams.hpp"

#ifdef HAVE_PYTHON_EMBED
#include <pybind11/embed.h>
#endif

namespace Genten {

  // Abstract class representing a goal function
  template <typename ttb_real, typename ExecSpace>
  class GCP_Goal {
  public:

    using exec_space = ExecSpace;
    using ktensor_type = KtensorT<ttb_real,exec_space>;

    GCP_Goal() = default;

    virtual ~GCP_Goal() {}

    // Return the number of goal functions in this goal
    virtual ttb_indx numGoals() const = 0;

    // Compute information that is common to both value() and gradient()
    // when a new design vector is computed
    virtual void update(const ktensor_type& M) = 0;

    // Compute value of the objective function:
    virtual ttb_real value(const ktensor_type& M) const = 0;

    // Compute gradient of objective function:
    virtual void gradient(ktensor_type& G, const ktensor_type& M) const = 0;

    // Compute hessian-vector product of objective function:
    virtual void hessvec(ktensor_type& H, const ktensor_type& M,
                         const ktensor_type& V) const = 0;
  };

#ifdef HAVE_PYTHON_EMBED
  // A goal function implemented as a python object
  template <typename ttb_real, typename ExecSpace>
  class GENTEN_DLL_EXPORT GCP_PythonObjectGoal :
    public GCP_Goal<ttb_real,ExecSpace> {
  public:

    using exec_space = ExecSpace;
    using base_type = GCP_Goal<ttb_real,exec_space>;
    using ktensor_type = typename base_type::ktensor_type;
    using tensor_type = TensorT<ttb_real,exec_space>;

    GCP_PythonObjectGoal(const tensor_type& X,
                         const ktensor_type& M,
                         const AlgParams& algParms,
                         const pybind11::object& po) : algParams(algParms), python_object(po) {}

    virtual ~GCP_PythonObjectGoal() {}

    // Return the number of goal functions in this goal
    virtual ttb_indx numGoals() const override
    {
      ttb_indx res = 0;
      try {
        res = python_object.attr("numGoals")().template cast<ttb_indx>();
      }
      catch (pybind11::error_already_set& e) {
        Genten::error(e.what());
      }
      return res;
    }

    // Compute information that is common to both value() and gradient()
    // when a new design vector is computed
    virtual void update(const ktensor_type& M) override
    {
      KtensorT<ttb_real,DefaultHostExecutionSpace> Mh = create_mirror_view(Genten::DefaultHostExecutionSpace(), M);
      deep_copy(Mh, M);
      try {
        python_object.attr("update")(Mh);
      }
      catch (pybind11::error_already_set& e) {
        Genten::error(e.what());
      }
    }

    // Compute value of the objective function:
    virtual ttb_real value(const ktensor_type& M) const override
    {
      KtensorT<ttb_real,DefaultHostExecutionSpace> Mh = create_mirror_view(Genten::DefaultHostExecutionSpace(), M);
      deep_copy(Mh, M);
      ttb_real res = 0.0;
      try {
        res = python_object.attr("value")(Mh, algParams).template cast<ttb_real>();
      }
      catch (pybind11::error_already_set& e) {
        Genten::error(e.what());
      }
      return res;
    }

    // Compute gradient of objective function:
    virtual void gradient(ktensor_type& G, const ktensor_type& M) const override
    {
      KtensorT<ttb_real,DefaultHostExecutionSpace> Mh = create_mirror_view(Genten::DefaultHostExecutionSpace(), M);
      deep_copy(Mh, M);
      try {
        KtensorT<ttb_real,DefaultHostExecutionSpace> Gh =
          python_object.attr("gradient")(Mh, algParams).template cast<KtensorT<ttb_real,DefaultHostExecutionSpace> >();
        deep_copy(G, Gh);
      }
      catch (pybind11::error_already_set& e) {
        Genten::error(e.what());
      }
    }

    // Compute hessian-vector product of objective function:
    virtual void hessvec(ktensor_type& H, const ktensor_type& M,
                        const ktensor_type& V) const override
    {
      KtensorT<ttb_real,DefaultHostExecutionSpace> Mh = create_mirror_view(Genten::DefaultHostExecutionSpace(), M);
      KtensorT<ttb_real,DefaultHostExecutionSpace> Vh = create_mirror_view(Genten::DefaultHostExecutionSpace(), V);
      deep_copy(Mh, M);
      deep_copy(Vh, V);
      try {
        KtensorT<ttb_real,DefaultHostExecutionSpace> Hh =
          python_object.attr("hessvec")(Mh, Vh, algParams).template cast<KtensorT<ttb_real,DefaultHostExecutionSpace> >();
        deep_copy(H, Hh);
      }
      catch (pybind11::error_already_set& e) {
        Genten::error(e.what());
      }
    }

  protected:
    AlgParams algParams;
    pybind11::object python_object;
  };
#endif

  template <typename ttb_real, typename ExecSpace>
  GCP_Goal<ttb_real,ExecSpace>*
  goalFactory(const TensorT<ttb_real,ExecSpace>& X,
              const KtensorT<ttb_real,ExecSpace>& M,
              const AlgParams& algParams)
  {
    GCP_Goal<ttb_real,ExecSpace>* goal = nullptr;
    if (algParams.goal_method == GCP_Goal_Method::None)
      goal = nullptr;
    else if (algParams.goal_method == GCP_Goal_Method::PythonObject) {
#ifdef HAVE_PYTHON_EMBED
      goal = new GCP_PythonObjectGoal<ttb_real,ExecSpace>(X, M, algParams, algParams.python_object);
#else
      Genten::error("Python object goal requires embedded python (configure with ENABLE_PYTHON_EMBED=ON)!");
#endif
    }
    else if (algParams.goal_method == GCP_Goal_Method::PythonModule) {
#ifdef HAVE_PYTHON_EMBED
      try {
        auto python_module =
          pybind11::module_::import(algParams.python_module_name.c_str());
        auto python_object =
          python_module.attr(algParams.python_object_name.c_str());
        if (pybind11::hasattr(python_object, "init")) {
          TensorT<ttb_real,DefaultHostExecutionSpace> Xh = create_mirror_view(Genten::DefaultHostExecutionSpace(), X);
          KtensorT<ttb_real,DefaultHostExecutionSpace> Mh = create_mirror_view(Genten::DefaultHostExecutionSpace(), M);
          deep_copy(Xh, X);
          deep_copy(Mh, M);
          python_object.attr("init")(Xh, Mh);
        }
        goal = new GCP_PythonObjectGoal<ttb_real,ExecSpace>(X, M, algParams, python_object);
      }
      catch (pybind11::error_already_set& e) {
        Genten::error(e.what());
      }
#else
      Genten::error("Python module goal requires embedded python (configure with ENABLE_PYTHON_EMBED=ON)!");
#endif
    }
    else
      Genten::error("Unknown goal");
    return goal;
  }

  template <typename ttb_real, typename ExecSpace>
  GCP_Goal<ttb_real,ExecSpace>*
  goalFactory(const SptensorT<ttb_real,ExecSpace>& X,
              const KtensorT<ttb_real,ExecSpace>& M,
              const AlgParams& algParams)
  {
    GCP_Goal<ttb_real,ExecSpace>* goal = nullptr;
    if (algParams.goal_method == GCP_Goal_Method::None)
      goal = nullptr;
    else
      Genten::error("GCP_Goal factory for Sptensor not implemented!");
    return goal;
  }
}
