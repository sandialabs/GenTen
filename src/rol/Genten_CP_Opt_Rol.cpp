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
  @file Genten_CP.cpp
  @brief CP algorithm, in template form to allow different data tensor types.
*/

#include <assert.h>
#include <cstdio>

#include "Genten_CP_Opt_Rol.hpp"
#include "Genten_Sptensor.hpp"
#include "Genten_Tensor.hpp"
#include "Genten_RolBoundConstraint.hpp"
#include "Genten_RolParameters.hpp"
#include "Genten_CP_RolObjective.hpp"
#include "Genten_SystemTimer.hpp"

#include "ROL_Problem.hpp"
#include "ROL_Solver.hpp"

#include "Teuchos_TimeMonitor.hpp"

#ifdef HAVE_CALIPER
#include <caliper/cali.h>
#endif

namespace Genten {

  template <typename TensorT, typename ExecSpace, typename ttb_real>
  void cp_opt_rol(const TensorT& x, KtensorT<ttb_real,ExecSpace>& u,
                  const AlgParams& algParams,
                  PerfHistory& history,
                  Teuchos::ParameterList& params,
                  std::ostream& stream)
  {
#ifdef HAVE_CALIPER
    cali::Function cali_func("Genten::cp_opt_rol");
#endif

    // Check size compatibility of the arguments.
    if (u.isConsistent() == false)
      Genten::error("Genten::cp_opt - ktensor u is not consistent");
    if (x.ndims() != u.ndims())
      Genten::error("Genten::cp_opt - u and x have different num dims");

    // ROL's scalar type (the magnitude type for complex scalar types)
    using real_type = magnitude_t<ttb_real>;

    const ProcessorMap* pmap = u.getProcessorMap();

    Genten::SystemTimer timer(1, pmap);
    timer.start(0);

    const bool poisson = algParams.loss_function_type == "poisson";
    // Bounds are kept in double so the unbounded checks below work for any
    // scalar type, and clamped to the scalar type's range when set
    double lb = poisson ? 0.0 : algParams.lower;
    double ub = algParams.upper;
    if (is_complex_v<ttb_real> && (lb != -DOUBLE_MAX || ub != DOUBLE_MAX))
      Genten::error("Genten::cp_opt - bound constraints are not supported for complex scalar types");

    // Distribute the initial guess to have weights of one since the objective
    // does not include gradients w.r.t. weights
    u.distribute(0);

    if (algParams.printitn > 0) {
      const ttb_indx nc = u.ncomponents();
      stream << std::endl
             << "CP-OPT (ROL):" << std::endl;
      stream << "  CP Rank: " << nc << std::endl
             << "  Function type: " << algParams.loss_function_type << std::endl
             << "  Lower bound: ";
      if (lb == -DBL_MAX)
        stream << "-infinity";
      else
        stream << std::setprecision(2) << std::scientific
               << lb;
      stream << std::endl
             << "  Upper bound: ";
      if (ub == DBL_MAX)
        stream << "infinity";
      else
        stream << std::setprecision(2) << std::scientific
               << ub;
      stream  << std::endl
              << "  Gradient method: "
             << MTTKRP_All_Method::names[algParams.mttkrp_all_method];
      if (algParams.mttkrp_all_method == MTTKRP_All_Method::Iterated)
        stream << " (" << MTTKRP_Method::names[algParams.mttkrp_method] << ")";
      stream << " MTTKRP" << std::endl
             << "  Hess-vec method: "
             << Hess_Vec_Method::names[algParams.hess_vec_method];
      if (algParams.hess_vec_method == Hess_Vec_Method::Full) {
        stream << " (" << Hess_Vec_Tensor_Method::names[algParams.hess_vec_tensor_method] << ")";
      }
      stream << std::endl;
    }

    // Create ROL interface
    typedef Genten::CP_RolObjective<TensorT> objective_type;
    typedef typename objective_type::vector_type vector_type;
    ROL::Ptr<objective_type> objective =
      ROL::makePtr<objective_type>(x, u, algParams, history);
    ROL::Ptr<vector_type> z = objective->createDesignVector();
    z->copyFromKtensor(u);
    auto g = z->dual().clone();
    g->set(z->dual());

    // Create optimization problem
    ROL::Ptr< ROL::Problem<real_type> > problem =
      ROL::makePtr< ROL::Problem<real_type> >(objective, z, g);

    // Create bound constraints (real types only)
    if constexpr (!is_complex_v<ttb_real>) {
      if (lb != -DOUBLE_MAX || ub != DOUBLE_MAX) {
        ROL::Ptr<vector_type> lower = objective->createDesignVector();
        ROL::Ptr<vector_type> upper = objective->createDesignVector();
        const double max_t = Kokkos::Experimental::finite_max_v<ttb_real>;
        lower->setScalar(ttb_real(std::max(lb, -max_t)));
        upper->setScalar(ttb_real(std::min(ub, max_t)));
        ROL::Ptr<ROL::BoundConstraint<ttb_real> > bounds =
          ROL::makePtr<RolBoundConstraint<vector_type> >(lower, upper);
        problem->addBoundConstraint(bounds);
      }
    }

    // Finalize problem
    const bool lumpConstraints = false;
    //const bool printToStream   = algParams.printitn > 0;
    problem->finalize(lumpConstraints, false, stream);

    // Check interface consistency
    const bool do_checks = params.get("Check ROL Interface", false);
    if (do_checks) {
      const real_type scale = params.get("ROL Interface Check F.D. Direction Scale", 0.1);
      problem->check(true, stream, z, scale);
    }

    // Create ROL optimization solver
    convertRolParameters<real_type>(params.sublist("ROL"));
    Teuchos::ParameterList& rol_params = params.sublist("ROL");
    ROL::Solver<real_type> solver(problem, rol_params);

    // Run CP
    {
      GENTEN_TIME_MONITOR("CP_Optimization");
      solver.solve(stream);
      z->copyToKtensor(u);
    }

    // Normalize Ktensor u
    u.normalize(Genten::NormTwo);
    u.arrange();

    // Set final time in history
    timer.stop(0);
    history.lastEntry().cum_time = timer.getTotalTime(0);

    // Compute final fit
    real_type tol;
    const real_type res = objective->value(*z, tol);
    const real_type fit = real_type(1.0) - res ;
    if (algParams.printitn > 0) {
      stream << "Final loss = " << res << std::endl;
      if (!poisson)
        stream << "Final fit = " << fit << std::endl;
      stream << "Total time = " << timer.getTotalTime(0) << std::endl
             << std::endl;
    }
  }

}

#define INST_MACRO(SCALAR,SPACE)                                               \
  template void cp_opt_rol<SptensorT<SCALAR,SPACE>,SPACE>(                     \
    const SptensorT<SCALAR,SPACE>& x,                                          \
    KtensorT<SCALAR,SPACE>& u,                                                 \
    const AlgParams& algParms,                                          \
    PerfHistory& history,                                               \
    Teuchos::ParameterList& params,                                     \
    std::ostream& stream);                                              \
                                                                        \
  template void cp_opt_rol<TensorT<SCALAR,SPACE>,SPACE>(                       \
    const TensorT<SCALAR,SPACE>& x,                                            \
    KtensorT<SCALAR,SPACE>& u,                                                 \
    const AlgParams& algParms,                                          \
    PerfHistory& history,                                               \
    Teuchos::ParameterList& params,                                     \
    std::ostream& stream);

GENTEN_INST(INST_MACRO)
