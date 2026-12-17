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

#include "Genten_Sptensor.hpp"
#include "Genten_Tensor.hpp"
#include "Genten_Ktensor.hpp"
#include "Genten_DistKtensorUpdate.hpp"
#include "Genten_AlgParams.hpp"

namespace Genten
{
  template <typename ttb_real, typename ExecSpace>
  void hess_vec(const SptensorT<ttb_real,ExecSpace>& X,
                const KtensorT<ttb_real,ExecSpace>& a,
                const KtensorT<ttb_real,ExecSpace>& v,
                const KtensorT<ttb_real,ExecSpace>& u,
                const KtensorT<ttb_real,ExecSpace>& a_overlap,
                const KtensorT<ttb_real,ExecSpace>& v_overlap,
                const KtensorT<ttb_real,ExecSpace>& u_overlap,
                const DistKtensorUpdate<ttb_real,ExecSpace>& dku,
                const AlgParams& algParams);

  template <typename ttb_real, typename ExecSpace>
  void hess_vec(const TensorT<ttb_real,ExecSpace>& X,
                const KtensorT<ttb_real,ExecSpace>& a,
                const KtensorT<ttb_real,ExecSpace>& v,
                const KtensorT<ttb_real,ExecSpace>& u,
                const KtensorT<ttb_real,ExecSpace>& a_overlap,
                const KtensorT<ttb_real,ExecSpace>& v_overlap,
                const KtensorT<ttb_real,ExecSpace>& u_overlap,
                const DistKtensorUpdate<ttb_real,ExecSpace>& dku,
                const AlgParams& algParams);

  template <typename TensorType, typename ttb_real>
  void gauss_newton_hess_vec(const TensorType& X,
                             const KtensorT<ttb_real,typename TensorType::exec_space>& a,
                             const KtensorT<ttb_real,typename TensorType::exec_space>& v,
                             const KtensorT<ttb_real,typename TensorType::exec_space>& u,
                             const AlgParams& algParams);

  template <typename TensorType, typename ttb_real>
  void blk_diag_prec_vec(const TensorType& X,
                         const KtensorT<ttb_real,typename TensorType::exec_space>& a,
                         const KtensorT<ttb_real,typename TensorType::exec_space>& v,
                         const KtensorT<ttb_real,typename TensorType::exec_space>& u,
                         const AlgParams& algParams);
}
