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
 * Methods in this file perform operations between objects of mixed formats.
 * In most cases the method could be moved into a particular class, but
 * then similar methods become disconnected, and it could force a
 * fundamental class like Tensor to include knowledge of a derived class
 * like Ktensor.
 */

#include "Genten_Util.hpp"
#include "Genten_FacMatrix.hpp"
#include "Genten_Ktensor.hpp"
#include "Genten_MixedFormatOps.hpp"
#include "Genten_Sptensor.hpp"

#include "Genten_MTTKRP.hpp"
#include "Genten_Blas.hpp"

#ifdef HAVE_CALIPER
#include <caliper/cali.h>
#endif

//-----------------------------------------------------------------------------
//  Method:  innerprod, Sptensor and Ktensor with alternate weights
//-----------------------------------------------------------------------------

namespace Genten {
namespace Impl {

template <typename ttb_real, typename ExecSpace,
          unsigned RowBlockSize, unsigned FacBlockSize,
          unsigned TeamSize, unsigned VectorSize>
struct InnerProductKernel {

  typedef Kokkos::TeamPolicy<ExecSpace> Policy;
  typedef typename Policy::member_type TeamMember;
  typedef Kokkos::View< ttb_real**, Kokkos::LayoutRight, typename ExecSpace::scratch_memory_space , Kokkos::MemoryUnmanaged > TmpScratchSpace;

  const Genten::SptensorImpl<ttb_real,ExecSpace>& s;
  const Genten::KtensorImpl<ttb_real,ExecSpace>& u;
  const Genten::ArrayT<ttb_real,ExecSpace>& lambda;
  const ttb_indx nnz;
  const unsigned nd;

  const TeamMember& team;
  const unsigned team_index;
  const unsigned team_size;
  TmpScratchSpace tmp;
  const ttb_indx i_block;

  static inline Policy policy(const ttb_indx nnz_) {
    const ttb_indx N = (nnz_+RowBlockSize-1)/RowBlockSize;
    Policy policy(N,TeamSize,VectorSize);
    size_t bytes = TmpScratchSpace::shmem_size(RowBlockSize,FacBlockSize);
    return policy.set_scratch_size(0,Kokkos::PerTeam(bytes));
  }

  KOKKOS_INLINE_FUNCTION
  InnerProductKernel(const Genten::SptensorImpl<ttb_real,ExecSpace>& s_,
                     const Genten::KtensorImpl<ttb_real,ExecSpace>& u_,
                     const Genten::ArrayT<ttb_real,ExecSpace>& lambda_,
                     const TeamMember& team_) :
    s(s_), u(u_), lambda(lambda_),
    nnz(s.nnz()), nd(u.ndims()),
    team(team_), team_index(team.team_rank()), team_size(team.team_size()),
    tmp(team.team_scratch(0), RowBlockSize, FacBlockSize),
    i_block(team.league_rank()*RowBlockSize)
    {}

  template <unsigned Nj>
  KOKKOS_INLINE_FUNCTION
  void run(const unsigned j, const unsigned nj_, ttb_real& d)
  {
    // nj.value == Nj_ if Nj_ > 0 and nj_ otherwise
    Kokkos::Impl::integral_nonzero_constant<unsigned, Nj> nj(nj_);

    const ttb_real *l = &lambda[j];

    for (unsigned ii=team_index; ii<RowBlockSize; ii+=team_size) {
      const ttb_indx i = i_block + ii;
      const ttb_real s_val = i < nnz ? s.value(i) : 0.0;

      Kokkos::parallel_for(Kokkos::ThreadVectorRange(team,unsigned(nj.value)),
                           [&] (const unsigned& jj)
      {
        tmp(ii,jj) = s_val * l[jj];
      });

      if (i < nnz) {
        for (unsigned m=0; m<nd; ++m) {
          const ttb_real *row = &(u[m].entry(s.subscript(i,m),j));
          Kokkos::parallel_for(Kokkos::ThreadVectorRange(team,unsigned(nj.value)),
                               [&] (const unsigned& jj)
          {
            tmp(ii,jj) *= row[jj];
          });
        }
      }

    }

    // Do the inner product with 3 levels of parallelism
    ttb_real t = 0.0;
    Kokkos::parallel_reduce(Kokkos::TeamThreadRange( team, RowBlockSize ),
                            [&] ( const unsigned& k, ttb_real& t_outer )
    {
      ttb_real update_outer = 0.0;

      Kokkos::parallel_reduce(Kokkos::ThreadVectorRange(team,unsigned(nj.value)),
                              [&] (const unsigned& jj, ttb_real& t_inner)
      {
        t_inner += tmp(k,jj);
      }, update_outer);

      Kokkos::single( Kokkos::PerThread( team ), [&] ()
      {
        t_outer += update_outer;
      });

    }, t);

    Kokkos::single( Kokkos::PerTeam( team ), [&] ()
    {
      d += t;
    });
  }
};

// Specialization of InnerProductKernel to TeamSize == VectorSize == 1
// (for, e.g., KNL).  Overall this is about 10% faster on KNL.  We could use a
// RangePolicy here, but the TeamPolicy seems to be about 25% faster on KNL.
template <typename ttb_real, typename ExecSpace,
          unsigned RowBlockSize, unsigned FacBlockSize>
struct InnerProductKernel<ttb_real,ExecSpace,RowBlockSize,FacBlockSize,1,1> {

  typedef Kokkos::TeamPolicy<ExecSpace> Policy;
  typedef typename Policy::member_type TeamMember;

  const Genten::SptensorImpl<ttb_real,ExecSpace>& s;
  const Genten::KtensorImpl<ttb_real,ExecSpace>& u;
  const Genten::ArrayT<ttb_real,ExecSpace>& lambda;
  const ttb_indx nnz;
  const unsigned nd;
  const ttb_indx i_block;

  alignas(64) ttb_real val[FacBlockSize];
  alignas(64) ttb_real tmp[FacBlockSize];

  static inline Policy policy(const ttb_indx nnz_) {
    const ttb_indx N = (nnz_+RowBlockSize-1)/RowBlockSize;
    Policy policy(N,1,1);
    return policy;
  }

  KOKKOS_INLINE_FUNCTION
  InnerProductKernel(const Genten::SptensorImpl<ttb_real,ExecSpace>& s_,
                     const Genten::KtensorImpl<ttb_real,ExecSpace>& u_,
                     const Genten::ArrayT<ttb_real,ExecSpace>& lambda_,
                     const TeamMember& team_) :
    s(s_), u(u_), lambda(lambda_), nnz(s.nnz()), nd(u.ndims()),
    i_block(team_.league_rank()*RowBlockSize)
    {}

  template <unsigned Nj>
  KOKKOS_INLINE_FUNCTION
  void run(const unsigned j, const unsigned nj_, ttb_real& d)
  {
    // nj.value == Nj if Nj > 0 and nj_ otherwise
    Kokkos::Impl::integral_nonzero_constant<unsigned, Nj> nj(nj_);

    const ttb_real *l = &lambda[j];

    for (ttb_indx jj=0; jj<nj.value; ++jj)
      val[jj] = 0.0;

    for (unsigned ii=0; ii<RowBlockSize; ++ii) {
      const ttb_indx i = i_block + ii;

      if (i < nnz) {
        const ttb_real s_val = s.value(i);
        for (ttb_indx jj=0; jj<nj.value; ++jj)
          tmp[jj] = s_val * l[jj];

        for (unsigned m=0; m<nd; ++m) {
          const ttb_real *row = &(u[m].entry(s.subscript(i,m),j));
          for (ttb_indx jj=0; jj<nj.value; ++jj)
            tmp[jj] *= row[jj];
        }

        for (ttb_indx jj=0; jj<nj.value; ++jj)
          val[jj] += tmp[jj];
      }
    }

    for (ttb_indx jj=0; jj<nj.value; ++jj)
      d += val[jj];
  }
};

template <typename ExecSpace, unsigned FacBlockSize, typename ttb_real>
ttb_real innerprod_kernel(const Genten::SptensorImpl<ttb_real,ExecSpace>& s,
                          const Genten::KtensorImpl<ttb_real,ExecSpace>& u,
                          const Genten::ArrayT<ttb_real,ExecSpace>& lambda)
{
  // Compute team and vector sizes, depending on the architecture
  const bool is_gpu = Genten::is_gpu_space<ExecSpace>::value;

  const unsigned VectorSize =
    is_gpu ? (FacBlockSize <= 16 ? FacBlockSize : 16) : 1;
  const unsigned TeamSize =
    is_gpu ? 128/VectorSize : 1;
  const unsigned RowBlockSize =
    is_gpu ? TeamSize : 32;

  typedef InnerProductKernel<ttb_real,ExecSpace,RowBlockSize,FacBlockSize,TeamSize,VectorSize> Kernel;
  typedef typename Kernel::TeamMember TeamMember;

  // Do the inner product
  ttb_real dTotal = 0.0;
  Kokkos::parallel_reduce("Genten::innerprod_kernel",
                          Kernel::policy(s.nnz()),
                          KOKKOS_LAMBDA(TeamMember team, ttb_real& d)
  {
    Kernel kernel(s,u,lambda,team);

    const unsigned nc = u.ncomponents();
    for (unsigned j=0; j<nc; j+=FacBlockSize) {
      if (j+FacBlockSize <= nc)
        kernel.template run<FacBlockSize>(j, FacBlockSize, d);
      else
        kernel.template run<0>(j, nc-j, d);
    }

  }, dTotal);
  Kokkos::fence();

  return dTotal;
}

}
}

namespace Genten {
namespace Impl {
template <typename ttb_real, typename ExecSpace>
ttb_real innerprod_no_conj(const SptensorT<ttb_real,ExecSpace>& s,
                           const KtensorT<ttb_real,ExecSpace>& u,
                           const ArrayT<ttb_real,ExecSpace>& lambda);
template <typename ttb_real, typename ExecSpace>
ttb_real innerprod_no_conj(const TensorT<ttb_real,ExecSpace>& s,
                           const KtensorT<ttb_real,ExecSpace>& u,
                           const ArrayT<ttb_real,ExecSpace>& lambda);

// The inner product for complex scalar types is <s,u> = sum conj(s_i)*u_i =
// conj(sum s_i*conj(u_i))
template <typename TensorType, typename ttb_real, typename ExecSpace>
ttb_real innerprod_conj(const TensorType& s,
                        const KtensorT<ttb_real,ExecSpace>& u,
                        const ArrayT<ttb_real,ExecSpace>& lambda)
{
  if constexpr (!is_complex_v<ttb_real>)
    return innerprod_no_conj(s, u, lambda);
  else {
    ArrayT<ttb_real,ExecSpace> lambda_conj(lambda.size());
    const auto l = lambda.values();
    const auto lc = lambda_conj.values();
    Kokkos::parallel_for("Genten::innerprod::conj_lambda",
                         Kokkos::RangePolicy<ExecSpace>(0,l.extent(0)),
                         KOKKOS_LAMBDA(const ttb_indx i)
    {
      lc(i) = Genten::conj(l(i));
    });
    return Genten::conj(innerprod_no_conj(s, Genten::conj(u), lambda_conj));
  }
}
}
}

template <typename ttb_real, typename ExecSpace>
ttb_real Genten::innerprod(const Genten::SptensorT<ttb_real,ExecSpace>& s,
                           const Genten::KtensorT<ttb_real,ExecSpace>& u,
                           const Genten::ArrayT<ttb_real,ExecSpace>& lambda)
{
  return Genten::Impl::innerprod_conj(s, u, lambda);
}

template <typename ttb_real, typename ExecSpace>
ttb_real Genten::innerprod(const Genten::TensorT<ttb_real,ExecSpace>& x,
                           const Genten::KtensorT<ttb_real,ExecSpace>& u,
                           const Genten::ArrayT<ttb_real,ExecSpace>& lambda)
{
  return Genten::Impl::innerprod_conj(x, u, lambda);
}

template <typename ttb_real, typename ExecSpace>
ttb_real Genten::Impl::innerprod_no_conj(
  const Genten::SptensorT<ttb_real,ExecSpace>& s,
  const Genten::KtensorT<ttb_real,ExecSpace>& u,
  const Genten::ArrayT<ttb_real,ExecSpace>& lambda)
{
#ifdef HAVE_CALIPER
  cali::Function cali_func("Genten::innerprod");
#endif

  const bool is_gpu = Genten::is_gpu_space<ExecSpace>::value;

  const ttb_indx nc = u.ncomponents();               // Number of components

  // Check on sizes
  gt_assert(u.ndims() == s.ndims());
  gt_assert(u.isConsistent(s.size()));
  gt_assert(nc == lambda.size());

  // Call kernel with factor block size determined from nc
  ttb_real d = 0.0;
  if (nc == 1)
    d = Impl::innerprod_kernel<ExecSpace,1>(s.impl(),u.impl(),lambda);
  else if (nc == 2)
    d = Impl::innerprod_kernel<ExecSpace,2>(s.impl(),u.impl(),lambda);
  else if (nc <= 4)
    d = Impl::innerprod_kernel<ExecSpace,4>(s.impl(),u.impl(),lambda);
  else if (nc <= 8)
    d = Impl::innerprod_kernel<ExecSpace,8>(s.impl(),u.impl(),lambda);
  else if (nc <= 16)
    d = Impl::innerprod_kernel<ExecSpace,16>(s.impl(),u.impl(),lambda);
  else if (nc < 64 || !is_gpu)
    d = Impl::innerprod_kernel<ExecSpace,32>(s.impl(),u.impl(),lambda);
  else
    d = Impl::innerprod_kernel<ExecSpace,64>(s.impl(),u.impl(),lambda);

  if (u.getProcessorMap() != nullptr) {
    Kokkos::fence();
    d = u.getProcessorMap()->gridAllReduce(d);
  }

  return d;
}

namespace Genten {
namespace Impl {

  template <typename ExecSpace, typename Layout, typename ttb_real>
  ttb_real innerprod_impl(const TensorImpl<ttb_real,ExecSpace,Layout>& x,
                          const KtensorImpl<ttb_real,ExecSpace>& u,
                          const ArrayT<ttb_real,ExecSpace>& lambda)
{
  typedef Kokkos::TeamPolicy<ExecSpace> Policy;
  typedef typename Policy::member_type TeamMember;
  typedef Kokkos::View< ttb_indx**, Kokkos::LayoutRight, typename ExecSpace::scratch_memory_space , Kokkos::MemoryUnmanaged > TmpScratchSpace;

  /*const*/ ttb_indx ne = x.numel();
  /*const*/ unsigned nd = u.ndims();
  /*const*/ unsigned nc = u.ncomponents();

  // Make VectorSize*TeamSize ~= 256 on Cuda, HIP
  // For SYCL, we sometimes get the wrong answer if TeamSize > 1
  static const bool is_gpu = Genten::is_gpu_space<ExecSpace>::value;
  static const bool is_sycl = Genten::is_sycl_space<ExecSpace>::value;
  const unsigned VectorSize = is_gpu ? nc : 1;
  const unsigned TeamSize = is_gpu && !is_sycl ? (256+nc-1)/nc : 1;
  const ttb_indx N = (ne+TeamSize-1)/TeamSize;

  // Check on sizes
  gt_assert(nd == x.ndims());
  gt_assert(u.isConsistent(x.size()));
  gt_assert(nc == lambda.size());

  ttb_real d = 0.0;
  const size_t bytes = TmpScratchSpace::shmem_size(TeamSize,nd);
  Policy policy(N, TeamSize, VectorSize);
  Kokkos::parallel_reduce("Genten::innerprod",
                          policy.set_scratch_size(0,Kokkos::PerTeam(bytes)),
                          KOKKOS_LAMBDA(const TeamMember& team, ttb_real& t)
  {
    // Term in inner product we compute
    const unsigned team_rank = team.team_rank();
    const unsigned team_size = team.team_size();
    const ttb_indx i = team.league_rank()*team_size+team_rank;

    ttb_real u_val = 0.0;
    if (i < ne) {
      // Compute subscript for entry i
      TmpScratchSpace scratch(team.team_scratch(0), team_size, nd);
      ttb_indx *sub = &scratch(team_rank, 0);
      Kokkos::single(Kokkos::PerThread(team), [&]()
      {
        x.ind2sub(sub, i);
      });

      // Compute Ktensor value for given indices
      Kokkos::parallel_reduce(Kokkos::ThreadVectorRange(team, nc),
                              [&](const unsigned j, ttb_real& v)
      {
        ttb_real tmp = lambda[j];
        for (unsigned m=0; m<nd; ++m) {
          tmp *= u[m].entry(sub[m],j);
        }
        v += tmp;
      }, u_val);
      u_val *= x[i];
    }

    // Reduce inner-product contributions across team
    ttb_real dt = 0.0;
    Kokkos::parallel_reduce(Kokkos::TeamThreadRange(team, team_size),
                            [&](const unsigned, ttb_real& dt_team)
    {
      Kokkos::single(Kokkos::PerThread(team), [&]() { dt_team += u_val; });
    }, dt);

    // Add in team contribution to inner-product
    Kokkos::single(Kokkos::PerTeam(team), [&]() { t += dt; });

  }, d);

  if (u.getProcessorMap() != nullptr) {
    Kokkos::fence();
    d = u.getProcessorMap()->gridAllReduce(d);
  }

  return d;
}

}
}

template <typename ttb_real, typename ExecSpace>
ttb_real Genten::Impl::innerprod_no_conj(
  const Genten::TensorT<ttb_real,ExecSpace>& x,
  const Genten::KtensorT<ttb_real,ExecSpace>& u,
  const Genten::ArrayT<ttb_real,ExecSpace>& lambda)
{
#ifdef HAVE_CALIPER
  cali::Function cali_func("Genten::innerprod");
#endif

  ttb_real d;
  if (x.has_left_impl())
    d = Genten::Impl::innerprod_impl(x.left_impl(), u.impl(), lambda);
  else
    d = Genten::Impl::innerprod_impl(x.right_impl(), u.impl(), lambda);

  return d;
}

namespace Genten {
namespace Impl {

template <typename ttb_real, typename ExecSpace, typename Layout>
struct MTTKRP_Dense_Row_Kernel {
  const TensorImpl<ttb_real,ExecSpace,Layout> XX;
  const KtensorImpl<ttb_real,ExecSpace> uu;
  const ttb_indx nn;
  const FacMatrixT<ttb_real,ExecSpace> vv;
  const AlgParams algParams;

  MTTKRP_Dense_Row_Kernel(const TensorImpl<ttb_real,ExecSpace,Layout>& X_,
                          const KtensorImpl<ttb_real,ExecSpace>& u_,
                          const ttb_indx n_,
                          const FacMatrixT<ttb_real,ExecSpace>& v_,
                          const AlgParams& algParams_) :
    XX(X_), uu(u_), nn(n_), vv(v_), algParams(algParams_) {}

  template <unsigned FBS, unsigned VS>
  void run() const
  {
    const TensorImpl<ttb_real,ExecSpace,Layout> X = XX;
    const KtensorImpl<ttb_real,ExecSpace> u = uu;
    const ttb_indx n = nn;
    const FacMatrixT<ttb_real,ExecSpace> v = vv;

    typedef Kokkos::TeamPolicy<ExecSpace> Policy;
    typedef typename Policy::member_type TeamMember;
    typedef Kokkos::View< ttb_indx**, Kokkos::LayoutRight, typename ExecSpace::scratch_memory_space , Kokkos::MemoryUnmanaged > TmpScratchSpace;

    static const bool is_gpu = Genten::is_gpu_space<ExecSpace>::value;
    static const unsigned FacBlockSize = FBS;
    static const unsigned VectorSize = is_gpu ? VS : 1;
    static const unsigned TeamSize = is_gpu ? 128/VectorSize : 1;

    /*const*/ unsigned nd = u.ndims();
    /*const*/ unsigned nc = u.ncomponents();
    /*const*/ ttb_indx ns = X.size(n);
    const ttb_indx N = (ns+TeamSize-1)/TeamSize;

    const size_t bytes = TmpScratchSpace::shmem_size(TeamSize, nd);
    Policy policy(N, TeamSize, VectorSize);
    Kokkos::parallel_for("mttkrp_kernel",
                         policy.set_scratch_size(0,Kokkos::PerTeam(bytes)),
                         KOKKOS_LAMBDA(const TeamMember& team)
    {
      // Row of v we write to
      const unsigned team_rank = team.team_rank();
      const unsigned team_size = team.team_size();
      /*const*/ ttb_indx i = team.league_rank()*team_size + team_rank;
      if (i >= ns)
        return;

      // Scratch space for storing tensor subscripts
      TmpScratchSpace scratch(team.team_scratch(0), team_size, nd);
      ttb_indx *sub = &scratch(team_rank, 0);

      // lambda function for MTTKRP for block of size nj
      auto row_func = [&](auto j, auto nj, auto Nj) {
        typedef TinyVecMaker<ExecSpace, ttb_real, unsigned, FacBlockSize, Nj(), VectorSize> TVM;

        // Work around internal-compiler errors in recent Intel compilers
        unsigned nd_ = nd;
        unsigned n_ = n;
        TensorImpl<ttb_real,ExecSpace,Layout> X_ = X;

        // Initialize our subscript array for row i of mode n
        Kokkos::single(Kokkos::PerThread(team), [&]()
        {
          for (unsigned l=0; l<nd_; ++l)
            sub[l] = 0;
          sub[n_] = i;
        });

        auto val = TVM::make(team, nj, 0.0);
        int done = 0;
        while (!done) {  // Would like to get some parallelism in this loop
          const ttb_indx k = X.sub2ind(sub);
          const ttb_real x_val = X[k];
          auto tmp = TVM::make(team, nj, x_val);
          tmp *= &(u.weights(j));
          for (unsigned m=0; m<nd_; ++m) {
            if (m != n_)
              tmp *= &(u[m].entry(sub[m],j));
          }
          val += tmp;

          Kokkos::single(Kokkos::PerThread(team), [&](int& dn)
          {
            dn = !X_.increment_sub(sub,n_);
          }, done);
        };
        val.store_plus(&v.entry(i,j));
      };

      // Do MTTKRP in blocks of size FacBlockSize
      for (unsigned j=0; j<nc; j+=FacBlockSize) {
        if (j+FacBlockSize <= nc) {
          const unsigned nj = FacBlockSize;
          row_func(j, nj, std::integral_constant<unsigned,nj>());
        }
        else {
          const unsigned nj = nc-j;
          row_func(j, nj, std::integral_constant<unsigned,0>());
        }
      }
    });
  }

};

// Khatri-Rao product of the factor matrices of u for the given modes, with
// column r scaled by the weight lambda_r
template <typename ttb_real, typename ExecSpace>
FacMatrixT<ttb_real,ExecSpace>
weighted_khatrirao(const Genten::KtensorT<ttb_real,ExecSpace>& u,
                   const std::vector<ttb_indx>& modes)
{
  FacMatrixT<ttb_real,ExecSpace> U = u.khatrirao(modes);
  if (modes.size() == 1) {
    // U is the factor matrix of u itself, so scale a copy
    FacMatrixT<ttb_real,ExecSpace> W(U.nRows(), U.nCols(), nullptr, false);
    deep_copy(W, U);
    U = W;
  }
  U.colScale(u.weights(), false);
  return U;
}

template <typename ttb_real, typename ExecSpace>
void mttkrp_phan(const Genten::TensorImpl<ttb_real,ExecSpace,Impl::TensorLayoutLeft>& X,
                 const Genten::KtensorT<ttb_real,ExecSpace>& u,
                 const ttb_indx n,
                 const Genten::FacMatrixT<ttb_real,ExecSpace>& v,
                 const Genten::AlgParams& algParams,
                 const bool zero_v)
{
  using fac_mat = FacMatrixT<ttb_real,ExecSpace>;
  using matricization_view_type =
    Kokkos::View<ttb_real**, Kokkos::LayoutLeft, ExecSpace>;

  const ttb_indx nc = u.ncomponents();     // Number of components
  const ttb_indx nd = u.ndims();           // Number of dimensions

  gt_assert(X.ndims() == nd);
  gt_assert(u.isConsistent());
  for (ttb_indx i = 0; i < nd; i++)
  {
    if (i != n)
      gt_assert(u[i].nRows() == X.size(i));
  }
  gt_assert( v.nRows() == X.size(n) );
  gt_assert( v.nCols() == nc );

  const ttb_real beta = zero_v ? 0.0 : 1.0;
  const ttb_indx szl = X.size_host().prod_less(n);
  const ttb_indx szr = X.size_host().prod_greater(n);
  const ttb_indx szn = X.size(n);

  if (n == 0) {
    std::vector<ttb_indx> modes(nd-1);
    for (ttb_indx i=0; i<nd-1; ++i)
      modes[i] = nd-1-i;
    fac_mat U = weighted_khatrirao(u, modes);
    matricization_view_type Y(X.getValues().ptr(), szn, szr);
    gemm(false, false, 1.0, Y, U.view(), beta, v.view()); // v = Y*U
  }
  else if (n == nd-1) {
    std::vector<ttb_indx> modes(nd-1);
    for (ttb_indx i=0; i<nd-1; ++i)
      modes[i] = nd-2-i;
    fac_mat U = weighted_khatrirao(u, modes);
    matricization_view_type Y(X.getValues().ptr(), szl, szn);
    gemm(true, false, 1.0, Y, U.view(), beta, v.view()); // v = Y'*U
  }
  else {
    std::vector<ttb_indx> modesl(nd-n-1);
    std::vector<ttb_indx> modesr(n);
    for (ttb_indx i=0; i<nd-n-1; ++i)
      modesl[i] = nd-1-i;
    for (ttb_indx i=0; i<n; ++i)
      modesr[i] = n-1-i;

    fac_mat Ul = weighted_khatrirao(u, modesl);
    fac_mat Ur = u.khatrirao(modesr);
    fac_mat tmp(szl*szn, nc, nullptr, false);
    matricization_view_type Y(X.getValues().ptr(), szl*szn, szr);
    gemm(false, false, 1.0, Y, Ul.view(), ttb_real(0.0), tmp.view()); // tmp = Y*Ul

    if (zero_v) {
      GENTEN_TIME_MONITOR("Zero-v");
      v = ttb_real(0.0);
    }
    {
      GENTEN_TIME_MONITOR("Multiply");
      const bool is_gpu = Genten::is_gpu_space<ExecSpace>::value;
      static const ttb_indx VectorSize = is_gpu ? 32 : 1;
      using PolicyType = Kokkos::TeamPolicy<ExecSpace>;
      Kokkos::parallel_for(
        PolicyType(szn, 1, VectorSize),
        KOKKOS_LAMBDA(const typename PolicyType::member_type& team)
      {
        const ttb_indx row = team.league_rank();
        for (ttb_indx s=0; s<szl; ++s) {
          Kokkos::parallel_for(Kokkos::ThreadVectorRange(team,nc),
                               [&](const ttb_indx col)
          {
            v.entry(row,col) += tmp(row*szl+s,col)*Ur.entry(s,col);
          });
        }
      });
    }
  }
}

template <typename ttb_real, typename ExecSpace>
void mttkrp_phan(const Genten::TensorImpl<ttb_real,ExecSpace,Impl::TensorLayoutRight>& X,
                 const Genten::KtensorT<ttb_real,ExecSpace>& u,
                 const ttb_indx n,
                 const Genten::FacMatrixT<ttb_real,ExecSpace>& v,
                 const Genten::AlgParams& algParams,
                 const bool zero_v)
{
  using fac_mat = FacMatrixT<ttb_real,ExecSpace>;
  using matricization_view_type =
    Kokkos::View<ttb_real**, Kokkos::LayoutLeft, ExecSpace>;

  const ttb_indx nc = u.ncomponents();     // Number of components
  const ttb_indx nd = u.ndims();           // Number of dimensions

  gt_assert(X.ndims() == nd);
  gt_assert(u.isConsistent());
  for (ttb_indx i = 0; i < nd; i++)
  {
    if (i != n)
      gt_assert(u[i].nRows() == X.size(i));
  }
  gt_assert( v.nRows() == X.size(n) );
  gt_assert( v.nCols() == nc );

  const ttb_real beta = zero_v ? 0.0 : 1.0;
  const ttb_indx szl = X.size_host().prod_less(n);
  const ttb_indx szr = X.size_host().prod_greater(n);
  const ttb_indx szn = X.size(n);

  // LayoutRight tensor is the same as a LayoutLeft tensor with the
  // modes reversed, so the strategy here is to map the LayoutLeft algorithm
  // n -> nd-n-1 and the modes reversed.  However, I left the definitions of
  // szl and szr the same, so interchange szl and szr.

  if (n == 0) {
    std::vector<ttb_indx> modes(nd-1);
    for (ttb_indx i=0; i<nd-1; ++i)
      modes[i] = i+1;
    fac_mat U = weighted_khatrirao(u, modes);
    matricization_view_type Y(X.getValues().ptr(), szr, szn);
    gemm(true, false, 1.0, Y, U.view(), beta, v.view()); // v = Y'*U
  }
  else if (n == nd-1) {
    std::vector<ttb_indx> modes(nd-1);
    for (ttb_indx i=0; i<nd-1; ++i)
      modes[i] = i;
    fac_mat U = weighted_khatrirao(u, modes);
    matricization_view_type Y(X.getValues().ptr(), szn, szl);
    gemm(false, false, 1.0, Y, U.view(), beta, v.view()); // v = Y*U
  }
  else {
    std::vector<ttb_indx> modesl(n);
    std::vector<ttb_indx> modesr(nd-n-1);
    for (ttb_indx i=0; i<n; ++i)
      modesl[i] = i;
    for (ttb_indx i=0; i<nd-n-1; ++i)
      modesr[i] = n+i+1;

    fac_mat Ul = weighted_khatrirao(u, modesl);
    fac_mat Ur = u.khatrirao(modesr);
    fac_mat tmp(szr*szn, nc, nullptr, false);
    matricization_view_type Y(X.getValues().ptr(), szr*szn, szl);
    gemm(false, false, 1.0, Y, Ul.view(), ttb_real(0.0), tmp.view()); // tmp = Y*Ul

    if (zero_v) {
      GENTEN_TIME_MONITOR("Zero-v");
      v = ttb_real(0.0);
    }
    {
      GENTEN_TIME_MONITOR("Multiply");
      using PolicyType = Kokkos::TeamPolicy<ExecSpace>;
      const bool is_gpu = Genten::is_gpu_space<ExecSpace>::value;
      static const ttb_indx VectorSize = is_gpu ? 32 : 1;
      Kokkos::parallel_for(
        PolicyType(szn, 1, VectorSize),
        KOKKOS_LAMBDA(const typename PolicyType::member_type& team)
      {
        const ttb_indx row = team.league_rank();
        for (ttb_indx s=0; s<szr; ++s) {
          Kokkos::parallel_for(Kokkos::ThreadVectorRange(team,nc),
                               [&](const ttb_indx col)
          {
            v.entry(row,col) += tmp(row*szr+s,col)*Ur.entry(s,col);
          });
        }
      });
    }
  }
}

template <typename ttb_real, typename ExecSpace, typename Layout>
struct MTTKRP_Dense_Perm_Kernel {
  const TensorImpl<ttb_real,ExecSpace,Layout> XX;
  const KtensorImpl<ttb_real,ExecSpace> uu;
  const ttb_indx nn;
  const FacMatrixT<ttb_real,ExecSpace> vv;
  const AlgParams algParams;

  MTTKRP_Dense_Perm_Kernel(const TensorImpl<ttb_real,ExecSpace,Layout>& X_,
                          const KtensorImpl<ttb_real,ExecSpace>& u_,
                          const ttb_indx n_,
                          const FacMatrixT<ttb_real,ExecSpace>& v_,
                          const AlgParams& algParams_) :
    XX(X_), uu(u_), nn(n_), vv(v_), algParams(algParams_) {}

  template <unsigned FBS, unsigned VS>
  void run() const
  {
    const TensorImpl<ttb_real,ExecSpace,Layout> X = XX;
    const KtensorImpl<ttb_real,ExecSpace> u = uu;
    const ttb_indx n = nn;
    const FacMatrixT<ttb_real,ExecSpace> v = vv;

    /*const*/ ttb_indx nd = u.ndims();
    /*const*/ ttb_indx nc = u.ncomponents();
    static const bool is_gpu = Genten::is_gpu_space<ExecSpace>::value;
    static const ttb_indx FacBlockSize = FBS;
    static const ttb_indx VectorSize = is_gpu ? VS : 1;
    static const ttb_indx TeamSize = is_gpu ? 128/VectorSize : 1;
		/*const*/  ttb_indx TileWidth = algParams.mttkrp_dense_tile_width ? algParams.mttkrp_dense_tile_width : 1;
		/*const*/ ttb_indx TileVol = 1;
		for (ttb_indx i = 0; i < nd - 1; ++i)
			TileVol *= TileWidth;
		const ttb_indx ElemPerTeam = TeamSize * TileVol;

		// pad the size array (m!=n)
		IndxArray padded_size_host(nd);
		/*const*/ ttb_indx nePadded = 1;
		/*const*/ ttb_indx SliceVol = 1;
		for (ttb_indx m=0; m<nd; ++m) {
			padded_size_host[m] = X.size(m);
			if (m != n) {
				padded_size_host[m] = ((padded_size_host[m] + TileWidth - 1)/TileWidth)*TileWidth;
				assert(padded_size_host[m] == X.size(m)); // assert that size is already padded
				SliceVol *= padded_size_host[m];
			}
			nePadded *= padded_size_host[m];
		}
		const ttb_indx TilesPerSlice = SliceVol / TileVol;

		// send to device
		IndxArrayT<ExecSpace> padded_size = create_mirror_view(ExecSpace(), padded_size_host);
		deep_copy(padded_size, padded_size_host);

    const ttb_indx N = (nePadded+ElemPerTeam-1)/ElemPerTeam;

		IndxArray tile_offsets_host(TileVol * (nd-1));
		for (ttb_indx ii=0; ii<TileVol; ++ii) {
			ttb_indx cumprod = TileVol;
			ttb_indx ind = ii;
			ttb_indx sbs;
			for (ttb_indx m=0; m < (nd-1); ++m) {
				cumprod = cumprod / TileWidth;
				sbs = ind / cumprod;
				tile_offsets_host[ii*(nd-1)+m] = sbs;
				ind = ind - (sbs * cumprod);
			}
		}
		IndxArrayT<ExecSpace> tile_offsets = create_mirror_view(ExecSpace(), tile_offsets_host);
		deep_copy(tile_offsets, tile_offsets_host);

    typedef Kokkos::TeamPolicy<ExecSpace> Policy;
    typedef typename Policy::member_type TeamMember;
		typedef Kokkos::View< ttb_indx**, Kokkos::LayoutRight, typename ExecSpace::scratch_memory_space , Kokkos::MemoryUnmanaged > TmpScratchSpace;
		size_t bytes = TmpScratchSpace::shmem_size(TeamSize, 2 * nd);

    Policy policy(N, TeamSize, VectorSize);
		Kokkos::parallel_for(
				"mttkrp_kernel", policy.set_scratch_size(0, Kokkos::PerTeam(bytes)), KOKKOS_LAMBDA(const TeamMember & team)
		{
			const unsigned team_rank = team.team_rank();
			const unsigned team_size = team.team_size();
			const ttb_indx anchorIndx = team.league_rank() * team_size + team_rank;
			// Get the anchor subscript
			TmpScratchSpace scratchAnchor(team.team_scratch(0), team_size, nd);
			TmpScratchSpace scratchSub(team.team_scratch(0), team_size, nd);
			ttb_indx* anchor = &scratchAnchor(team_rank, 0);
			ttb_indx* sub = &scratchSub(team_rank, 0);

			const ttb_indx slice = anchorIndx / TilesPerSlice;
			if (slice >= X.size(n))
				return;

			const ttb_indx tile  = anchorIndx % TilesPerSlice;
			ttb_indx cumprod = SliceVol / TileVol;
			ttb_indx ind = tile;
			ttb_indx sbs;
			for (ttb_indx m=0; m < nd; ++m) {
				if (m != n) {
					cumprod = cumprod / (padded_size[m] / TileWidth);
					sbs = ind / cumprod;
					anchor[m] = sbs * TileWidth;
					ind = ind - (sbs * cumprod);
				} else {
					anchor[m] = slice;
				}
			}
			
			const ttb_indx k = anchor[n];

			auto col_chunk = [&](auto j, auto nj, auto Nj) {
				typedef TinyVecMaker<ExecSpace, ttb_real, unsigned, FacBlockSize, Nj(), VectorSize> TVM;
				auto val = TVM::make(team, nj, 0.0);
				auto tmp = TVM::make(team, nj, 0.0);

				for (ttb_indx ii=0; ii<TileVol; ++ii) {

					// get location from offsets
					ttb_indx i = 0;
					bool inBounds = true;
					ttb_indx dim_inc = ii*(nd-1);
					for (ttb_indx m=0; m<nd;++m) {
						sub[m] = anchor[m];
						if (m != n) {
							sub[m] += tile_offsets[dim_inc++];
							inBounds = (inBounds && (sub[m] < X.size(m)));
						}
						i += sub[m] * X.cumprod(m);
					}
					if (!inBounds)
						continue;
					
					const ttb_real x_val = X[i]; // NB: repeated read

					tmp.load(&(u.weights(j))); // NB: repeated read
					tmp *= x_val;
					for (ttb_indx m = 0; m < nd; ++m) {
						if (m != n)
							tmp *= &(u[m].entry(sub[m], j));
					}
					val += tmp;
				} // element in tile loop
				val.atomic_store_plus(&v.entry(k,j));
			}; // column chunk function
      for (unsigned j=0; j<nc; j+=FacBlockSize) {
        if (j+FacBlockSize <= nc) {
          const unsigned nj = FacBlockSize;
          col_chunk(j, nj, std::integral_constant<unsigned,nj>());
        }
        else {
          const unsigned nj = nc-j;
          col_chunk(j, nj, std::integral_constant<unsigned,0>());
        }
      } // column chunk loop
		}); // league & team parallelism over tensor tiles
  } // void run ()

};

} // namespace Genten
} // namespace Impl

template <typename ttb_real, typename ExecSpace>
void Genten::mttkrp(const Genten::TensorT<ttb_real,ExecSpace>& X,
                    const Genten::KtensorT<ttb_real,ExecSpace>& u_in,
                    const ttb_indx n,
                    const Genten::FacMatrixT<ttb_real,ExecSpace>& v,
                    const Genten::AlgParams& algParams,
                    const bool zero_v)
{
  GENTEN_TIME_MONITOR("MTTKRP");
#ifdef HAVE_CALIPER
  cali::Function cali_func("Genten::mttkrp");
#endif

  // For complex scalar types, MTTKRP uses the complex conjugate of u (see
  // the Sptensor version)
  const auto u = Genten::conj(u_in);

  const ttb_indx nc = u.ncomponents();     // Number of components
  const ttb_indx nd = u.ndims();           // Number of dimensions

  gt_assert(X.ndims() == nd);
  gt_assert(u.isConsistent());
  for (ttb_indx i = 0; i < nd; i++)
  {
    if (i != n)
      gt_assert(u[i].nRows() == X.size(i));
  }
  gt_assert( v.nRows() == X.size(n) );
  gt_assert( v.nCols() == nc );

  if (algParams.mttkrp_method == MTTKRP_Method::Default ||
      algParams.mttkrp_method == MTTKRP_Method::RowBased) {
    if (zero_v)
      v = ttb_real(0.0);

    if (X.has_left_impl()) {
      Genten::Impl::MTTKRP_Dense_Row_Kernel<ttb_real,ExecSpace,Impl::TensorLayoutLeft> kernel(
        X.left_impl(),u.impl(),n,v,algParams);
      Genten::Impl::run_row_simd_kernel(kernel, nc);
    }
    else {
      Genten::Impl::MTTKRP_Dense_Row_Kernel<ttb_real,ExecSpace,Impl::TensorLayoutRight> kernel(
        X.right_impl(),u.impl(),n,v,algParams);
      Genten::Impl::run_row_simd_kernel(kernel, nc);
    }
  }
  else if (algParams.mttkrp_method == MTTKRP_Method::Phan) {
    if (X.has_left_impl())
      Impl::mttkrp_phan(X.left_impl(), u, n, v, algParams, zero_v);
    else {
      Impl::mttkrp_phan(X.right_impl(), u, n, v, algParams, zero_v);
      // LayoutRight tensor is the same as a LayoutLeft tensor with the
      // modes reversed, so call the LayoutLeft algorithm mapping n -> nd-n-1
      // and reversing the modes.

      // KtensorT<ttb_real,ExecSpace> ul(nc, nd);
      // IndxArray szh(nd);
      // for (ttb_indx i=0; i<nd; ++i) {
      //   szh[i] = X.size(nd-i-1);
      //   ul.set_factor(i, u[nd-i-1]);
      // }
      // ul.setWeights(u.weights());
      // IndxArrayT<ExecSpace> sz = create_mirror_view(ExecSpace(), szh);
      // deep_copy(sz, szh);
      // TensorImpl<ttb_real,ExecSpace,Impl::TensorLayoutLeft> Xl(sz, X.getValues());
      // Impl::mttkrp_phan(Xl, ul, nd-n-1, v, algParams, zero_v);
    }
  }
  else if (algParams.mttkrp_method == MTTKRP_Method::Perm) {
    if (zero_v)
      v = ttb_real(0.0);

    if (X.has_left_impl()) {
      Genten::Impl::MTTKRP_Dense_Perm_Kernel<ttb_real,ExecSpace,Impl::TensorLayoutLeft> kernel(
        X.left_impl(),u.impl(),n,v,algParams);
      Genten::Impl::run_row_simd_kernel(kernel, nc);
    }
    else {
      Genten::Impl::MTTKRP_Dense_Perm_Kernel<ttb_real,ExecSpace,Impl::TensorLayoutRight> kernel(
        X.right_impl(),u.impl(),n,v,algParams);
      Genten::Impl::run_row_simd_kernel(kernel, nc);
    }

  } 
  else
    Genten::error(std::string("Unknown MTTKRP method:  ") +
                  std::string(MTTKRP_Method::names[algParams.mttkrp_method]));
}

#define INST_MACRO(SCALAR,SPACE)                                               \
  template                                                              \
  SCALAR innerprod<>(const Genten::SptensorT<SCALAR,SPACE>& s,               \
                       const Genten::KtensorT<SCALAR,SPACE>& u,                \
                       const Genten::ArrayT<SCALAR,SPACE>& lambda);            \
                                                                        \
  template                                                              \
  SCALAR innerprod<>(const Genten::TensorT<SCALAR,SPACE>& s,                 \
                       const Genten::KtensorT<SCALAR,SPACE>& u,                \
                       const Genten::ArrayT<SCALAR,SPACE>& lambda);            \
                                                                        \
  template                                                              \
  void mttkrp<>(const Genten::SptensorT<SCALAR,SPACE>& X,                      \
                const Genten::KtensorT<SCALAR,SPACE>& u,                       \
                const ttb_indx n,                                       \
                const Genten::FacMatrixT<SCALAR,SPACE>& v,                     \
                const AlgParams& algParams,                             \
                const bool zero_v);                                     \
                                                                        \
  template                                                              \
  void mttkrp<>(const Genten::TensorT<SCALAR,SPACE>& X,                        \
                const Genten::KtensorT<SCALAR,SPACE>& u,                       \
                const ttb_indx n,                                       \
                const Genten::FacMatrixT<SCALAR,SPACE>& v,                     \
                const AlgParams& algParams,                             \
                const bool zero_v);                                     \
                                                                        \
  template                                                              \
  void mttkrp_all<>(const Genten::SptensorT<SCALAR,SPACE>& X,                  \
                    const Genten::KtensorT<SCALAR,SPACE>& u,                   \
                    const Genten::KtensorT<SCALAR,SPACE>& v,                   \
                    const ttb_indx mode_beg,                            \
                    const ttb_indx mode_end,                            \
                    const AlgParams& algParams,                         \
                    const bool zero_v);
GENTEN_INST(INST_MACRO)
