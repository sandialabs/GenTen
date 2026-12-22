//@HEADER
// ************************************************************************
//     Genten: Software for Generalized Tensor Decompositions
//     by Sandia National Laboratories
//
// Sandia National Laboratories is a multimission laboratory managed
// and operated by National Technology and Engineering Solutions of Sandia,
// LLC., a wholly owned subsidiary of Honeywell International, Inc., for the
// U.S. Department of Energy's National Nuclear Security Administration under
// contract DE-NA0003525.
//
// Copyright 2017 National Technology & Engineering Solutions of Sandia, LLC
// (NTESS). Under the terms of Contract DE-NA0003525 with NTESS, the U.S.
// Government retains certain rights in this software.
// ************************************************************************
//@HEADER

// Tests of the complex scalar type support:  the conjugation conventions of
// the tensor operations (inner products, norms and MTTKRP) are checked
// against direct computations, the gradient of the CP objective is checked
// against finite differences, and CP-ALS and CP-OPT are checked to recover a
// complex low-rank tensor.

#include <Genten_CP_Model.hpp>
#include <Genten_CpAls.hpp>
#include <Genten_DistTensorContext.hpp>
#include <Genten_IOtext.hpp>
#include <Genten_TensorIO.hpp>
#include <Genten_Kokkos.hpp>
#include <Genten_Ktensor.hpp>
#include <Genten_MixedFormatOps.hpp>
#include <Genten_Sptensor.hpp>
#include <Genten_Tensor.hpp>
#include <Genten_Util.hpp>

#include "Genten_Test_Utils.hpp"

#include <gtest/gtest.h>

#ifdef HAVE_ROL
#include <Genten_CP_Opt_Rol.hpp>
#endif

#include <random>
#include <sstream>

#ifdef HAVE_COMPLEX_SCALAR_TYPES

namespace Genten {
namespace UnitTests {

template <typename Config> struct TestComplexT : public ::testing::Test {
  using ttb_real = typename Config::ttb_real;
  using exec_space = typename Config::exec_space;
};

TYPED_TEST_SUITE(TestComplexT, genten_complex_test_types);

namespace {

// Relative tolerance for values computed as sums of a modest number of terms
template <typename Scalar> magnitude_t<Scalar> complex_test_tol() {
  return 1000 * std::numeric_limits<magnitude_t<Scalar>>::epsilon();
}

template <typename Scalar>
::testing::AssertionResult complex_near(const Scalar &a, const Scalar &b,
                                        const magnitude_t<Scalar> scale) {
  using mag_type = magnitude_t<Scalar>;
  const mag_type diff = ScalarTraits<Scalar>::abs(a - b);
  const mag_type tol = complex_test_tol<Scalar>() * (mag_type(1) + scale);
  if (diff <= tol)
    return ::testing::AssertionSuccess();
  std::stringstream ss;
  ss << "(" << real(a) << "," << imag(a) << ") != (" << real(b) << ","
     << imag(b) << "), |difference| = " << diff << " > " << tol;
  return ::testing::AssertionFailure() << ss.str();
}

// Fill a host Ktensor with random complex factors and weights
template <typename Scalar>
void fill_random(const KtensorT<Scalar, DefaultHostExecutionSpace> &u,
                 std::mt19937 &gen) {
  using mag_type = magnitude_t<Scalar>;
  std::uniform_real_distribution<mag_type> dist(-1.0, 1.0);
  for (ttb_indx n = 0; n < u.ndims(); ++n)
    for (ttb_indx i = 0; i < u[n].nRows(); ++i)
      for (ttb_indx r = 0; r < u.ncomponents(); ++r)
        u[n](i, r) = Scalar(dist(gen), dist(gen));
  for (ttb_indx r = 0; r < u.ncomponents(); ++r)
    u.weights(r) = Scalar(mag_type(1.5) + dist(gen), dist(gen));
}

// Entry (i,j,k) of the full tensor of a 3-way host Ktensor
template <typename Scalar>
Scalar full_entry(const KtensorT<Scalar, DefaultHostExecutionSpace> &u,
                  const ttb_indx i, const ttb_indx j, const ttb_indx k) {
  Scalar val = Scalar(0);
  for (ttb_indx r = 0; r < u.ncomponents(); ++r)
    val += u.weights(r) * u[0](i, r) * u[1](j, r) * u[2](k, r);
  return val;
}

// Relative difference between the full tensors of two 3-way host Ktensors
template <typename Scalar>
magnitude_t<Scalar>
relative_diff(const KtensorT<Scalar, DefaultHostExecutionSpace> &u,
              const KtensorT<Scalar, DefaultHostExecutionSpace> &v) {
  magnitude_t<Scalar> diff2 = 0, nrm2 = 0;
  for (ttb_indx k = 0; k < u[2].nRows(); ++k)
    for (ttb_indx j = 0; j < u[1].nRows(); ++j)
      for (ttb_indx i = 0; i < u[0].nRows(); ++i) {
        diff2 += abs2(full_entry(u, i, j, k) - full_entry(v, i, j, k));
        nrm2 += abs2(full_entry(v, i, j, k));
      }
  return std::sqrt(diff2 / nrm2);
}

} // namespace

TYPED_TEST(TestComplexT, TensorOps) {
  GENTEN_TEST_TYPES;
  using exec_space = typename TestFixture::exec_space;
  using mag_type = magnitude_t<ttb_real>;
  static_assert(is_complex_v<ttb_real>);

  const ttb_indx nc = 2;
  const IndxArray dims = {4, 5, 3};
  std::mt19937 gen(12345);

  // Random complex Ktensors u (the data) and v
  Ktensor u(nc, 3, dims), v(nc, 3, dims);
  fill_random(u, gen);
  fill_random(v, gen);

  // Dense and sparse tensors of the data
  Tensor X(u);
  Sptensor Xs(X);
  INFO_MSG("Full tensor of a complex Ktensor is correct");
  mag_type xnorm2 = 0;
  for (ttb_indx k = 0; k < dims[2]; ++k)
    for (ttb_indx j = 0; j < dims[1]; ++j)
      for (ttb_indx i = 0; i < dims[0]; ++i) {
        const ttb_real x = full_entry(u, i, j, k);
        ASSERT_TRUE(complex_near(X[i + dims[0] * (j + dims[1] * k)], x,
                                 ScalarTraits<ttb_real>::abs(x)));
        xnorm2 += abs2(x);
      }
  ASSERT_EQ(Xs.nnz(), X.numel());

  // Device copies
  TensorT<ttb_real, exec_space> X_dev = create_mirror_view(exec_space(), X);
  deep_copy(X_dev, X);
  SptensorT<ttb_real, exec_space> Xs_dev = create_mirror_view(exec_space(), Xs);
  deep_copy(Xs_dev, Xs);
  KtensorT<ttb_real, exec_space> u_dev = create_mirror_view(exec_space(), u);
  deep_copy(u_dev, u);
  KtensorT<ttb_real, exec_space> v_dev = create_mirror_view(exec_space(), v);
  deep_copy(v_dev, v);

  // Norms are the (real) Frobenius norms
  INFO_MSG("Norms of complex tensors are correct");
  const mag_type xnorm = std::sqrt(xnorm2);
  ASSERT_TRUE(complex_near(ttb_real(X_dev.norm()), ttb_real(xnorm), xnorm));
  ASSERT_TRUE(complex_near(ttb_real(Xs_dev.norm()), ttb_real(xnorm), xnorm));
  ASSERT_TRUE(
      complex_near(ttb_real(u_dev.normFsq()), ttb_real(xnorm2), xnorm2));

  // Inner product <X,v> = sum conj(X(i,j,k)) * v(i,j,k)
  INFO_MSG("Inner products of complex tensors are correct");
  ttb_real ip_ref = ttb_real(0);
  mag_type ip_scale = 0;
  for (ttb_indx k = 0; k < dims[2]; ++k)
    for (ttb_indx j = 0; j < dims[1]; ++j)
      for (ttb_indx i = 0; i < dims[0]; ++i) {
        const ttb_real t = conj(full_entry(u, i, j, k)) * full_entry(v, i, j, k);
        ip_ref += t;
        ip_scale += ScalarTraits<ttb_real>::abs(t);
      }
  ASSERT_TRUE(complex_near(innerprod(X_dev, v_dev), ip_ref, ip_scale));
  ASSERT_TRUE(complex_near(innerprod(Xs_dev, v_dev), ip_ref, ip_scale));

  // MTTKRP conjugates the Ktensor:  V(i,r) = sum_{j,k} X(i,j,k) *
  // conj(lambda_r * v_1(j,r) * v_2(k,r)) for mode 0, and similarly for the other modes
  Xs_dev.createPermutation();
  const bool is_gpu = SpaceProperties<exec_space>::is_gpu;
  const std::pair<MTTKRP_Method::type, bool> methods[] = {
      {MTTKRP_Method::OrigKokkos, true}, {MTTKRP_Method::Atomic, true},
      {MTTKRP_Method::Duplicated, true}, {MTTKRP_Method::Single, true},
      {MTTKRP_Method::Perm, true},       {MTTKRP_Method::RowBased, false},
      {MTTKRP_Method::Phan, false}};
  for (const auto &[method, sparse] : methods) {
    if (is_gpu && (method == MTTKRP_Method::Duplicated ||
                   method == MTTKRP_Method::Single))
      continue;
    std::stringstream msg;
    msg << "MTTKRP of a complex " << (sparse ? "sparse" : "dense")
        << " tensor is correct with method " << MTTKRP_Method::names[method];
    INFO_MSG(msg.str().c_str());
    AlgParams algParams;
    algParams.mttkrp_method = method;
    for (ttb_indx n = 0; n < 3; ++n) {
      FacMatrixT<ttb_real, exec_space> V_dev(dims[n], nc);
      if (sparse)
        mttkrp(Xs_dev, v_dev, n, V_dev, algParams);
      else
        mttkrp(X_dev, v_dev, n, V_dev, algParams);
      auto V = create_mirror_view(V_dev);
      deep_copy(V, V_dev);
      for (ttb_indx r = 0; r < nc; ++r) {
        for (ttb_indx m = 0; m < dims[n]; ++m) {
          ttb_real ref = ttb_real(0);
          mag_type scale = 0;
          for (ttb_indx k = 0; k < dims[2]; ++k)
            for (ttb_indx j = 0; j < dims[1]; ++j)
              for (ttb_indx i = 0; i < dims[0]; ++i) {
                const ttb_indx sub[3] = {i, j, k};
                if (sub[n] != m)
                  continue;
                ttb_real krp = v.weights(r);
                for (ttb_indx d = 0; d < 3; ++d)
                  if (d != n)
                    krp *= v[d](sub[d], r);
                const ttb_real t = full_entry(u, i, j, k) * conj(krp);
                ref += t;
                scale += ScalarTraits<ttb_real>::abs(t);
              }
          EXPECT_TRUE(complex_near(V(m, r), ref, scale)) << "mode " << n << " m " << m << " r " << r;
        }
      }
    }
  }
}

TYPED_TEST(TestComplexT, TextIO) {
  GENTEN_TEST_TYPES;
  using mag_type = magnitude_t<ttb_real>;
  using real_type = DefaultScalarType;
  const mag_type tol = complex_test_tol<ttb_real>();

  const ttb_indx nc = 2;
  const IndxArray dims = {4, 3, 2};
  std::mt19937 gen(97);
  Ktensor u(nc, 3, dims);
  fill_random(u, gen);
  Tensor X(u);
  Sptensor Xs(X);

  auto first_line = [](const std::string &str) {
    return str.substr(0, str.find('\n'));
  };

  // Dense tensor round trip
  {
    std::stringstream ss;
    export_tensor(ss, X);
    EXPECT_EQ(first_line(ss.str()), "tensor complex");
    Tensor Y;
    import_tensor(ss, Y);
    ASSERT_EQ(Y.numel(), X.numel());
    for (ttb_indx i = 0; i < X.numel(); ++i)
      EXPECT_TRUE(complex_near(Y[i], X[i], tol));
  }

  // Sparse tensor round trip, with one-based indices
  {
    std::stringstream ss;
    export_sptensor(ss, Xs, true, 15, false);
    EXPECT_EQ(first_line(ss.str()), "sptensor indices-start-at-one complex");
    Sptensor Ys;
    import_sptensor(ss, Ys);
    ASSERT_EQ(Ys.nnz(), Xs.nnz());
    for (ttb_indx i = 0; i < Xs.nnz(); ++i) {
      for (ttb_indx j = 0; j < Xs.ndims(); ++j)
        EXPECT_EQ(Ys.subscript(i, j), Xs.subscript(i, j));
      EXPECT_TRUE(complex_near(Ys.value(i), Xs.value(i), tol));
    }
  }

  // Ktensor round trip (export_ktensor() requires a file).  Each MPI rank
  // uses its own file.
  {
    const std::string fname = std::string("complex_ktensor_") +
                              ScalarTypeTraits<ttb_real>::name + "_" +
                              std::to_string(DistContext::rank()) + ".txt";
    export_ktensor(fname, u);
    Ktensor v;
    import_ktensor(fname, v);
    std::remove(fname.c_str());
    ASSERT_EQ(v.ndims(), u.ndims());
    ASSERT_EQ(v.ncomponents(), u.ncomponents());
    for (ttb_indx r = 0; r < nc; ++r)
      EXPECT_TRUE(complex_near(v.weights(r), u.weights(r), tol));
    for (ttb_indx n = 0; n < u.ndims(); ++n)
      for (ttb_indx i = 0; i < u[n].nRows(); ++i)
        for (ttb_indx r = 0; r < nc; ++r)
          EXPECT_TRUE(complex_near(v[n](i, r), u[n](i, r), tol));
  }

  // Real data read into a complex type has zero imaginary parts
  {
    std::stringstream ss("tensor\n1\n2\n1.5\n-2.0\n");
    Tensor Y;
    import_tensor(ss, Y);
    EXPECT_EQ(Y[0], ttb_real(1.5));
    EXPECT_EQ(Y[1], ttb_real(-2.0));

    std::stringstream ss2("sptensor\n2\n3 4\n1\n2 1 4.0\n");
    Sptensor Ys;
    import_sptensor(ss2, Ys);
    ASSERT_EQ(Ys.nnz(), ttb_indx(1));
    EXPECT_EQ(Ys.value(0), ttb_real(4.0));

    // Without a header, values are real
    std::stringstream ss3("0 1 2.5\n2 0 -1.0\n");
    import_sptensor(ss3, Ys);
    ASSERT_EQ(Ys.nnz(), ttb_indx(2));
    EXPECT_EQ(Ys.size(0), ttb_indx(3));
    EXPECT_EQ(Ys.value(0), ttb_real(2.5));
    EXPECT_EQ(Ys.value(1), ttb_real(-1.0));
  }

  // Modifiers may appear in any order
  {
    std::stringstream ss("sptensor complex indices-start-at-one\n"
                         "2\n3 4\n1\n3 4 1.0 -2.0\n");
    Sptensor Ys;
    import_sptensor(ss, Ys);
    ASSERT_EQ(Ys.nnz(), ttb_indx(1));
    EXPECT_EQ(Ys.subscript(0, 0), ttb_indx(2));
    EXPECT_EQ(Ys.subscript(0, 1), ttb_indx(3));
    EXPECT_EQ(Ys.value(0), ttb_real(1.0, -2.0));
  }

  // Complex data cannot be read into a real type, and unknown modifiers
  // are errors
  {
    std::stringstream ss("tensor complex\n1\n1\n1.0 2.0\n");
    TensorT<real_type, DefaultHostExecutionSpace> Y;
    EXPECT_ANY_THROW(import_tensor(ss, Y));

    std::stringstream ss2("sptensor complex\n1\n2\n1\n0 1.0 2.0\n");
    SptensorT<real_type, DefaultHostExecutionSpace> Ys;
    EXPECT_ANY_THROW(import_sptensor(ss2, Ys));

    std::stringstream ss3("tensor imaginary\n1\n1\n1.0\n");
    Tensor Z;
    EXPECT_ANY_THROW(import_tensor(ss3, Z));
  }
}

TYPED_TEST(TestComplexT, BinaryIO) {
  GENTEN_TEST_TYPES;
  using exec_space = typename TestFixture::exec_space;
  using real_type = DefaultScalarType;
  using host = DefaultHostExecutionSpace;

  const ttb_indx nc = 2;
  const IndxArray dims = {4, 3, 2};
  std::mt19937 gen(53);
  Ktensor u(nc, 3, dims);
  fill_random(u, gen);
  Tensor X(u);
  Sptensor Xs(X);

  // Each MPI rank uses its own files for the serial tests
  const std::string prefix = std::string("complex_binary_") +
                             ScalarTypeTraits<ttb_real>::name + "_" +
                             SpaceProperties<exec_space>::name() + "_";
  const std::string rank_prefix =
      prefix + std::to_string(DistContext::rank()) + "_";
  const std::string sp_file = rank_prefix + "sparse.bin";
  const std::string dn_file = rank_prefix + "dense.bin";

  // Complex round trips are exact since values are written with 64 bits
  TensorWriter<ttb_real, host>(sp_file).writeBinary(Xs);
  TensorWriter<ttb_real, host>(dn_file).writeBinary(X);
  {
    TensorReader<ttb_real, host> reader(sp_file);
    ASSERT_TRUE(reader.isBinary() && reader.isSparse());
    EXPECT_TRUE(reader.readBinarySparseHeader().is_complex);
    reader.read();
    Sptensor Ys = reader.getSparseTensor();
    ASSERT_EQ(Ys.nnz(), Xs.nnz());
    for (ttb_indx i = 0; i < Xs.nnz(); ++i) {
      for (ttb_indx j = 0; j < Xs.ndims(); ++j)
        EXPECT_EQ(Ys.subscript(i, j), Xs.subscript(i, j));
      EXPECT_EQ(Ys.value(i), Xs.value(i));
    }
  }
  {
    TensorReader<ttb_real, host> reader(dn_file);
    ASSERT_TRUE(reader.isBinary() && reader.isDense());
    EXPECT_TRUE(reader.readBinaryDenseHeader().is_complex);
    reader.read();
    Tensor Y = reader.getDenseTensor();
    ASSERT_EQ(Y.numel(), X.numel());
    for (ttb_indx i = 0; i < X.numel(); ++i)
      EXPECT_EQ(Y[i], X[i]);
  }

  // Complex files cannot be read into a real type
  {
    TensorReader<real_type, host> reader_sp(sp_file);
    EXPECT_ANY_THROW(reader_sp.read());
    TensorReader<real_type, host> reader_dn(dn_file);
    EXPECT_ANY_THROW(reader_dn.read());
  }

  // Real files (the original format) read into a complex type have zero
  // imaginary parts
  {
    TensorT<real_type, host> R(dims);
    for (ttb_indx i = 0; i < R.numel(); ++i)
      R[i] = real_type(i) - real_type(5.5);
    SptensorT<real_type, host> Rs(R);
    TensorWriter<real_type, host>(sp_file).writeBinary(Rs);
    TensorWriter<real_type, host>(dn_file).writeBinary(R);
    using real_reader = TensorReader<real_type, host>;
    EXPECT_FALSE(real_reader(sp_file).readBinarySparseHeader().is_complex);

    TensorReader<ttb_real, host> reader_sp(sp_file);
    reader_sp.read();
    Sptensor Ys = reader_sp.getSparseTensor();
    ASSERT_EQ(Ys.nnz(), Rs.nnz());
    for (ttb_indx i = 0; i < Rs.nnz(); ++i)
      EXPECT_EQ(Ys.value(i), ttb_real(Rs.value(i)));

    TensorReader<ttb_real, host> reader_dn(dn_file);
    reader_dn.read();
    Tensor Y = reader_dn.getDenseTensor();
    for (ttb_indx i = 0; i < R.numel(); ++i)
      EXPECT_EQ(Y[i], ttb_real(R[i]));
  }
  std::remove(sp_file.c_str());
  std::remove(dn_file.c_str());

  // Distributed read of complex files (in parallel with MPI-IO when
  // MPI is enabled).  Rank 0 writes files shared by all ranks.
  {
    const std::string shared_sp = prefix + "shared_sparse.bin";
    const std::string shared_dn = prefix + "shared_dense.bin";
    if (DistContext::rank() == 0) {
      TensorWriter<ttb_real, host>(shared_sp).writeBinary(Xs);
      TensorWriter<ttb_real, host>(shared_dn).writeBinary(X);
    }
    DistContext::Barrier();

    const magnitude_t<ttb_real> xnorm = X.norm();
    const magnitude_t<ttb_real> tol = 10 * complex_test_tol<ttb_real>();
    AlgParams algParams;
    ptree tree;
    {
      DistTensorContext<ttb_real, exec_space> dtc;
      SptensorT<ttb_real, exec_space> Xd;
      TensorT<ttb_real, exec_space> Xdd;
      std::tie(Xd, Xdd) = dtc.distributeTensor(shared_sp, 0, false, tree,
                                               algParams);
      EXPECT_NEAR(dtc.globalNorm(Xd), xnorm, tol * xnorm);
      Sptensor Ys = dtc.template importToRoot<host>(Xd);
      if (DistContext::rank() == 0) {
        Tensor Y(Ys);
        for (ttb_indx i = 0; i < X.numel(); ++i)
          EXPECT_EQ(Y[i], X[i]);
      }
    }
    {
      DistTensorContext<ttb_real, exec_space> dtc;
      SptensorT<ttb_real, exec_space> Xd;
      TensorT<ttb_real, exec_space> Xdd;
      std::tie(Xd, Xdd) = dtc.distributeTensor(shared_dn, 0, false, tree,
                                               algParams);
      EXPECT_NEAR(dtc.globalNorm(Xdd), xnorm, tol * xnorm);
    }
    DistContext::Barrier();
    if (DistContext::rank() == 0) {
      std::remove(shared_sp.c_str());
      std::remove(shared_dn.c_str());
    }
  }
}

TYPED_TEST(TestComplexT, CpAls) {
  GENTEN_TEST_TYPES;
  using exec_space = typename TestFixture::exec_space;
  using mag_type = magnitude_t<ttb_real>;

  const ttb_indx nc = 2;
  const IndxArray dims = {6, 5, 4};
  std::mt19937 gen(4321);

  // Complex rank-2 data tensor
  Ktensor u_true(nc, 3, dims);
  fill_random(u_true, gen);
  Tensor X(u_true);
  TensorT<ttb_real, exec_space> X_dev = create_mirror_view(exec_space(), X);
  deep_copy(X_dev, X);
  Sptensor Xs(X);
  SptensorT<ttb_real, exec_space> Xs_dev = create_mirror_view(exec_space(), Xs);
  deep_copy(Xs_dev, Xs);

  // Random complex initial guess
  Ktensor u0(nc, 3, dims);
  fill_random(u0, gen);
  u0.setWeights(ttb_real(1.0));

  AlgParams algParams;
  algParams.rank = nc;
  algParams.maxiters = 1000;
  algParams.tol = 1e-12;
  algParams.printitn = 0;

  const mag_type fit_tol = std::is_same_v<mag_type, float> ? 1e-3 : 1e-6;
  const mag_type xnorm = X.norm();

  auto check = [&](const auto &x_dev, const char *name) {
    // Copy the initial guess (the mirror of u0 may be u0 itself)
    KtensorT<ttb_real, exec_space> u_dev =
        create_mirror_view(exec_space(), clone(u0));
    deep_copy(u_dev, u0);
    ttb_indx numIters = 0;
    mag_type resNorm = 0;
    PerfHistory history;
    std::stringstream out;
    cpals_core(x_dev, u_dev, algParams, numIters, resNorm, 0, history, out);

    std::stringstream msg;
    msg << "CP-ALS on a complex " << name << " finished after " << numIters
        << " iterations with relative residual " << resNorm / xnorm;
    INFO_MSG(msg.str().c_str());
    ASSERT_LE(resNorm / xnorm, fit_tol);

    // The computed model matches the data
    auto u = create_mirror_view(u_dev);
    deep_copy(u, u_dev);
    ASSERT_LE(relative_diff(u, u_true), 10 * fit_tol);
  };
  check(X_dev, "dense tensor");
  algParams.mttkrp_method = MTTKRP_Method::Atomic;
  check(Xs_dev, "sparse tensor");

  // Sparse tensor distributed over all of the MPI ranks
  DistTensorContext<ttb_real, exec_space> dtc;
  SptensorT<ttb_real, exec_space> Xd_dev = dtc.distributeTensor(Xs);
  const ProcessorMap *pmap = dtc.pmap_ptr().get();
  Xd_dev.setProcessorMap(pmap);
  KtensorT<ttb_real, exec_space> ud_dev = dtc.exportFromRoot(u0);
  ud_dev.setProcessorMap(pmap);
  ttb_indx numIters = 0;
  mag_type resNorm = 0;
  PerfHistory history;
  std::stringstream out;
  cpals_core(Xd_dev, ud_dev, algParams, numIters, resNorm, 0, history, out);
  Ktensor u = dtc.template importToRoot<DefaultHostExecutionSpace>(ud_dev);
  if (dtc.gridRank() == 0) {
    std::stringstream msg;
    msg << "CP-ALS on a complex sparse tensor distributed over "
        << dtc.nprocs() << " processors finished after " << numIters
        << " iterations";
    INFO_MSG(msg.str().c_str());
    ASSERT_LE(relative_diff(u, u_true), 10 * fit_tol);
  }
}

TYPED_TEST(TestComplexT, CpModelGradient) {
  GENTEN_TEST_TYPES;
  using exec_space = typename TestFixture::exec_space;
  using mag_type = magnitude_t<ttb_real>;
  using tensor_type = TensorT<ttb_real, exec_space>;
  using ktensor_type = KtensorT<ttb_real, exec_space>;

  const ttb_indx nc = 2;
  const IndxArray dims = {4, 3, 5};
  std::mt19937 gen(987);

  // Data tensor and a point M (with unit weights, as in CP-OPT)
  Ktensor u(nc, 3, dims), m(nc, 3, dims), v(nc, 3, dims);
  fill_random(u, gen);
  fill_random(m, gen);
  fill_random(v, gen);
  m.setWeights(ttb_real(1.0));
  v.setWeights(ttb_real(1.0));
  Tensor X(u);
  tensor_type X_dev = create_mirror_view(exec_space(), X);
  deep_copy(X_dev, X);
  auto copy_to_dev = [](const Ktensor &k) {
    ktensor_type k_dev = create_mirror_view(exec_space(), clone(k));
    deep_copy(k_dev, k);
    return k_dev;
  };
  ktensor_type M_dev = copy_to_dev(m);

  AlgParams algParams;
  algParams.hess_vec_method = Hess_Vec_Method::FiniteDifference;
  CP_Model<tensor_type> model(X_dev, M_dev, algParams);

  // Gradient G at M
  ktensor_type G_dev = copy_to_dev(m);
  model.update(M_dev);
  const mag_type f0 = model.value(M_dev);
  model.gradient(G_dev, M_dev);
  auto G = create_mirror_view(G_dev);
  deep_copy(G, G_dev);

  // The value and gradient computed together match
  ktensor_type G2_dev = copy_to_dev(m);
  const mag_type f2 = model.value_and_gradient(G2_dev, M_dev);
  ASSERT_TRUE(complex_near(ttb_real(f2), ttb_real(f0), f0));
  auto G2 = create_mirror_view(G2_dev);
  deep_copy(G2, G2_dev);
  for (ttb_indx n = 0; n < 3; ++n)
    for (ttb_indx i = 0; i < dims[n]; ++i)
      for (ttb_indx r = 0; r < nc; ++r)
        ASSERT_TRUE(complex_near(G2[n](i, r), G[n](i, r),
                                 ScalarTraits<ttb_real>::abs(G[n](i, r))));

  // The directional derivative of f along V is Re<G,V>
  mag_type dir_deriv = 0, scale = 0;
  for (ttb_indx n = 0; n < 3; ++n)
    for (ttb_indx i = 0; i < dims[n]; ++i)
      for (ttb_indx r = 0; r < nc; ++r) {
        dir_deriv += real(conj(G[n](i, r)) * v[n](i, r));
        scale += ScalarTraits<ttb_real>::abs(G[n](i, r) * v[n](i, r));
      }

  // Central difference (exact up to rounding for this quartic objective
  // other than the O(h^2) error)
  const mag_type h = std::is_same_v<mag_type, float> ? 1e-2 : 1e-4;
  auto f_at = [&](const mag_type t) {
    Ktensor mt = clone(m); // copies the shape only
    deep_copy(mt, m);
    for (ttb_indx n = 0; n < 3; ++n)
      mt[n].update(ttb_real(t), v[n], ttb_real(1.0));
    ktensor_type Mt_dev = copy_to_dev(mt);
    model.update(Mt_dev);
    return model.value(Mt_dev);
  };
  const mag_type fd = (f_at(h) - f_at(-h)) / (2 * h);
  INFO_MSG("Gradient of the complex CP objective matches finite differences");
  const mag_type fd_tol = std::is_same_v<mag_type, float> ? 1e-2 : 1e-6;
  ASSERT_LE(std::abs(fd - dir_deriv), fd_tol * (scale + std::abs(f0)));

  // The finite-difference Hessian-vector product is consistent with the
  // gradient:  H*V ~= (G(M+hV)-G(M))/h
  model.update(M_dev);
  ktensor_type V_dev = copy_to_dev(v);
  ktensor_type HV_dev = copy_to_dev(m);
  model.hess_vec(HV_dev, M_dev, V_dev);
  auto HV = create_mirror_view(HV_dev);
  deep_copy(HV, HV_dev);
  // Re<V,H*V> is the second directional derivative of f along V
  mag_type vhv = 0;
  for (ttb_indx n = 0; n < 3; ++n)
    for (ttb_indx i = 0; i < dims[n]; ++i)
      for (ttb_indx r = 0; r < nc; ++r)
        vhv += real(conj(v[n](i, r)) * HV[n](i, r));
  const mag_type fdd = (f_at(h) - 2 * f0 + f_at(-h)) / (h * h);
  INFO_MSG("Hessian-vector product of the complex CP objective is consistent");
  ASSERT_LE(std::abs(fdd - vhv), 1e-2 * std::abs(fdd) + fd_tol);
}

#ifdef HAVE_ROL
TYPED_TEST(TestComplexT, CpOptRol) {
  GENTEN_TEST_TYPES;
  using exec_space = typename TestFixture::exec_space;
  using mag_type = magnitude_t<ttb_real>;

  const ttb_indx nc = 2;
  const IndxArray dims = {6, 5, 4};
  std::mt19937 gen(2468);

  // Complex rank-2 data tensor
  Ktensor u_true(nc, 3, dims);
  fill_random(u_true, gen);
  Tensor X(u_true);
  TensorT<ttb_real, exec_space> X_dev = create_mirror_view(exec_space(), X);
  deep_copy(X_dev, X);
  Sptensor Xs(X);
  SptensorT<ttb_real, exec_space> Xs_dev = create_mirror_view(exec_space(), Xs);
  deep_copy(Xs_dev, Xs);

  // Random complex initial guess
  Ktensor u0(nc, 3, dims);
  fill_random(u0, gen);

  AlgParams algParams;
  algParams.rank = nc;
  algParams.maxiters = 1000;
  algParams.gtol = std::is_same_v<mag_type, float> ? 1e-5 : 1e-12;
  algParams.ftol = std::is_same_v<mag_type, float> ? 1e-7 : 1e-14;
  algParams.printitn = 0;

  const mag_type fit_tol = std::is_same_v<mag_type, float> ? 1e-2 : 1e-5;

  auto check = [&](const auto &x_dev, const char *name) {
    KtensorT<ttb_real, exec_space> u_dev =
        create_mirror_view(exec_space(), clone(u0));
    deep_copy(u_dev, u0);
    PerfHistory history;
    std::stringstream out;
    cp_opt_rol(x_dev, u_dev, algParams, history, out);
    auto u = create_mirror_view(u_dev);
    deep_copy(u, u_dev);
    const mag_type diff = relative_diff(u, u_true);
    std::stringstream msg;
    msg << "CP-OPT (ROL) on a complex " << name << " finished after "
        << history.size() << " iterations with relative error " << diff;
    INFO_MSG(msg.str().c_str());
    ASSERT_LE(diff, fit_tol);
  };
  check(X_dev, "dense tensor");
  algParams.mttkrp_method = MTTKRP_Method::Atomic;
  check(Xs_dev, "sparse tensor");

  // Sparse tensor distributed over all of the MPI ranks
  {
    DistTensorContext<ttb_real, exec_space> dtc;
    SptensorT<ttb_real, exec_space> Xd_dev = dtc.distributeTensor(Xs);
    const ProcessorMap *pmap = dtc.pmap_ptr().get();
    Xd_dev.setProcessorMap(pmap);
    KtensorT<ttb_real, exec_space> ud_dev = dtc.exportFromRoot(u0);
    ud_dev.setProcessorMap(pmap);
    PerfHistory history;
    std::stringstream out;
    cp_opt_rol(Xd_dev, ud_dev, algParams, history, out);
    Ktensor u = dtc.template importToRoot<DefaultHostExecutionSpace>(ud_dev);
    if (dtc.gridRank() == 0) {
      std::stringstream msg;
      msg << "CP-OPT (ROL) on a complex sparse tensor distributed over "
          << dtc.nprocs() << " processors finished after " << history.size()
          << " iterations";
      INFO_MSG(msg.str().c_str());
      ASSERT_LE(relative_diff(u, u_true), fit_tol);
    }
  }

  // Bound constraints are not supported for complex types
  algParams.lower = 0.0;
  KtensorT<ttb_real, exec_space> u_dev =
      create_mirror_view(exec_space(), clone(u0));
  deep_copy(u_dev, u0);
  PerfHistory history;
  std::stringstream out;
  ASSERT_ANY_THROW(cp_opt_rol(X_dev, u_dev, algParams, history, out));
}
#endif

} // namespace UnitTests
} // namespace Genten

#endif
