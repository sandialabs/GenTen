import pygenten as gt
import numpy as np
import pytest

try:
    import pyttb as ttb
    have_ttb = True
except:
    have_ttb = False

have_float = "float" in gt.scalar_types
have_complex = "complex_double" in gt.scalar_types
have_complex_float = "complex_float" in gt.scalar_types

def test_get_class():
    assert gt.get_class("Tensor") is gt.Tensor
    assert gt.get_class("Tensor", gt.default_scalar_type) is gt.Tensor
    assert gt.Tensor.scalar_type == gt.default_scalar_type
    for s in gt.scalar_types:
        for base in ["Tensor", "Sptensor", "Ktensor", "DistTensorContext"]:
            assert gt.get_class(base, s).scalar_type == s
    with pytest.raises(RuntimeError):
        gt.get_class("Tensor", "not_a_type")

@pytest.mark.skipif(not have_float, reason="float scalar type not enabled")
def test_cpals_dense_float():
    x = gt.import_tensor("data/aminoacid_data_dense.txt", scalar_type="float")
    assert isinstance(x, gt.Tensor_float)
    assert x.data.dtype == np.float32

    u,u0,perf = gt.cp_als(x, rank=16, maxiters=20, tol=1e-4, seed=12345)
    e = perf.lastEntry()

    assert isinstance(u, gt.Ktensor_float)
    assert u.weights.dtype == np.float32
    assert pytest.approx(0.98, abs=0.1) == e.fit

    del u, u0, x

@pytest.mark.skipif(not have_float, reason="float scalar type not enabled")
def test_cpals_sparse_float():
    x = gt.import_sptensor("data/aminoacid_data.txt", scalar_type="float")
    assert isinstance(x, gt.Sptensor_float)
    assert x.vals.dtype == np.float32

    u,u0,perf = gt.cp_als(x, rank=16, maxiters=20, tol=1e-4, seed=12345)
    e = perf.lastEntry()

    assert isinstance(u, gt.Ktensor_float)
    assert pytest.approx(0.98, abs=0.1) == e.fit

    del u, u0, x

@pytest.mark.skipif(not have_float, reason="float scalar type not enabled")
def test_float_numpy():
    a = np.asfortranarray(np.random.rand(3,4,5).astype(np.float32))
    x = gt.Tensor_float(a, copy=False)
    assert x.is_values_view
    x.data[1,2,3] = 7.0
    assert a[1,2,3] == 7.0

    # A double array is not a float tensor
    with pytest.raises(RuntimeError):
        gt.Tensor_float(np.random.rand(3,4,5))

    del x

@pytest.mark.skipif(not have_complex, reason="complex_double scalar type not enabled")
def test_complex_numpy():
    rng = np.random.default_rng(1)
    a = rng.random((3,4,5)) + 1j*rng.random((3,4,5))

    # Dense tensors alias or copy complex numpy arrays
    x = gt.Tensor_complex_double(a, copy=False)
    assert x.is_values_view
    assert x.data.dtype == np.complex128
    assert np.array_equal(x.data, a)
    x.data[0,1,2] = 3-4j
    assert a[0,1,2] == 3-4j
    y = gt.Tensor_complex_double(a, copy=True)
    assert not y.is_values_view
    assert np.array_equal(y.data, a)

    # Sparse tensors
    subs = np.array([[0,0,0],[1,2,3],[2,3,4]], dtype=np.int64)
    vals = np.array([1+2j, -3j, 4.0], dtype=np.complex128)
    s = gt.Sptensor_complex_double((3,4,5), subs, vals)
    assert np.array_equal(s.vals, vals)
    assert np.array_equal(gt.Tensor_complex_double(s).data[1,2,3], -3j)

    # Ktensors
    w = np.array([1.0+1j, 2.0])
    f = [rng.random((n,2)) + 1j*rng.random((n,2)) for n in (3,4,5)]
    u = gt.Ktensor_complex_double(w, f)
    assert np.array_equal(u.weights, w)
    for i in range(3):
        assert np.array_equal(u[i], f[i])
    full = np.einsum('r,ir,jr,kr->ijk', w, f[0], f[1], f[2])
    assert np.allclose(u.full().data, full)

    # Complex arrays are not real tensors
    with pytest.raises(RuntimeError):
        gt.Tensor(a)

    del x, y, s, u

@pytest.mark.skipif(not have_complex, reason="complex_double scalar type not enabled")
def test_complex_unaligned():
    # complex numpy arrays are only aligned to their component type, so a
    # view of one may not be usable directly and is copied instead
    buf = np.zeros(2*3*4*5+1, dtype=np.float64)
    a = buf[1:].view(np.complex128).reshape((3,4,5))
    a[...] = np.arange(60).reshape((3,4,5)) * (1+2j)
    x = gt.Tensor_complex_double(a, copy=False)
    assert np.array_equal(x.data, a)
    del x

@pytest.mark.skipif(not have_complex, reason="complex_double scalar type not enabled")
@pytest.mark.parametrize("sparse", [False, True])
def test_cpals_complex(sparse):
    if sparse:
        x = gt.import_sptensor("data/complex_data.txt", scalar_type="complex_double")
        assert isinstance(x, gt.Sptensor_complex_double)
        assert x.vals.dtype == np.complex128
    else:
        x = gt.import_tensor("data/complex_data_dense.txt", scalar_type="complex_double")
        assert isinstance(x, gt.Tensor_complex_double)
        assert x.data.dtype == np.complex128

    u,u0,perf = gt.cp_als(x, rank=3, maxiters=500, tol=1e-10, seed=8, prng=False)
    e = perf.lastEntry()

    assert isinstance(u, gt.Ktensor_complex_double)
    assert u.weights.dtype == np.complex128
    assert pytest.approx(1.0, abs=1e-3) == e.fit

    del u, u0, x

@pytest.mark.skipif(not have_complex, reason="complex_double scalar type not enabled")
def test_complex_file_requires_complex_type():
    with pytest.raises(RuntimeError):
        gt.import_tensor("data/complex_data_dense.txt")

@pytest.mark.skipif(not have_complex_float, reason="complex_float scalar type not enabled")
def test_cpals_complex_float():
    x = gt.import_tensor("data/complex_data_dense.txt", scalar_type="complex_float")
    assert isinstance(x, gt.Tensor_complex_float)
    assert x.data.dtype == np.complex64

    u,u0,perf = gt.cp_als(x, rank=3, maxiters=500, tol=1e-6, seed=8, prng=False)
    e = perf.lastEntry()

    assert isinstance(u, gt.Ktensor_complex_float)
    assert pytest.approx(1.0, abs=1e-2) == e.fit

    del u, u0, x

if have_ttb:
    @pytest.mark.skipif(not have_float, reason="float scalar type not enabled")
    def test_cpals_float_ttb():
        x = ttb.import_data("data/aminoacid_data_dense.txt")
        x = ttb.tensor(x.data.astype(np.float32))

        # A float32 pyttb tensor is decomposed in single precision, and the
        # solution is returned as a (float64) pyttb.ktensor
        u,u0,perf = gt.cp_als(x, rank=16, maxiters=20, tol=1e-4, seed=12345)
        e = perf.lastEntry()

        assert isinstance(u, ttb.ktensor)
        assert pytest.approx(0.98, abs=0.1) == e.fit

        del u, u0, x

    @pytest.mark.skipif(not have_complex, reason="complex_double scalar type not enabled")
    def test_cpals_complex_ttb():
        rng = np.random.default_rng(3)
        f = [rng.random((n,2)) + 1j*rng.random((n,2)) for n in (4,5,6)]
        a = np.einsum('ir,jr,kr->ijk', f[0], f[1], f[2])
        x = ttb.tensor(a)

        # pyttb.ktensor does not support complex values, so complex pyttb
        # tensors are rejected...
        with pytest.raises(RuntimeError):
            gt.cp_als(x, rank=2)

        # ...but can be converted to pygenten tensors explicitly
        x_gt = gt.make_gt_tensor(x, copy=False)
        assert isinstance(x_gt, gt.Tensor_complex_double)
        u,u0,perf = gt.cp_als(x_gt, rank=2, maxiters=500, tol=1e-10, seed=8, prng=False)
        e = perf.lastEntry()

        assert isinstance(u, gt.Ktensor_complex_double)
        assert pytest.approx(1.0, abs=1e-3) == e.fit

        del u, u0, x_gt, x
