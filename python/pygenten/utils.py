"""
Various utility functions for using GenTen.
"""

import pygenten._pygenten as gt
import json
import numpy

def scalar_type_of_dtype(dtype):
    """
    Return the GenTen scalar type name ("float", "double", "complex_float" or
    "complex_double") corresponding to the given numpy dtype, or the default
    scalar type for any other dtype.
    """
    names = { numpy.dtype(numpy.float32): "float",
              numpy.dtype(numpy.float64): "double",
              numpy.dtype(numpy.complex64): "complex_float",
              numpy.dtype(numpy.complex128): "complex_double" }
    return names.get(numpy.dtype(dtype), gt.default_scalar_type)

def get_class(base, scalar_type="default"):
    """
    Return the pygenten class for the given base name ("Tensor", "Sptensor",
    "Ktensor" or "DistTensorContext") and scalar type.

    Classes for the default scalar type use the base name (e.g., Tensor), and
    classes for other scalar types append the scalar type name (e.g.,
    Tensor_float or Tensor_complex_double).  Only the scalar types GenTen was
    configured with (pygenten.scalar_types) are available.
    """
    if scalar_type == "default":
        scalar_type = gt.default_scalar_type
    if scalar_type not in gt.scalar_types:
        raise RuntimeError("Scalar type " + str(scalar_type) + " is not supported by this build of GenTen (supported types are " + str(gt.scalar_types) + ")")
    if scalar_type == gt.default_scalar_type:
        return getattr(gt, base)
    return getattr(gt, base + "_" + scalar_type)

def make_algparams(args):
    """
    Utility function for converting a dict to a pygenten.AlgParms.
    """
    a = gt.AlgParams()
    rem = {}
    for key,value in args.items():
        if key == "goal":
            a.set_py_goal(value)
        elif key == "proc_grid":
            a.set_proc_grid(value)
        elif key == "dict":
            json_params = json.dumps(value)
            a.parse_json(json_params)
        elif key == "json":
             with open(value,'r') as f:
                 json_params = json.load(f)
                 json_params = json.dumps(json_params)
                 a.parse_json(json_params)
        elif hasattr(a, key):
            setattr(a, key, value)
        else:
            rem[key] = value

        # parse remaining arguments using command-line parser
        arg_list = []
        for key,value in rem.items():
            arg_list.append(key)
            arg_list.append(str(value))
        a.parse(arg_list)
    return a

def read_and_distribute_tensor(filename, file_type=None, format=None, shape=None, nnz=None, value_bits=None, sub_bits=None, index_base=0, compressed=False, scalar_type="default", **kwargs):
    """
    Read a tensor from a file and distribute it in parallel.

    Parameters:
      * filename (str):  name of file to read
      * file_type (str): type of file (test or binary)
      * format (str): tensor format (sparse or dense)
      * shape (tuple): shape of tensor for reading binary files without headers
      * nnz (int): number of tensor nonzeros for reading binary files without
        headers
      * value_bits (int): number of bits used to store tensor values for reading
        binary files without headers
      * sub_bits (int): number of bits used to store tensor nonzero coordinates
        for reading sparse, binary files without headers
      * index_base (int): starting index for nonzero coordinates in the file
      * comopressed (bool): whether the file is compressed or not
      * scalar_type (str): scalar type of the returned tensor ("default",
        "float", "double", "complex_float" or "complex_double").  Complex
        files must be read with a complex scalar type.
      * kwards: keyword arguments for additional parameters needed when reading
        the file.

    Returns the dense/sparse tensor and the distributed tensor context.
    """
    a = make_algparams(kwargs)
    d = dict()
    if format is not None:
        d["format"] = format
    if file_type is not None:
        d["file-type"] = file_type
    if shape is not None:
        d["dims"] = list(shape)
    if nnz is not None:
        d["nnz"] = nnz
    if value_bits is not None:
        d["value-bits"] = value_bits
    if sub_bits is not None:
        d["sub-bits"] = sub_bits
    j = json.dumps(d)
    dtc = get_class("DistTensorContext", scalar_type)()
    Xs,Xd = dtc.distributeTensor(filename, index_base, compressed, j, a)
    if Xs.nnz > 0:
        return Xs,dtc
    return Xd,dtc

def distribute_tensor(X, global_blocking=numpy.empty(0), parallel_map=numpy.empty(0), **kwargs):
    """
    Distribute the given tensor in parallel and return the result.

    Also returns the distributed tensor context.
    """
    a = make_algparams(kwargs)
    dtc = get_class("DistTensorContext", X.scalar_type)()
    XX = dtc.distributeTensor(X, a, global_blocking, parallel_map)
    return XX,dtc
