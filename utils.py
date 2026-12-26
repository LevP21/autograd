from typing import Tuple

import numpy as np

from tensor import Tensor

def unbroadcast(
    t: Tensor,
    shape: int | Tuple[int, ...]
):
    """
    Squeezes the shape of the input tensor to the specific shape

    Args:
        t (Tensor): The input tensor
        shape (int or Tuple[int, ...]): The shape to squeeze the input tensor to

    Returns:
        Tensor: Tensor with the squeezed value
    """

    if t.shape == ():
        t = np.full(shape, t)

    while len(t.shape) > len(shape):
        t = t.sum(axis=0)

    for i, dim in enumerate(shape):
        if dim == 1 and t.shape[i] != 1:
            t = t.sum(axis=i, keepdims=True)

    return t


def element_counts_along_axis(
    array: np.ndarray,
    axis: int
) -> np.ndarray:
    """
    Counts every element of the array along the particular axis
    
    Args:
        array (np.ndarray): Input array
        axis (int): Axis along which to count elements

    Returns:
        np.ndarray: Array with the shape of the input array with every element set as count of a value with the same index in the input array
    """

    moved = np.moveaxis(array, axis, -1)

    result = np.empty(moved.shape, dtype=np.intp)

    for idx in np.ndindex(moved.shape[:-1]):
        row = moved[idx]
        _, inverse, counts = np.unique(
            row, return_inverse=True, return_counts=True
        )
        result[idx] = counts[inverse]

    return np.moveaxis(result, -1, axis)


def has_duplicates_along_axis(
    array: np.ndarray,
    axis: int
) -> bool:
    """
    Checks if there're duplicate elements in the input array along the particular axis

    Args:
        array (np.ndarray): Input array
        axis (int): Axis along which to search for duplicates

    Returns:
        bool: If there're any duplicates along the axis
    """

    array = np.moveaxis(np.asarray(array), axis, -1)
    array = np.sort(array, axis=-1)

    return np.any(np.diff(array, axis=-1) == 0)


def compute_full_indices(
    shape: int | Tuple[int, ...],
    dim: int,
    indices: np.ndarray
) -> np.ndarray:
    """
    Computes full array-size indices after agrmax or agrmin functions with reduction along dimension

    Args:
        shape (int or Tuple[int, ...]): Initial array shape
        dim (int): Dimension along which reduction was performed
        indices (np.ndarray): Indices received after argmax or argmin functions
    
    Returns:
        np.ndarray: Full array-size indices which can be used for getting a value from the array
    """

    dim %= len(shape)
    tensor_indices = np.indices(shape, sparse=True)

    full_indices = tuple((*tensor_indices[:dim], indices, *tensor_indices[dim+1:]))

    return full_indices


def restore_keepdims(
    array: np.ndarray,
    original_ndim: int,
    dim: int | Tuple[int, ...] | None
) -> np.ndarray:
    """
    Restores original dimension number before a reduction function with keepdim=False

    Args:
        array (np.ndarray): Input array
        original_ndim (int): Initial number of dimensions before reduction
        dim (int or Tuple[int, ...], optional): Dimensions along which reduction was performed

    Returns:
        np.ndarray: Array with initial number of dimensions
    """

    if array.ndim == original_ndim or dim is None:
        return array

    return np.expand_dims(array, axis=dim)