# This code is massively adopted from pandas' ArrowExtensionArray. Pandas license is required for this code:
#
# BSD 3-Clause License
#
# Copyright (c) 2008-2011, AQR Capital Management, LLC, Lambda Foundry, Inc. and PyData Development Team
# All rights reserved.
#
# Copyright (c) 2011-2024, Open source contributors.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# * Redistributions of source code must retain the above copyright notice, this
#   list of conditions and the following disclaimer.
#
# * Redistributions in binary form must reproduce the above copyright notice,
#   this list of conditions and the following disclaimer in the documentation
#   and/or other materials provided with the distribution.
#
# * Neither the name of the copyright holder nor the names of its
#   contributors may be used to endorse or promote products derived from
#   this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

# typing.Self and "|" union syntax don't exist in Python 3.9
from __future__ import annotations

from collections.abc import Generator, Iterable, Iterator, Sequence
from typing import Any, Callable, cast

import numpy as np
import pandas as pd
import pyarrow as pa
from numpy.typing import ArrayLike
from pandas import Index
from pandas._typing import InterpolateOptions, Self
from pandas.api.extensions import no_default
from pandas.core.arrays import ArrowExtensionArray, ExtensionArray
from pandas.core.indexers import check_array_indexer, unpack_tuple_and_ellipses, validate_indices

from nested_pandas.series.dtype import NestedDtype
from nested_pandas.series.utils import enumerate_chunks, is_pa_type_a_list

__all__ = ["NestedExtensionArray"]


def to_pyarrow_dtype(dtype: NestedDtype | pd.ArrowDtype | pa.DataType | None) -> pa.DataType | None:
    """Convert the dtype to pyarrow.DataType"""
    if isinstance(dtype, NestedDtype):
        return dtype.pyarrow_dtype
    if isinstance(dtype, pd.ArrowDtype):
        return dtype.pyarrow_dtype
    if isinstance(dtype, pa.DataType):
        return dtype
    return None


def replace_with_mask(array: pa.ChunkedArray, mask: pa.BooleanArray, value: pa.Array) -> pa.ChunkedArray:
    """Replace the elements of the array with the value where the mask is True"""
    # TODO: performance optimization
    # https://github.com/lincc-frameworks/nested-pandas/issues/52

    # If mask is [False, True, False, True], mask_cumsum will be [0, 1, 1, 2]
    # So we put value items to the right positions in broadcast_value, while duplicate some other items for
    # the positions where mask is False.
    mask_cumsum = pa.compute.cumulative_sum(mask.cast(pa.int32()))
    value_index = pa.compute.subtract(mask_cumsum, 1)
    value_index = pa.compute.if_else(pa.compute.less(value_index, 0), 0, value_index)

    broadcast_value = value.take(value_index)
    return pa.compute.if_else(mask, broadcast_value, array)


def convert_df_to_pa_scalar(df: pd.DataFrame, *, pa_type: pa.DataType | None) -> pa.Scalar:
    d = {column: series.values for column, series in df.to_dict("series").items()}
    return pa.scalar(d, type=pa_type, from_pandas=True)


class NestedExtensionArray(ExtensionArray):
    """Pandas extension array for nested dataframes

    Parameters
    ----------
    values : pyarrow.Array or pyarrow.ChunkedArray
        The array to be wrapped, must be a struct array with all fields being list
        arrays of the same lengths.

    validate : bool, default True
        Whether to validate the input array.

    Raises
    ------
    ValueError
        If the input array is not a struct array or if any of the fields is not
        a list array or if the list arrays have different lengths.
    """

    _chunked_array: pa.ChunkedArray
    _dtype: NestedDtype

    def __init__(self, values: (pa.Array | pa.ChunkedArray), *, validate: bool = True) -> None:
        if isinstance(values, pa.Array):
            values = pa.chunked_array([values])
        elif not isinstance(values, pa.ChunkedArray):
            raise TypeError("values must be a pyarrow.Array or pyarrow.ChunkedArray")
        
        self._chunked_array = values
        self._dtype = NestedDtype(self._chunked_array.type)
        
        if validate:
            self._validate(self._chunked_array)

    @classmethod
    def _from_sequence(cls, scalars, *, dtype=None, copy: bool = False) -> Self:
        pa_type = to_pyarrow_dtype(dtype)
        if pa_type is None and dtype is not None:
            raise TypeError(f"Unsupported dtype: {dtype}")
        
        if not scalars:
            return cls(pa.array([], type=pa_type))
        
        try:
            array = pa.array(scalars, type=pa_type, from_pandas=True)
        except (pa.ArrowInvalid, pa.ArrowTypeError) as e:
            raise ValueError(f"Could not convert sequence to pyarrow array: {e}") from e
            
        return cls(array)

    @classmethod
    def _from_sequence_of_strings(cls, strings, *, dtype=None, copy: bool = False) -> Self:
        raise NotImplementedError("String conversion not supported for NestedExtensionArray")

    @classmethod
    def _from_factorized(cls, values, original):
        return cls._from_sequence(values)

    def __getitem__(self, item):
        if isinstance(item, (int, np.integer)):
            if item < 0:
                item += len(self)
            if item < 0 or item >= len(self):
                raise IndexError(f"Index {item} is out of bounds")
            
            scalar = self._chunked_array[item]
            if scalar is None or scalar is pa.NA:
                return pd.NA
            return self._convert_struct_scalar_to_df(scalar, copy=False)
        
        item = check_array_indexer(self, item)
        if isinstance(item, (np.ndarray, list)):
            return type(self)(self._chunked_array.take(item))
        
        return type(self)(self._chunked_array[item])

    def __setitem__(self, key, value) -> None:
        key = check_array_indexer(self, key)
        
        if isinstance(value, (pd.DataFrame, dict)) or value is None or value is pd.NA:
            value = [value]
        
        if isinstance(key, (int, np.integer)):
            if key < 0:
                key += len(self)
            if key < 0 or key >= len(self):
                raise IndexError(f"Index {key} is out of bounds")
            
            if len(value) != 1:
                raise ValueError("Length of 'value' must be 1 for scalar index")
            
            key = [key]
        
        if isinstance(key, (list, np.ndarray)):
            if len(value) != len(key):
                raise ValueError("Length of 'value' does not match length of 'key'")
            
            value_array = pa.array(value, type=self._pyarrow_dtype, from_pandas=True)
            mask = np.zeros(len(self), dtype=bool)
            mask[key] = True
            mask = pa.array(mask)
            
            self._chunked_array = replace_with_mask(self._chunked_array, mask, value_array)
            return
        
        raise TypeError(f"Invalid indexer type: {type(key)}")

    def __len__(self) -> int:
        return len(self._chunked_array)

    def __iter__(self) -> Iterator[pd.DataFrame]:
        for i in range(len(self)):
            yield self[i]

    def __eq__(self, other):
        if isinstance(other, (pd.NA, type(None))):
            return np.array([False] * len(self))
        
        if not isinstance(other, type(self)):
            return np.array([False] * len(self))
        
        return np.array([left.equals(right) for left, right in zip(self, other)])

    def to_numpy(self, dtype: None = None, copy: bool = False, na_value: Any = no_default) -> np.ndarray:
        if na_value is no_default:
            na_value = None
        
        result = np.empty(len(self), dtype=object)
        for i in range(len(self)):
            val = self[i]
            if val is pd.NA:
                result[i] = na_value
            else:
                result[i] = val
        
        return result

    @property
    def dtype(self) -> NestedDtype:
        return self._dtype

    @property
    def nbytes(self) -> int:
        return self._chunked_array.nbytes

    def isna(self) -> np.ndarray:
        return np.array([x is None or x is pa.NA for x in self._chunked_array])

    @property
    def _hasna(self) -> bool:
        return any(self.isna())

    def interpolate(self, *, method: InterpolateOptions, axis: int, index: Index, limit, limit_direction, limit_area, copy: bool, **kwargs) -> Self:
        raise NotImplementedError("Interpolation not supported for NestedExtensionArray")

    def take(self, indices, *, allow_fill: bool = False, fill_value: Any = None) -> Self:
        indices = np.asarray(indices, dtype=np.intp)
        
        if allow_fill:
            if fill_value is None:
                fill_value = pd.NA
            
            mask = indices == -1
            if mask.any():
                indices[mask] = 0
                result = self._chunked_array.take(indices)
                result = replace_with_mask(result, pa.array(mask), pa.array([fill_value]))
                return type(self)(result)
        
        return type(self)(self._chunked_array.take(indices))

    def copy(self) -> Self:
        return type(self)(self._chunked_array)

    def _formatter(self, boxed: bool = False) -> Callable[[Any], str | None]:
        if boxed:
            return lambda x: str(x) if x is not None and x is not pd.NA else "NA"
        return repr

    @classmethod
    def _concat_same_type(cls, to_concat: Sequence[Self]) -> Self:
        chunks = []
        for arr in to_concat:
            if not isinstance(arr, cls):
                raise TypeError("All arrays must be NestedExtensionArray")
            chunks.extend(arr._chunked_array.chunks)
        
        return cls(pa.chunked_array(chunks))

    def equals(self, other) -> bool:
        if not isinstance(other, type(self)):
            return False
        return self._chunked_array.equals(other._chunked_array)

    def dropna(self) -> Self:
        mask = ~self.isna()
        return type(self)(self._chunked_array.filter(pa.array(mask)))

    def __arrow_array__(self, type=None):
        return self._chunked_array

    def __array__(self, dtype=None):
        return self.to_numpy()

    def __getstate__(self):
        return {"chunked_array": self._chunked_array}

    def __setstate__(self, state):
        self._chunked_array = state["chunked_array"]
        self._dtype = NestedDtype(self._chunked_array.type)

    @classmethod
    def _box_pa_scalar(cls, value, *, pa_type: (pa.DataType | None)) -> pa.Scalar:
        if value is None or value is pd.NA:
            return pa.scalar(None, type=pa_type)
        
        if isinstance(value, pd.DataFrame):
            return convert_df_to_pa_scalar(value, pa_type=pa_type)
        
        return pa.scalar(value, type=pa_type, from_pandas=True)

    @classmethod
    def _box_pa_array(cls, value, *, pa_type: (pa.DataType | None)) -> (pa.Array | pa.ChunkedArray):
        if isinstance(value, (pa.Array, pa.ChunkedArray)):
            return value
        
        if isinstance(value, (list, np.ndarray)):
            return pa.array(value, type=pa_type, from_pandas=True)
        
        raise TypeError(f"Cannot convert {type(value)} to pyarrow array")

    @classmethod
    def _convert_struct_scalar_to_df(cls, value: pa.StructScalar, *, copy: bool, na_value: Any = None) -> Any:
        if value is None or value is pa.NA:
            return pd.NA if na_value is None else na_value
        
        data = {}
        for field in value.type:
            field_value = value[field.name]
            if field_value is None or field_value is pa.NA:
                data[field.name] = np.array([], dtype=object)
            else:
                data[field.name] = np.array(field_value)
        
        return pd.DataFrame(data)

    @classmethod
    def from_sequence(cls, scalars, *, dtype: (NestedDtype | pd.ArrowDtype | pa.DataType) = None) -> Self:
        return cls._from_sequence(scalars, dtype=dtype)

    @property
    def _pyarrow_dtype(self) -> pa.DataType:
        return self._chunked_array.type

    @property
    def chunked_array(self) -> pa.ChunkedArray:
        return self._chunked_array

    @staticmethod
    def _validate(array: pa.ChunkedArray) -> None:
        if not pa.types.is_struct(array.type):
            raise ValueError("Input array must be a struct array")
        
        if len(array.type) == 0:
            raise ValueError("Input struct array must have at least one field")
        
        first_field_type = array.type[0].type
        if not is_pa_type_a_list(first_field_type):
            raise ValueError("All fields must be list arrays")
        
        first_field_lengths = None
        
        for chunk in array.chunks:
            for field in array.type:
                if not is_pa_type_a_list(field.type):
                    raise ValueError(f"Field {field.name} is not a list array")
                
                field_values = chunk.field(field.name)
                if first_field_lengths is None:
                    first_field_lengths = [len(list_scalar) for list_scalar in field_values]
                else:
                    current_lengths = [len(list_scalar) for list_scalar in field_values]
                    if current_lengths != first_field_lengths:
                        raise ValueError("All list arrays must have the same lengths")

    @classmethod
    def from_arrow_ext_array(cls, array: ArrowExtensionArray) -> Self:
        return cls(array._data)

    def to_arrow_ext_array(self) -> ArrowExtensionArray:
        return ArrowExtensionArray(self._chunked_array)

    def _replace_chunked_array(self, pa_array: pa.ChunkedArray, *, validate: bool) -> None:
        if validate:
            self._validate(pa_array)
        self._chunked_array = pa_array
        self._dtype = NestedDtype(pa_array.type)

    @property
    def list_offsets(self) -> pa.Array:
        first_field = self._chunked_array.type[0].name
        first_list = self._chunked_array.field(first_field)
        return first_list.offsets

    @property
    def field_names(self) -> list[str]:
        return [field.name for field in self._chunked_array.type]

    @property
    def flat_length(self) -> int:
        if len(self) == 0:
            return 0
        first_item = self[0]
        if first_item is pd.NA:
            return 0
        return len(first_item)

    @property
    def num_chunks(self) -> int:
        return self._chunked_array.num_chunks

    def get_list_index(self) -> np.ndarray:
        offsets = self.list_offsets
        lengths = np.diff(offsets)
        return np.repeat(np.arange(len(self)), lengths)

    def iter_field_lists(self, field: str) -> Generator[np.ndarray, None, None]:
        if field not in self.field_names:
            raise KeyError(f"Field {field} not found")
        
        for chunk in self._chunked_array.chunks:
            field_values = chunk.field(field)
            for list_scalar in field_values:
                if list_scalar is None or list_scalar is pa.NA:
                    yield np.array([], dtype=object)
                else:
                    yield np.array(list_scalar)

    def view_fields(self, fields: (str | list[str])) -> Self:
        if isinstance(fields, str):
            fields = [fields]
        
        if not all(field in self.field_names for field in fields):
            missing = set(fields) - set(self.field_names)
            raise KeyError(f"Fields not found: {missing}")
        
        if not fields:
            raise ValueError("At least one field must be selected")
        
        new_array = self._chunked_array
        for field in self.field_names:
            if field not in fields:
                new_array = new_array.drop([field])
        
        return type(self)(new_array, validate=False)

    def set_flat_field(self, field: str, value: ArrayLike, *, keep_dtype: bool = False) -> None:
        if field not in self.field_names:
            raise KeyError(f"Field {field} not found")
        
        if len(value) != self.flat_length:
            raise ValueError(f"Length of value ({len(value)}) does not match flat_length ({self.flat_length})")
        
        current_field = self._chunked_array.field(field)
        offsets = current_field.offsets
        
        if keep_dtype:
            value = pa.array(value, type=current_field.type.value_type)
        else:
            value = pa.array(value)
        
        new_values = pa.ListArray.from_arrays(offsets, value)
        
        struct_arrays = []
        for chunk in self._chunked_array.chunks:
            struct_builder = pa.StructArray.from_arrays(
                [new_values.slice(offset, len(chunk)) if f.name == field else chunk.field(f.name) 
                 for f in self._chunked_array.type],
                names=self.field_names
            )
            struct_arrays.append(struct_builder)
        
        self._chunked_array = pa.chunked_array(struct_arrays)

    def set_list_field(self, field: str, value: ArrayLike, *, keep_dtype: bool = False) -> None:
        if field not in self.field_names:
            raise KeyError(f"Field {field} not found")
        
        if len(value) != len(self):
            raise ValueError(f"Length of value ({len(value)}) does not match array length ({len(self)})")
        
        current_field = self._chunked_array.field(field)
        
        if keep_dtype:
            value = pa.array(value, type=current_field.type)
        else:
            value = pa.array(value)
        
        struct_arrays = []
        for chunk in self._chunked_array.chunks:
            chunk_len = len(chunk)
            chunk_value = value.slice(0, chunk_len)
            
            struct_builder = pa.StructArray.from_arrays(
                [chunk_value if f.name == field else chunk.field(f.name) 
                 for f in self._chunked_array.type],
                names=self.field_names
            )
            struct_arrays.append(struct_builder)
        
        self._chunked_array = pa.chunked_array(struct_arrays)

    def pop_fields(self, fields: Iterable[str]):
        fields = list(fields)
        remaining_fields = [f for f in self.field_names if f not in fields]
        
        if not remaining_fields:
            raise ValueError("Cannot pop all fields - at least one field must remain")
        
        new_array = self._chunked_array
        for field in fields:
            if field in new_array.type.names:
                new_array = new_array.drop([field])
        
        self._chunked_array = new_array
        self._dtype = NestedDtype(new_array.type)
