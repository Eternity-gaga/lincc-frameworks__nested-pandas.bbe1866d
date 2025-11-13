# Use Self, which is not available until Python 3.11
from __future__ import annotations

from collections.abc import Mapping

# We use Type, because we must use "type" as an attribute name
from typing import Type, cast  # noqa: UP035

import pandas as pd
import pyarrow as pa
from pandas import ArrowDtype
from pandas.api.extensions import register_extension_dtype
from pandas.core.arrays import ExtensionArray
from pandas.core.dtypes.base import ExtensionDtype

from nested_pandas.series.utils import is_pa_type_a_list

__all__ = ["NestedDtype"]


@register_extension_dtype
class NestedDtype(ExtensionDtype):
    """Data type to handle packed time series data"""
    _metadata = 'pyarrow_dtype',
    """Attributes to use as metadata for __eq__ and __hash__"""

    @property
    def na_value(self) -> Type[pd.NA]:
        """The missing value for this dtype"""
        return pd.NA

    type = pd.DataFrame
    """The type of the array's elements, always pd.DataFrame"""

    @property
    def name(self) -> str:
        """The string representation of the nested type"""
        fields_str = ", ".join(
            f"{name}: [{self.fields[name]}]" for name in self.field_names
        )
        return f"nested<{fields_str}>"

    @classmethod
    def construct_array_type(cls) -> Type[ExtensionArray]:
        """Corresponded array type, always NestedExtensionArray"""
        from nested_pandas.series.ext_array import NestedExtensionArray
        return NestedExtensionArray

    @classmethod
    def construct_from_string(cls, string: str) -> Self:
        """Construct NestedDtype from a string representation."""
        if not string.startswith("nested<") or not string.endswith(">"):
            raise TypeError(f"Invalid nested type string: {string}")
        
        fields_str = string[7:-1]
        fields = {}
        for field in fields_str.split(", "):
            name, type_str = field.split(": ")
            if not type_str.startswith("[") or not type_str.endswith("]"):
                raise TypeError(f"Invalid field type format: {type_str}")
            arrow_type = getattr(pa, type_str[1:-1])()
            fields[name] = arrow_type
        
        return cls.from_fields(fields)

    def _get_common_dtype(self, dtypes: list) -> None:
        """Not implemented for nested types"""
        return None

    def __from_arrow__(self, array: (pa.Array | pa.ChunkedArray)) -> ExtensionArray:
        """Construct a NestedExtensionArray from a pyarrow array."""
        return self.construct_array_type()._from_sequence(array, dtype=self)

    pyarrow_dtype: pa.StructType

    def __init__(self, pyarrow_dtype: pa.DataType) -> None:
        """Initialize NestedDtype with a pyarrow struct type."""
        self.pyarrow_dtype = self._validate_dtype(pyarrow_dtype)

    @classmethod
    def from_fields(cls, fields: Mapping[str, pa.DataType]) -> Self:
        """Make NestedDtype from a mapping of field names and list item types."""
        struct_fields = {
            name: pa.list_(field_type) for name, field_type in fields.items()
        }
        return cls(pa.struct(struct_fields))

    @staticmethod
    def _validate_dtype(pyarrow_dtype: pa.DataType) -> pa.StructType:
        """Validate that the dtype is a struct with list fields."""
        if not isinstance(pyarrow_dtype, pa.StructType):
            raise ValueError("NestedDtype must be a pyarrow StructType")
        
        for field in pyarrow_dtype:
            if not is_pa_type_a_list(field.type):
                raise ValueError(f"Field {field.name} must be a list type")
        
        return cast(pa.StructType, pyarrow_dtype)

    @property
    def fields(self) -> dict[str, pa.DataType]:
        """The mapping of field names and their item types."""
        return {
            field.name: field.type.value_type 
            for field in self.pyarrow_dtype
        }

    @property
    def field_names(self) -> list[str]:
        """The list of field names of the nested type"""
        return [field.name for field in self.pyarrow_dtype]

    @classmethod
    def from_pandas_arrow_dtype(cls, pandas_arrow_dtype: ArrowDtype):
        """Construct NestedDtype from a pandas.ArrowDtype."""
        return cls(pandas_arrow_dtype.pyarrow_dtype)

    def to_pandas_arrow_dtype(self) -> ArrowDtype:
        """Convert NestedDtype to a pandas.ArrowDtype."""
        return ArrowDtype(self.pyarrow_dtype)
