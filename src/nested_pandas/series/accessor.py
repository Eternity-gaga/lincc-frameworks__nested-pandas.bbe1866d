# Python 3.9 doesn't support "|" for types
from __future__ import annotations

from collections import defaultdict
from collections.abc import Generator, Mapping
from typing import cast

import numpy as np
import pandas as pd
import pyarrow as pa
from numpy.typing import ArrayLike
from pandas.api.extensions import register_series_accessor

from nested_pandas.series.dtype import NestedDtype
from nested_pandas.series.packer import pack_sorted_df_into_struct

__all__ = ["NestSeriesAccessor"]


@register_series_accessor("nest")
class NestSeriesAccessor(Mapping):
    """Accessor for operations on Series of NestedDtype

    This accessor implements `MutableMapping` interface over the fields of the
    struct, so you can access, change and delete the fields as if it was a
    dictionary, with `[]`, `[] =` and `del` operators.
    """

    def __init__(self, series):
        self._series = series
        self._check_series(series)

    @staticmethod
    def _check_series(series):
        if not isinstance(series.dtype, NestedDtype):
            raise AttributeError("Can only use .nest accessor with a NestedDtype")

    def to_lists(self, fields: (list[str] | None)=None) -> pd.DataFrame:
        if fields is None:
            fields = self.fields
        return pd.DataFrame({
            field: self.get_list_series(field) for field in fields
        })

    def to_flat(self, fields: (list[str] | None)=None) -> pd.DataFrame:
        if fields is None:
            fields = self.fields
        return pd.DataFrame({
            field: self.get_flat_series(field) for field in fields
        })

    @property
    def flat_length(self) -> int:
        if len(self._series) == 0:
            return 0
        return len(self.get_flat_series(self.fields[0]))

    @property
    def fields(self) -> list[str]:
        return list(self._series.dtype.fields.keys())

    def with_field(self, field: str, value: ArrayLike) -> pd.Series:
        return self.with_flat_field(field, value)

    def with_flat_field(self, field: str, value: ArrayLike) -> pd.Series:
        flat_df = self.to_flat()
        flat_df[field] = value
        return pack_sorted_df_into_struct(flat_df)

    def with_list_field(self, field: str, value: ArrayLike) -> pd.Series:
        list_df = self.to_lists()
        list_df[field] = value
        return pack_sorted_df_into_struct(list_df)

    def without_field(self, field: (str | list[str])) -> pd.Series:
        if isinstance(field, str):
            field = [field]
        remaining_fields = [f for f in self.fields if f not in field]
        if not remaining_fields:
            raise ValueError("Cannot remove all fields from nested series")
        return self._series.nest[remaining_fields]

    def query_flat(self, query: str) -> pd.Series:
        flat_df = self.to_flat()
        mask = flat_df.eval(query)
        return self._series[mask]

    def get_flat_index(self) -> pd.Index:
        return pd.RangeIndex(self.flat_length)

    def get_flat_series(self, field: str) -> pd.Series:
        return pd.Series(
            np.concatenate(self._series.apply(lambda x: x[field])),
            index=self.get_flat_index()
        )

    def get_list_series(self, field: str) -> pd.Series:
        return self._series.apply(lambda x: x[field])

    def __getitem__(self, key: (str | list[str])) -> pd.Series:
        if isinstance(key, str):
            return self.get_list_series(key)
        return self._series.apply(lambda x: {k: x[k] for k in key})

    def __setitem__(self, key: str, value: ArrayLike) -> None:
        new_series = self.with_flat_field(key, value)
        self._series._data = new_series._data
        self._series._index = new_series._index

    def __iter__(self) -> Generator[str, None, None]:
        yield from self.fields

    def __len__(self) -> int:
        return len(self.fields)

    def __eq__(self, other) -> bool:
        if not isinstance(other, NestSeriesAccessor):
            return False
        return self._series.equals(other._series)

    def clear(self) -> None:
        raise NotImplementedError("Cannot remove all fields from nested series")
