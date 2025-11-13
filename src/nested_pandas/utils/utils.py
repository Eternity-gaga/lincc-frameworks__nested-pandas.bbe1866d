import pandas as pd

from nested_pandas import NestedFrame


def count_nested(df, nested, by=None, join=True) ->NestedFrame:
    """Counts the number of rows of a nested dataframe.

    #TODO: Does not work when any nested dataframes are empty (NaN)

    Parameters
    ----------
    df: NestedFrame
        A NestedFrame that contains the desired `nested` series
        to count.
    nested: 'str'
        The label of the nested series to count.
    by: 'str', optional
        Specifies a column within nested to count by, returning
        a count for each unique value in `by`.
    join: bool, optional
        Join the output count columns to df and return df, otherwise
        just return a NestedFrame containing only the count columns.

    Returns
    -------
    NestedFrame
    """
    # Get the nested series
    nested_series = df[nested]
    
    if by is None:
        # Simple count of rows in each nested dataframe
        counts = nested_series.apply(lambda x: len(x) if x is not None else 0)
        result = pd.DataFrame({f"{nested}_count": counts})
    else:
        # Count by unique values in the 'by' column
        def count_by_value(nested_df):
            if nested_df is None:
                return pd.Series()
            return nested_df[by].value_counts()
        
        counts = nested_series.apply(count_by_value)
        # Unstack the counts into columns
        result = counts.unstack(fill_value=0)
        # Rename columns to indicate they are counts
        result.columns = [f"{nested}_count_{col}" for col in result.columns]
    
    # Convert to NestedFrame
    result = NestedFrame(result)
    
    if join:
        # Join with original dataframe
        return df.join(result)
    else:
        # Return just the counts
        return result
