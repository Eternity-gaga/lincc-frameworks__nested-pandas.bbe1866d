import numpy as np

from nested_pandas import NestedFrame


def generate_data(n_base, n_layer, seed=None) ->NestedFrame:
    """Generates a toy dataset.

    Parameters
    ----------
    n_base : int
        The number of rows to generate for the base layer
    n_layer : int, or dict
        The number of rows per n_base row to generate for a nested layer.
        Alternatively, a dictionary of layer label, layer_size pairs may be
        specified to created multiple nested columns with custom sizing.
    seed : int
        A seed to use for random generation of data

    Returns
    -------
    NestedFrame
        The constructed NestedFrame.

    Examples
    --------
    >>> nested_pandas.datasets.generate_data(10,100)
    >>> nested_pandas.datasets.generate_data(10, {"nested_a": 100, "nested_b": 200})
    """
    if seed is not None:
        np.random.seed(seed)
    
    # Create base DataFrame
    base_data = {
        'id': np.arange(n_base),
        'value': np.random.rand(n_base),
        'category': np.random.choice(['A', 'B', 'C'], size=n_base)
    }
    
    nf = NestedFrame(base_data)
    
    if isinstance(n_layer, dict):
        for layer_name, layer_size in n_layer.items():
            nested_data = []
            for i in range(n_base):
                nested_data.append({
                    'nested_id': np.arange(layer_size),
                    'nested_value': np.random.rand(layer_size),
                    'nested_category': np.random.choice(['X', 'Y', 'Z'], size=layer_size)
                })
            nf.add_nested(layer_name, nested_data)
    else:
        nested_data = []
        for i in range(n_base):
            nested_data.append({
                'nested_id': np.arange(n_layer),
                'nested_value': np.random.rand(n_layer),
                'nested_category': np.random.choice(['X', 'Y', 'Z'], size=n_layer)
            })
        nf.add_nested('nested', nested_data)
    
    return nf


def generate_parquet_file(n_base, n_layer, path, file_per_layer=False, seed=None):
    """Generates a toy dataset and outputs it to one or more parquet files.

    Parameters
    ----------
    n_base : int
        The number of rows to generate for the base layer
    n_layer : int, or dict
        The number of rows per n_base row to generate for a nested layer.
        Alternatively, a dictionary of layer label, layer_size pairs may be
        specified to created multiple nested columns with custom sizing.
    path : str,
        The path to the parquet file to write to if `file_per_layer` is `False`,
        and otherwise the path to the directory to write the parquet file for
        each layer.
    file_per_layer : bool, default=False
        If True, write each layer to its own parquet file. Otherwise, write
        the generated to a single parquet file representing a nested dataset.
    seed : int, default=None
        A seed to use for random generation of data

    Returns
    -------
    None
    """
    nf = generate_data(n_base, n_layer, seed)
    nf.to_parquet(path, by_layer=file_per_layer)
