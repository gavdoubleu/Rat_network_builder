"""
HDF5 export for MetapopulationGraphBuilder.

Schema
------
metadata/
    attrs: coord_system, plus any **metadata_attrs passed by caller

nodes/
    latitudes      float32 (n,)
    longitudes     float32 (n,)
    venue_id_ptr   int32   (n+1,)  — CSR pointers into venue_id_data
    venue_id_data  int32   (total,) — flat venue IDs per node (empty slice = no link)

graph/
    csr_row_ptr    int32   (n+1,)
    csr_col_idx    int32   (nnz,)
    edge_weights   float32 (nnz,)
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import h5py
import numpy as np

if TYPE_CHECKING:
    from .graph_builder import MetapopulationGraphBuilder


def export_hdf5(
    builder: "MetapopulationGraphBuilder",
    output_path: str,
    **metadata_attrs,
) -> None:
    """Write the ODE graph to an HDF5 file.

    Parameters
    ----------
    builder : MetapopulationGraphBuilder — must have nodes added
    output_path : str
    **metadata_attrs
        Written as attributes on the /metadata group (e.g. coord_system="WGS84").
    """
    row_ptr, col_idx, weights = builder.build_csr()

    with h5py.File(output_path, "w") as f:
        meta = f.create_group("metadata")
        meta.attrs['n_nodes'] = builder.n_nodes
        for k, v in metadata_attrs.items():
            meta.attrs[k] = v

        nodes = f.create_group("nodes")
        nodes.create_dataset("latitudes",     data=builder.lats.astype(np.float32))
        nodes.create_dataset("longitudes",    data=builder.lons.astype(np.float32))
        nodes.create_dataset("venue_id_ptr",  data=builder.venue_id_ptr,  dtype=np.int32)
        nodes.create_dataset("venue_id_data", data=builder.venue_id_data, dtype=np.int32)

        graph = f.create_group("graph")
        graph.create_dataset("csr_row_ptr",  data=row_ptr,  dtype=np.int32)
        graph.create_dataset("csr_col_idx",  data=col_idx,  dtype=np.int32)
        graph.create_dataset("edge_weights", data=weights,  dtype=np.float32)
