from __future__ import annotations

import os
from dataclasses import dataclass

import h5py
import numpy as np
from scipy.spatial import cKDTree

from .coord_utils import wgs84_to_utm


@dataclass
class GraphData:
    eastings:    np.ndarray   # float64 (n_nodes,)
    northings:   np.ndarray   # float64 (n_nodes,)
    node_type:   np.ndarray   # int8    (n_nodes,); 0=HLC, 1=venue
    csr_row_ptr: np.ndarray   # int32   (n_nodes+1,)
    csr_col_idx: np.ndarray   # int32   (n_edges,)
    kdtree:      cKDTree
    n_nodes:     int
    n_edges:     int
    utm_zone:    int = 30


def load_graph(h5_path: str, utm_zone: int = 30) -> GraphData:
    h5_path = os.path.abspath(h5_path)
    print(f"Loading graph: {h5_path}")

    with h5py.File(h5_path, 'r') as fh:
        lats        = fh['/nodes/latitudes'][:]
        lons        = fh['/nodes/longitudes'][:]
        node_type   = (fh['/nodes/node_type'][:] if '/nodes/node_type' in fh
                       else np.zeros(len(lats), dtype=np.int8))
        csr_row_ptr = fh['/graph/csr_row_ptr'][:]
        csr_col_idx = fh['/graph/csr_col_idx'][:]

    n_nodes = len(lats)
    n_edges = len(csr_col_idx)
    print(f"  {n_nodes:,} nodes, {n_edges:,} edges")

    print("  Converting WGS84 → UTM30 ...")
    eastings, northings = wgs84_to_utm(lats, lons, zone=utm_zone)

    print("  Building KD-tree ...")
    kdtree = cKDTree(np.column_stack([eastings, northings]))

    return GraphData(
        eastings=eastings,
        northings=northings,
        node_type=node_type,
        csr_row_ptr=csr_row_ptr.astype(np.int64),
        csr_col_idx=csr_col_idx,
        kdtree=kdtree,
        n_nodes=n_nodes,
        n_edges=n_edges,
        utm_zone=utm_zone,
    )
