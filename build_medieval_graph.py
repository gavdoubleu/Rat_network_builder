#!/usr/bin/env python3
"""
Build the medieval plague ODE graph HDF5.

Node layout
-----------
  0 .. n_sgu-1     SGU metacompartments, one per SGU, at the centroid
  n_sgu ..         Venue metacompartments, half the venues per SGU,
                   scattered within a square of area 100 * n_total m²

Edge types
----------
  SGU  <-> SGU    Delaunay triangulation, pruned at MAX_SGU_DIST_KM,
                  w = exp(-d / SGU_LAMBDA_KM)
  venue <-> venue Radius ball at VENUE_CONNECT_M within each SGU,
                  w = exp(-d / VENUE_LAMBDA_M)
  venue -> SGU    Venues within EDGE_MARGIN_M of the square boundary
                  connect to their parent SGU node,
                  w = exp(-d / VENUE_SGU_LAMBDA_KM)

Usage
-----
  python build_medieval_graph.py [--world WORLD_H5] [--out OUTPUT_H5]
"""

import argparse
import logging

import numpy as np
from scipy.spatial import cKDTree

from src.compartment_model_network_builder.world_reader import load_world_data
from src.compartment_model_network_builder.graph_builder import MetapopulationGraphBuilder
from src.compartment_model_network_builder.node_sources import NodeSet
from src.compartment_model_network_builder.hdf5_export import export_hdf5

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger(__name__)

# ── Parameters ────────────────────────────────────────────────────────────────

WORLD_H5 = "../../MAY2/june_zero/world_state_medieval.h5"
OUTPUT_H5 = "rat_ode_medieval.h5"
SEED      = 42

MAX_SGU_DIST_KM     = 15.0
SGU_LAMBDA_KM       = 5.0
VENUE_CONNECT_M     = 50.0
VENUE_LAMBDA_M      = 10.0
EDGE_MARGIN_M       = 10.0
VENUE_SGU_LAMBDA_KM = 2.0

_R_KM = 6371.0


# ── Geometry helpers ──────────────────────────────────────────────────────────

def _m_to_dlat(metres):
    return metres / (_R_KM * 1_000 * np.pi / 180)


def _m_to_dlon(metres, lat_deg):
    return metres / (_R_KM * 1_000 * np.pi / 180 * np.cos(np.radians(lat_deg)))


# ── Main ──────────────────────────────────────────────────────────────────────

def build(world_h5: str, output_h5: str):
    log.info("Loading world from %s ...", world_h5)
    world_data = load_world_data(world_h5)

    sgus  = world_data.sgus
    n_sgu = len(sgus)
    log.info("  %d SGUs", n_sgu)

    venues_by_sgu: dict[str, list] = {}
    for venue in world_data.venues:
        venues_by_sgu.setdefault(venue.sgu_name, []).append(venue)

    rng = np.random.default_rng(SEED)

    builder = MetapopulationGraphBuilder()

    # ── SGU nodes + SGU-SGU Delaunay ──────────────────────────────────────────
    # Add SGU nodes first so Delaunay only sees the SGU subset.
    builder.add_nodes(NodeSet(
        lats=np.array([sgu.latitude  for sgu in sgus], dtype=np.float64),
        lons=np.array([sgu.longitude for sgu in sgus], dtype=np.float64),
        venue_id_lists=[[] for _ in sgus],
    ))
    log.info("Building SGU-SGU Delaunay graph ...")
    builder.add_edges(method='delaunay', max_dist_km=MAX_SGU_DIST_KM, lambda_km=SGU_LAMBDA_KM)

    sgu_index = {sgu.name: i for i, sgu in enumerate(sgus)}

    # ── Venue nodes + venue-venue + venue-SGU edges ───────────────────────────
    n_venue_nodes = 0
    log.info("Processing SGUs ...")

    for sgu in sgus:
        sgu_lat    = sgu.latitude
        sgu_lon    = sgu.longitude
        sgu_idx    = sgu_index[sgu.name]
        all_venues = venues_by_sgu.get(sgu.name, [])
        n_total    = len(all_venues)
        if n_total == 0:
            continue

        n_select = max(1, n_total // 2)
        selected = [all_venues[i] for i in rng.permutation(n_total)[:n_select]]

        side_m = 10.0 * np.sqrt(n_total)
        half_m = side_m / 2.0

        ox = rng.uniform(-half_m, half_m, n_select)   # east offset (m)
        oy = rng.uniform(-half_m, half_m, n_select)   # north offset (m)

        node_start = builder.n_nodes
        builder.add_nodes(NodeSet(
            lats=sgu_lat + _m_to_dlat(oy),
            lons=sgu_lon + _m_to_dlon(ox, sgu_lat),
            venue_id_lists=[[v.id] for v in selected],
        ))

        # Venue-venue: radius ball in Cartesian offset space (metres)
        tree = cKDTree(np.column_stack([ox, oy]))
        for i, j in tree.query_pairs(VENUE_CONNECT_M):
            d_m = float(np.hypot(ox[i] - ox[j], oy[i] - oy[j]))
            builder.add_edge(node_start + i, node_start + j,
                             float(np.exp(-d_m / VENUE_LAMBDA_M)))

        # Venue-SGU: boundary venues connect to parent SGU node
        at_edge = (np.abs(ox) > half_m - EDGE_MARGIN_M) | (np.abs(oy) > half_m - EDGE_MARGIN_M)
        for i in np.where(at_edge)[0]:
            d_km = float(np.hypot(ox[i], oy[i])) / 1_000.0
            builder.add_edge(node_start + i, sgu_idx,
                             float(np.exp(-d_km / VENUE_SGU_LAMBDA_KM)))

        n_venue_nodes += n_select

    log.info("  %d venue nodes added", n_venue_nodes)
    log.info("  %d total nodes (%d SGU + %d venue)", builder.n_nodes, n_sgu, n_venue_nodes)

    # ── Write HDF5 ────────────────────────────────────────────────────────────
    log.info("Writing %s ...", output_h5)
    export_hdf5(
        builder, output_h5,
        n_sgu_nodes=n_sgu,
        n_venue_nodes=n_venue_nodes,
        coord_system="WGS84",
        max_sgu_dist_km=MAX_SGU_DIST_KM,
        sgu_lambda_km=SGU_LAMBDA_KM,
        venue_connect_m=VENUE_CONNECT_M,
        venue_lambda_m=VENUE_LAMBDA_M,
        edge_margin_m=EDGE_MARGIN_M,
        venue_sgu_lambda_km=VENUE_SGU_LAMBDA_KM,
        seed=SEED,
    )
    log.info("Done. %d nodes.", builder.n_nodes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--world", default=WORLD_H5, help="Input world HDF5")
    parser.add_argument("--out",   default=OUTPUT_H5, help="Output ODE graph HDF5")
    args = parser.parse_args()
    build(args.world, args.out)
