"""
Node source functions for MetapopulationGraphBuilder.

Each function returns a NodeSet describing a set of nodes to add to the graph.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .world_reader import WorldData


@dataclass
class NodeSet:
    """A flat collection of nodes ready to be added to the graph.

    Attributes
    ----------
    lats, lons : np.ndarray, shape (n,)
    venue_id_lists : list[list[int]]
        One entry per node. Empty list for SGU nodes; [venue_id] for venue nodes.
    """
    lats: np.ndarray
    lons: np.ndarray
    venue_id_lists: list[list[int]] = field(default_factory=list)


def load_sgu_nodes(world_data: "WorldData") -> NodeSet:
    """Return one node per SGU, positioned at the SGU centroid."""
    sgus = world_data.sgus
    lats = np.array([sgu.latitude  for sgu in sgus], dtype=np.float64)
    lons = np.array([sgu.longitude for sgu in sgus], dtype=np.float64)
    return NodeSet(lats=lats, lons=lons, venue_id_lists=[[] for _ in sgus])


def load_venue_nodes(
    world_data: "WorldData",
    positioner: Callable,
    **positioner_kwargs,
) -> NodeSet:
    """Return one node per venue, positioned via positioner.

    Parameters
    ----------
    world_data : WorldData
    positioner : Callable
        Called once per SGU group as:
            lats, lons = positioner(n_venues, sgu_lat, sgu_lon,
                                    sgu_id=sgu_id, **positioner_kwargs)
    **positioner_kwargs
        Forwarded to positioner (e.g. scatter_radius_km=2.0).

    Returns
    -------
    NodeSet with one node per venue; venue_id_lists[i] = [venue.id].
    """
    if not world_data.venues:
        return NodeSet(lats=np.empty(0), lons=np.empty(0), venue_id_lists=[])

    sgu_info = {
        sgu.name: (sgu.latitude, sgu.longitude, sgu.id)
        for sgu in world_data.sgus
    }

    sgu_groups: dict[str, list] = {}
    for venue in world_data.venues:
        sgu_groups.setdefault(venue.sgu_name, []).append(venue)

    all_lats, all_lons, all_ids = [], [], []

    for sgu_name, sgu_venues in sgu_groups.items():
        if sgu_name not in sgu_info:
            continue
        sgu_lat, sgu_lon, sgu_id = sgu_info[sgu_name]
        lats, lons = positioner(
            len(sgu_venues), sgu_lat, sgu_lon, sgu_id=sgu_id, **positioner_kwargs
        )
        all_lats.append(lats)
        all_lons.append(lons)
        all_ids.extend([[v.id] for v in sgu_venues])

    if not all_lats:
        return NodeSet(lats=np.empty(0), lons=np.empty(0), venue_id_lists=[])

    return NodeSet(
        lats=np.concatenate(all_lats),
        lons=np.concatenate(all_lons),
        venue_id_lists=all_ids,
    )
