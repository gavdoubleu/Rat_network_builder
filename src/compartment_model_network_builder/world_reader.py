"""
Direct HDF5 reader for MAY world state files.

Reads only the fields needed for graph construction: SGU geometry and
venue geometry with parent-SGU linkage. No MAY framework dependency.
"""

from __future__ import annotations

from dataclasses import dataclass

import h5py
import numpy as np


@dataclass
class SguRecord:
    id: int
    name: str
    latitude: float
    longitude: float


@dataclass
class VenueRecord:
    id: int
    latitude: float
    longitude: float
    sgu_name: str
    venue_type: str


@dataclass
class WorldData:
    sgus: list[SguRecord]
    venues: list[VenueRecord]


def load_world_data(hdf5_path: str) -> WorldData:
    """Read SGU and venue records from a world state HDF5 file.

    Parameters
    ----------
    hdf5_path : str — path to world_state_*.h5

    Returns
    -------
    WorldData containing all SGUs (finest geographic level) and all venues.
    """
    with h5py.File(hdf5_path, 'r') as f:
        # Geography level registry — finest level is the last entry
        geo_level_names = f['metadata/registries/geo_levels'][:].astype(str)
        finest_level_idx = len(geo_level_names) - 1

        geo_ids   = f['geography/ids'][:]
        geo_lvls  = f['geography/levels'][:]
        geo_lats  = f['geography/latitudes'][:]
        geo_lons  = f['geography/longitudes'][:]
        geo_names = f['metadata/names/geography'][:].astype(str)

        sgu_mask  = geo_lvls == finest_level_idx
        sgu_ids   = geo_ids[sgu_mask]
        sgu_lats  = geo_lats[sgu_mask]
        sgu_lons  = geo_lons[sgu_mask]
        sgu_names = geo_names[sgu_mask]

        id_to_name: dict[int, str] = dict(zip(geo_ids.tolist(), geo_names.tolist()))

        venue_ids     = f['venues/ids'][:]
        venue_lats    = f['venues/latitudes'][:]
        venue_lons    = f['venues/longitudes'][:]
        venue_geo_ids = f['venues/geo_unit_ids'][:]

        if 'venues/types' in f and 'metadata/registries/venue_types' in f:
            venue_type_names = f['metadata/registries/venue_types'][:].astype(str)
            venue_type_idx   = f['venues/types'][:]
        else:
            venue_type_names = np.array(['unknown'])
            venue_type_idx   = np.zeros(len(venue_ids), dtype=np.uint8)

    sgus = [
        SguRecord(
            id=int(sgu_ids[i]),
            name=sgu_names[i],
            latitude=float(sgu_lats[i]),
            longitude=float(sgu_lons[i]),
        )
        for i in range(len(sgu_ids))
    ]

    venues = [
        VenueRecord(
            id=int(venue_ids[i]),
            latitude=float(venue_lats[i]),
            longitude=float(venue_lons[i]),
            sgu_name=id_to_name.get(int(venue_geo_ids[i]), ''),
            venue_type=venue_type_names[int(venue_type_idx[i])],
        )
        for i in range(len(venue_ids))
    ]

    return WorldData(sgus=sgus, venues=venues)
