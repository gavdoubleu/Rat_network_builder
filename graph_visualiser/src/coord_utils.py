import numpy as np


def wgs84_to_utm(lats, lons, zone=30):
    """Convert WGS-84 lat/lon arrays → UTM easting/northing (metres)."""
    from pyproj import Transformer
    transformer = Transformer.from_crs(
        "EPSG:4326", f"EPSG:{32600 + zone}", always_xy=True
    )
    eastings, northings = transformer.transform(np.asarray(lons), np.asarray(lats))
    return np.asarray(eastings, dtype=np.float64), np.asarray(northings, dtype=np.float64)
