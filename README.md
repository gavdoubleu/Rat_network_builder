# Rat_network_builder

Builds spatial metapopulation ODE graphs from MAY world state HDF5 files. Outputs HDF5 consumed by a C++ ODE solver. Standalone — no MAY framework dependency at runtime.

## Concept

Each **metacompartment** is a node that runs an independent ODE. Nodes are connected by weighted edges encoding migration probability. The C++ solver defines the ODE equations and compartment count; this module only builds the spatial graph and venue labels.

**Node types** (distinction is Python-only — identical to the solver):
- **SGU node** — one per SGU (finest geographic level), at the centroid. No venue link.
- **Venue node** — one per selected venue, scattered within the SGU. Links to a venue ID in the world HDF5.

**Edge types** (all coexist in one CSR):
- SGU ↔ SGU: Delaunay triangulation, pruned by distance
- venue ↔ venue: radius ball within each SGU
- venue ↔ SGU: boundary venues connect to parent SGU node

All weights: `w = exp(-d / λ)`, in `(0, 1]`.

---

## Repo Structure

```
Rat_network_builder/
├── build_medieval_graph.py                    # entry point: rat plague graph for medieval England
├── requirements.txt
├── .gitignore                                 # *.h5 excluded — obtain world files separately
└── src/
    ├── __init__.py
    └── compartment_model_network_builder/
        ├── __init__.py
        ├── world_reader.py      # reads SGU + venue records directly from world HDF5
        ├── graph_builder.py     # MetapopulationGraphBuilder — accumulates nodes/edges → CSR
        ├── node_sources.py      # NodeSet dataclass; load_sgu_nodes(); load_venue_nodes()
        ├── venue_positioner.py  # scatter_venues_within_sgu() — pluggable position generator
        ├── edge_builders.py     # register_edge_builder decorator + radius_ball, delaunay
        └── hdf5_export.py       # export_hdf5() — writes the output file
```

---

## Module Reference

### `world_reader.py` — `load_world_data`, `WorldData`

Reads directly from the world state HDF5 — no MAY framework required.

```python
@dataclass
class SguRecord:
    id: int; name: str; latitude: float; longitude: float

@dataclass
class VenueRecord:
    id: int; latitude: float; longitude: float; sgu_name: str; venue_type: str

@dataclass
class WorldData:
    sgus: list[SguRecord]
    venues: list[VenueRecord]

world_data = load_world_data("world_state_medieval.h5")
```

SGUs are the finest geographic level in the file. Venues include all types; filter by `venue.venue_type` if needed.

### `graph_builder.py` — `MetapopulationGraphBuilder`

Central accumulator. Call `add_nodes()` any number of times, then `add_edges()` any number of times, then `build_csr()`.

```python
b = MetapopulationGraphBuilder()
b.add_nodes(nodeset_a)
b.add_nodes(nodeset_b)
b.add_edges(method='delaunay',    max_dist_km=15.0, lambda_km=5.0)
b.add_edges(method='radius_ball', max_dist_km=1.0,  lambda_km=0.5)
row_ptr, col_idx, weights = b.build_csr()
```

Edges deduplicated by `(u,v)` key; higher weight wins on collision. Graph is always symmetric.

### `node_sources.py` — `NodeSet`, `load_sgu_nodes`, `load_venue_nodes`

```python
@dataclass
class NodeSet:
    lats: np.ndarray           # (n,)
    lons: np.ndarray           # (n,)
    venue_id_lists: list[list[int]]  # [] per SGU node; [venue.id] per venue node
```

`load_sgu_nodes(world_data)` — one node per SGU at its centroid.

`load_venue_nodes(world_data, positioner, **positioner_kwargs)` — groups venues by parent SGU, calls `positioner(n, sgu_lat, sgu_lon, sgu_id=sgu_id, **kwargs)` per SGU, returns one node per venue.

### `venue_positioner.py` — `scatter_venues_within_sgu`

```python
scatter_venues_within_sgu(n_venues, sgu_lat, sgu_lon, scatter_radius_km, sgu_id) -> (lats, lons)
```

Scatters `n_venues` uniformly in a disk of `scatter_radius_km` around the SGU centroid. Seeded by `sgu_id` for reproducibility.

### `edge_builders.py` — registry

Register new strategies by decoration:

```python
@register_edge_builder('my_method')
def _my(lats, lons, node_indices, max_dist_km, lambda_km, **kwargs):
    return [(u, v, weight), ...]   # both (u,v) and (v,u) required

edges = build_edges(lats, lons, idx, method='my_method', max_dist_km=5.0, lambda_km=2.0)
```

Built-in: `'radius_ball'` (cKDTree), `'delaunay'` (scipy Delaunay + haversine prune).

### `hdf5_export.py` — `export_hdf5`

```python
export_hdf5(builder, output_path, **metadata_attrs)
```

---

## HDF5 Output Schema

```
/metadata/          attrs: any kwargs passed to export_hdf5()
/nodes/
    latitudes       float32 (n,)
    longitudes      float32 (n,)
    venue_id_ptr    int32   (n+1,)   — CSR row pointers
    venue_id_data   int32   (total,) — flat venue IDs; empty slice = no venue link
/graph/
    csr_row_ptr     int32   (n+1,)
    csr_col_idx     int32   (nnz,)
    edge_weights    float32 (nnz,)
```

No `init_state` (C++ allocates state). No `node_types` (all nodes identical to solver).

---

## Building the Rat Plague Graph (Medieval England)

`build_medieval_graph.py` is the ready-to-run entry point. It:

1. Reads `world_state_medieval.h5` directly via `load_world_data`
2. Adds one SGU node per SGU (~19,700 nodes)
3. Per SGU: selects half the venues, scatters them in a square of side `10√n_total` metres
4. Venue↔venue edges: radius ball at 50 m (`w = exp(-d_m / 10)`)
5. Boundary venues (within 10 m of square wall) → SGU edge
6. SGU↔SGU: Delaunay, pruned at 15 km (`w = exp(-d_km / 5)`)
7. Writes `rat_ode_medieval.h5`

```bash
# world file must be supplied — not committed to this repo
python build_medieval_graph.py --world /path/to/world_state_medieval.h5

# custom output path
python build_medieval_graph.py --world /path/to/world_state_medieval.h5 --out /path/to/output.h5
```

Parameters at the top of `build_medieval_graph.py`:

| Constant              | Default | Meaning                              |
|-----------------------|---------|--------------------------------------|
| `MAX_SGU_DIST_KM`     | 15.0    | SGU-SGU Delaunay pruning distance    |
| `SGU_LAMBDA_KM`       | 5.0     | λ for SGU-SGU weights                |
| `VENUE_CONNECT_M`     | 50.0    | Venue-venue connection radius (m)    |
| `VENUE_LAMBDA_M`      | 10.0    | λ for venue-venue weights (m)        |
| `EDGE_MARGIN_M`       | 10.0    | Boundary margin for venue-SGU edges  |
| `VENUE_SGU_LAMBDA_KM` | 2.0     | λ for venue-SGU weights              |

---

## Generic Usage

```python
from src.compartment_model_network_builder import (
    MetapopulationGraphBuilder,
    load_world_data,
    load_sgu_nodes, load_venue_nodes,
    scatter_venues_within_sgu,
    export_hdf5,
)

world_data = load_world_data("world_state.h5")

b = MetapopulationGraphBuilder()
b.add_nodes(load_sgu_nodes(world_data))
b.add_nodes(load_venue_nodes(world_data, scatter_venues_within_sgu, scatter_radius_km=2.0))
b.add_edges(method='delaunay',    max_dist_km=15.0, lambda_km=5.0)
b.add_edges(method='radius_ball', max_dist_km=0.5,  lambda_km=0.2)
export_hdf5(b, "ode_graph.h5", coord_system="WGS84")
```
