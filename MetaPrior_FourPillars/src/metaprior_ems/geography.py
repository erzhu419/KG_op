"""Source-only physical links and deterministic ZIP aggregation."""
from __future__ import annotations

import itertools

import numpy as np


def corridor_graph(travel_seconds, workload):
    """Kruskal tree on mean round-trip times, then nine gravity flow links.

    CAD lacks unit origins. Gravity flow is a workload-based ex ante proxy.
    """
    t, w = np.asarray(travel_seconds), np.asarray(workload)
    if t.shape != (24, 24) or w.shape != (24,) or not np.isfinite(t).all() or (t <= 0).any():
        raise ValueError("expected finite positive 24-zone travel costs")
    edges = list(itertools.combinations(range(24), 2))
    costs = (t + t.T) / 2
    flow = np.outer(w, w) / costs ** 2
    components = np.arange(24)
    mst = []
    for i, j in sorted(edges, key=lambda e: (costs[e], e)):
        if components[i] != components[j]:
            mst.append((i, j))
            components[components == components[j]] = components[i]
    rest = sorted(set(edges).difference(mst), key=lambda e: (-flow[e], e))
    return tuple(mst + rest[:9])


def zip_partitions(zips, workload):
    """Merge the least combined workload among adjacent same-borough clusters.

    IDs in the sorted final partition give the only zone numbering. A missing
    edge never becomes an inferred crossing, even for low-volume islands.
    """
    if len(zips) < 24:
        raise ValueError("fewer than 24 ZIP polygons")
    zones = {z: (z,) for z in zips}
    loads = {z: float(workload.get(z, 0.)) for z in zips}
    edges = {tuple(sorted((z, n))) for z, record in zips.items()
             for n in record["neighbors"] if z != n and record["borough"] == zips[n]["borough"]}
    while len(zones) > 24:
        if not edges:
            raise ValueError("ZIP topology cannot give 24 contiguous borough-constrained zones")
        a, b = min(edges, key=lambda e: (loads[e[0]] + loads[e[1]], e))
        zones[a] += zones.pop(b)
        loads[a] += loads.pop(b)
        edges.remove((a, b))
        edges = {tuple(sorted(a if z == b else z for z in edge)) for edge in edges}
    return tuple(tuple(sorted(zones[z])) for z in sorted(zones))


def _network(arcs):
    from scipy.sparse import csr_matrix

    indices, costs = {}, {}
    for start, end, seconds, direction in arcs:
        if direction in ("P", ""):
            continue
        if direction not in ("W", "A", "T") or not np.isfinite(seconds) or seconds <= 0:
            raise ValueError("invalid LION road")
        i = indices.setdefault(str(start), len(indices))
        j = indices.setdefault(str(end), len(indices))
        if direction in ("W", "T"):
            costs[i, j] = min(costs.get((i, j), np.inf), seconds)
        if direction in ("A", "T"):
            costs[j, i] = min(costs.get((j, i), np.inf), seconds)
    if not costs:
        raise ValueError("missing vehicular LION network")
    rows, cols = zip(*costs)
    return indices, csr_matrix((list(costs.values()), (rows, cols)), shape=(len(indices),) * 2)


def road_matrix(roads, workload):
    """Return directed travel times between highest-load ZIP representatives.

    roads.json contains an ISO date 'vintage', 'zips' keyed by ZIP with
    'borough', 'node', 'neighbors', and an 'arcs' array of
    [NodeIDFrom, NodeIDTo, free_flow_seconds, TrafDir]. Only real vehicle
    links allow water crossings. TrafDir uses NYC DCP LION codes:
    https://www.nyc.gov/assets/planning/download/pdf/data-maps/open-data/lion_metadata.pdf
    """
    from datetime import date
    from .data_custodian import FIT_END
    from scipy.sparse.csgraph import dijkstra

    if date.fromisoformat(roads["vintage"]) > FIT_END:
        raise ValueError("roads vintage must be available by 2021-09-03")
    zips = roads["zips"]
    zones = zip_partitions(zips, workload)
    representatives = [min(group, key=lambda z: (-workload.get(z, 0.), z)) for group in zones]
    borough = np.array([zips[z]["borough"] for z in representatives])
    lookup = {z: i for i, group in enumerate(zones) for z in group}
    nodes, matrix = _network(roads["arcs"])
    roots = [nodes[str(zips[z]["node"])] for z in representatives]
    routes = dijkstra(matrix, directed=True, indices=roots)[:, roots]
    if not np.isfinite(routes).all():
        raise ValueError("LION has unreachable zone pairs")
    return lookup, borough, routes


def prepare_roads(lion, polygons, vintage: str) -> dict:
    """Build JSON-ready roads from two dated GeoDataFrames.

    Select the release's vehicle network and retain bridges and tunnels.
    Supply LION LineStrings with NodeIDFrom, NodeIDTo and TrafDir, plus ZIP
    polygons with five-character zipcode and FDNY borough names. Both frames
    require a CRS. Use the later ISO release date as vintage. Keep both raw
    input vintages locally. See data_custodian.py for a staging example.

    A speed of 20 mph on EPSG:2263 foot lengths is a modeling assumption.
    Only positive common boundary length implies ZIP adjacency. Route from
    the closest node to the polygon representative point in the largest
    strongly connected vehicle component. No inferred water-crossing arcs
    are added. Verify snapped nodes for islands before accepting the input.
    """
    from datetime import date
    from .data_custodian import FIT_END
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    if date.fromisoformat(vintage) > FIT_END:
        raise ValueError("roads vintage must be available by 2021-09-03")
    if polygons.groupby("zipcode").borough.nunique().gt(1).any():
        raise ValueError("resolve cross-borough ZIPs before aggregation")
    arcs, xy = [], {}
    for u, v, direction, geom in lion.to_crs(2263)[
            ["NodeIDFrom", "NodeIDTo", "TrafDir", "geometry"]].itertuples(index=False, name=None):
        if direction not in ("W", "A", "T") or geom.length <= 0:
            continue
        pieces = list(geom.geoms) if geom.geom_type == "MultiLineString" else [geom]
        xy[str(u)] = pieces[0].coords[0][:2]
        xy[str(v)] = pieces[-1].coords[-1][:2]
        arcs.append([str(u), str(v), geom.length * 3600 / (5280 * 20), direction])
    nodes, network = _network(arcs)
    _, labels = connected_components(network, directed=True, connection="strong")
    component = np.bincount(labels).argmax()
    ids = sorted(n for n, i in nodes.items() if labels[i] == component)
    coords = cKDTree([xy[n] for n in ids])
    zips, shapes = {}, {}
    for code, borough, geom in polygons.to_crs(2263).dissolve(by="zipcode").reset_index()[
            ["zipcode", "borough", "geometry"]].itertuples(index=False, name=None):
        point = geom.representative_point()
        _, idx = coords.query([point.x, point.y])
        zips[str(code)] = {"borough": str(borough), "node": ids[idx], "neighbors": []}
        shapes[str(code)] = geom
    for a, b in itertools.combinations(sorted(zips), 2):
        if shapes[a].boundary.intersection(shapes[b].boundary).length > 0:
            zips[a]["neighbors"].append(b)
            zips[b]["neighbors"].append(a)
    return {"vintage": vintage, "zips": zips, "arcs": arcs}
