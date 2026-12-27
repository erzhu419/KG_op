#!/usr/bin/env python3
"""Stage the NYC EMS road proxy in a local data directory outside Git.

    python3 scripts/prepare_ems_roads.py --output-dir ~/.cache/metaprior_ems_data

Use --dry-run to inspect the pinned inputs without network or filesystem writes.
Staging requires GeoPandas, Pyogrio with GDAL OpenFileGDB, Shapely and SciPy.
The pinned ZIP is read directly via GDAL, with no extraction or ogr2ogr step.
Rerun after interruption to resume downloads. The GIS inputs are independent
of CAD records, workload aggregation and any simulation origins.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
import urllib.error
import urllib.request


VINTAGE = "2021-08-31"
# SHA-256 of the two official exports, including the original ZIP container.
SOURCES = {
    "lion": {
        "file": "nyclion_21c.zip",
        "url": "https://www.nyc.gov/assets/planning/download/zip/data-maps/open-data/nyclion_21c.zip",
        "sha256": "d459c593fa429a6dcf0876207c5469827d11a31916d54fa6949be1bdd6bbf391",
        "http_last_modified_utc": "2021-08-16T17:30:57Z",
        "vintage": VINTAGE,
    },
    "modzcta": {
        "file": "modzcta.geojson",
        "url": "https://data.cityofnewyork.us/api/geospatial/pri4-ifjk?method=export&format=GeoJSON",
        "sha256": "281a1d375e86da650b5d4e2bd332b231267d73c996c60673ad968e162d758411",
        "catalog": "https://data.cityofnewyork.us/d/pri4-ifjk",
        "data_last_updated": "2020-05-13",
        "vintage": "2020-05-19",  # date made public
    },
}
# Exact FDNY CAD borough names (76xm-jjuj, 2021-01-01). The custodian
# uses these as lookup keys when an incident lacks a mapped ZIP.
BOROUGHS = {1: "MANHATTAN", 2: "BRONX", 3: "BROOKLYN", 4: "QUEENS",
            5: "RICHMOND / STATEN ISLAND"}
ROADBED = "RB_Layer IN ('R', 'B') AND TrafDir IN ('W', 'A', 'T')"


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download(url, path, sha256):
    """Verify existing bytes before reuse and new bytes before publication."""
    if path.exists():
        if _sha256(path) != sha256:
            raise ValueError(f"cached SHA-256 mismatch for {path}")
        return
    part = path.with_name(path.name + ".part")
    offset = part.stat().st_size if part.exists() else 0
    if offset and _sha256(part) == sha256:
        part.replace(path)
        return
    headers = {"User-Agent": "Mozilla/5.0 (compatible; NYC-research/1.0)"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    try:
        response = urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=120)
    except urllib.error.HTTPError as exc:
        if not offset or exc.code != 416:
            raise
        # A stale partial file can exceed the length of the pinned object.
        headers.pop("Range")
        offset = 0
        response = urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=120)
    with response:
        if response.status == 206:
            value = response.headers.get("Content-Range", "")
            if not re.fullmatch(rf"bytes {offset}-[0-9]+/[0-9]+", value):
                raise ValueError(f"unexpected Content-Range for {path}: {value}")
        elif response.status == 200:
            offset = 0  # server ignored the range, so restart rather than concatenate
        else:
            raise ValueError(f"unexpected HTTP status {response.status} for {url}")
        with part.open("ab" if offset else "wb") as stream:
            shutil.copyfileobj(response, stream, length=1 << 20)
    if _sha256(part) != sha256:
        raise ValueError(f"download SHA-256 mismatch for {part}")
    part.replace(path)


def borough_for_zip(code: str) -> str:
    """Fallback only for NYC MODZCTAs lacking a LION street-side match."""
    prefixes = {1: ("100", "101", "102"), 2: ("104",), 3: ("112",),
                4: ("110", "111", "113", "114", "116"), 5: ("103",)}
    if re.fullmatch("[0-9]{5}", code):
        for borough, group in prefixes.items():
            if code.startswith(group):
                return BOROUGHS[borough]
    raise ValueError(f"unresolved NYC ZIP {code!r}")


def _polygons(areas, lion):
    """Resolve one borough per populated area without consulting incident data."""
    votes = defaultdict(Counter)
    for side in ("L", "R"):
        pairs = lion[[side + "Zip", side + "Boro"]].dropna()
        for code, number in pairs.itertuples(index=False, name=None):
            if number in BOROUGHS:
                votes[str(code).strip()][int(number)] += 1

    # The 99999 feature is a citywide collection of unpopulated fragments.
    # Treating it as a single ZIP would connect unrelated neighborhoods.
    sentinel = areas.modzcta.eq("99999")
    if not areas.loc[sentinel, "pop_est"].astype(float).eq(0).all():
        raise ValueError("unexpected population in MODZCTA 99999")
    frame = areas.loc[~sentinel, ["modzcta", "geometry"]].rename(columns={"modzcta": "zipcode"})
    if (not frame.zipcode.str.fullmatch("[0-9]{5}", na=False).all() or
            frame.zipcode.duplicated().any() or frame.is_empty.any() or not frame.is_valid.all()):
        raise ValueError("invalid MODZCTA geometry or area identifier")
    audit = dict(excluded_unpopulated=int(sentinel.sum()), cross_borough={}, prefix_fallback=[])
    assignments = {}
    for code in sorted(frame.zipcode):
        counts = votes[code]
        if counts:
            winner = min(counts, key=lambda i: (-counts[i], i))
            assignments[code] = BOROUGHS[winner]
            if len(counts) > 1:
                audit["cross_borough"][code] = {BOROUGHS[i]: n for i, n in counts.items()}
        else:
            assignments[code] = borough_for_zip(code)
            audit["prefix_fallback"].append(code)
    frame["borough"] = frame.zipcode.map(assignments)
    audit["borough_counts"] = dict(Counter(frame.borough))
    return frame, audit


def _write_json(path, document):
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w") as stream:
        json.dump(document, stream, allow_nan=False, sort_keys=True)
    tmp.replace(path)


def stage(output_dir):
    output_dir = output_dir.expanduser().resolve()
    cache = (output_dir / "gis").resolve()
    for target in (output_dir, cache):
        if any((p / ".git").is_file() or (p / ".git" / "HEAD").is_file()
               for p in (target, *target.parents)):
            raise ValueError("Choose an output directory and GIS cache outside Git worktrees")
    try:
        import geopandas as gpd
        import pyogrio
        import shapely
    except ImportError as exc:
        raise RuntimeError("Install geopandas, pyogrio, shapely and scipy to prepare roads") from exc
    if "OpenFileGDB" not in pyogrio.list_drivers():
        raise RuntimeError("Pyogrio requires a GDAL build with OpenFileGDB support")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from metaprior_ems.geography import prepare_roads, road_matrix

    cache.mkdir(parents=True, exist_ok=True)
    for source in SOURCES.values():
        _download(source["url"], cache / source["file"], source["sha256"])
    archive = (cache / SOURCES["lion"]["file"]).resolve()
    gdb = f"/vsizip/{archive}/lion/lion.gdb"
    # OpenFileGDB needs both WHERE fields in the projected columns.
    lion = gpd.read_file(gdb, engine="pyogrio", layer="lion", where=ROADBED,
                         columns=["NodeIDFrom", "NodeIDTo", "RB_Layer", "TrafDir", "LZip", "RZip",
                                  "LBoro", "RBoro"])
    areas = gpd.read_file(cache / SOURCES["modzcta"]["file"], engine="pyogrio")
    polygons, audit = _polygons(areas, lion)
    roads = prepare_roads(lion, polygons, vintage=VINTAGE)
    # Exercise the actual 24-zone partition and directed paths without CAD data.
    road_matrix(roads, {})
    nodes = gpd.read_file(gdb, engine="pyogrio", layer="node", columns=["NODEID"])
    locations = nodes.set_index("NODEID").to_crs(2263).geometry
    outside = {}
    for code, geom in polygons.set_index("zipcode").to_crs(2263).geometry.items():
        # The node layer stores integer IDs, the lion layer padded strings.
        point = locations.loc[int(roads["zips"][code]["node"])]
        if not geom.covers(point):
            outside[code] = geom.distance(point)
    path = output_dir / "roads.json"
    _write_json(path, roads)
    manifest = dict(vintage=VINTAGE, sources=SOURCES, roadbed_filter=ROADBED,
                    borough_rule="most LION street sides by ZIP, lowest borough code on ties, "
                                 "then NYC prefix if missing",
                    modzcta=audit, outside_snap_feet=outside, road_count=len(roads["arcs"]),
                    zip_count=len(roads["zips"]), roads_sha256=_sha256(path),
                    versions=dict(geopandas=gpd.__version__, pyogrio=pyogrio.__version__,
                                  shapely=shapely.__version__))
    _write_json(output_dir / "roads_manifest.json", manifest)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--dry-run", action="store_true", help="show plan without writing or fetching")
    args = parser.parse_args(argv)
    if args.dry_run:
        result = dict(vintage=VINTAGE, sources=SOURCES, output_dir=str(args.output_dir),
                      outputs=["roads.json", "roads_manifest.json"], roadbed_filter=ROADBED)
    else:
        result = stage(args.output_dir)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
