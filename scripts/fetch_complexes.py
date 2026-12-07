"""M12-A: acquire a data-scale set of drug-like protein–ligand complexes from RCSB.

Queries the RCSB search API for non-polymer entities flagged
``SUBJECT_OF_INVESTIGATION`` (the biologically interesting ligand of an entry,
not buffers/ions/cryoprotectants) within a molecular-weight window, from X-ray
structures at or below a resolution cutoff. Each hit is resolved to its ligand
component id via the data API, drug-likeness-filtered on its CCD *ideal* SDF
(sanitizes, organic elements only, heavy-atom count in range), and — if it
passes — its PDB coordinate file and the CCD ideal SDF are downloaded. A
manifest of ``PDBID:COMP`` pairs is written for the dataset builder (M12-B).

Downloads are treated as untrusted: they go to their own directory, and nothing
from them is executed. Run from the repo root with ``python -I`` so the
interpreter ignores the environment and the download directory for imports.

    python -I scripts/fetch_complexes.py --n 120 --out-dir data/m12/raw \
        --manifest data/m12/manifest.txt

Resumable: already-downloaded PDB/SDF files and manifest entries are reused.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

SEARCH_URL = "https://search.rcsb.org/rcsbsearch/v2/query"
DATA_ENTITY = "https://data.rcsb.org/rest/v1/core/nonpolymer_entity/{entry}/{eid}"
PDB_URL = "https://files.rcsb.org/download/{pdb}.pdb"
SDF_URL = "https://files.rcsb.org/ligands/download/{comp}_ideal.sdf"

# Common non-drug components that can still be flagged subject-of-investigation
# (cofactors, sugars, nucleotides, lipids). The element/size filter catches most
# inorganics; this skips large biological cofactors we don't want to train on.
BLOCKLIST = {"HEM", "HEC", "HEA", "HEB", "SF4", "FES", "FS4", "NAD", "NAP", "FAD",
             "FMN", "ATP", "ADP", "GTP", "GDP", "COA", "NAG", "BMA", "MAN", "GLC",
             "CLR", "PLM", "OLA", "PEG", "PGE", "EDO", "GOL", "DMS", "TRS", "MPD"}
# Elements RDKit may read that our ligand vocabulary models (plus H).
ORGANIC = {"C", "N", "O", "S", "F", "P", "CL", "BR", "I", "B", "H"}


def _get(url: str, *, timeout=30, tries=4, is_json=False):
    """GET with retry/backoff. Returns bytes (or parsed JSON), or None on failure.
    A generic User-Agent is sent; no personal or project data is included."""
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "esp-dti-fetch/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                data = r.read()
            return json.loads(data) if is_json else data
        except urllib.error.HTTPError as e:
            if e.code in (404, 400):
                return None            # missing resource: do not retry
            if k == tries - 1:
                return None
        except Exception:              # noqa: BLE001 - network hiccup, retry
            if k == tries - 1:
                return None
        time.sleep(1.5 * (k + 1))
    return None


def search_entities(n_want, *, resolution, mw_from, mw_to, page=200):
    """Yield non-polymer entity identifiers (e.g. '1ABC_2'), newest-resolved first."""
    start = 0
    seen = 0
    while seen < n_want * 12:          # oversample: most will be filtered out
        query = {
            "query": {"type": "group", "logical_operator": "and", "nodes": [
                {"type": "terminal", "service": "text", "parameters": {
                    "attribute": "rcsb_nonpolymer_entity_annotation.type",
                    "operator": "exact_match", "value": "SUBJECT_OF_INVESTIGATION"}},
                {"type": "terminal", "service": "text", "parameters": {
                    "attribute": "exptl.method", "operator": "exact_match",
                    "value": "X-RAY DIFFRACTION"}},
                {"type": "terminal", "service": "text", "parameters": {
                    "attribute": "rcsb_entry_info.resolution_combined",
                    "operator": "less_or_equal", "value": resolution}},
                {"type": "terminal", "service": "text", "parameters": {
                    "attribute": "chem_comp.formula_weight", "operator": "range",
                    "value": {"from": mw_from, "to": mw_to}}},
            ]},
            "return_type": "non_polymer_entity",
            "request_options": {
                "paginate": {"start": start, "rows": page},
                "results_content_type": ["experimental"],
                "sort": [{"sort_by": "rcsb_entry_info.resolution_combined",
                          "direction": "asc"}]},
        }
        url = SEARCH_URL + "?" + urllib.parse.urlencode(
            {"json": json.dumps(query, separators=(",", ":"))})
        res = _get(url, is_json=True)
        if not res or not res.get("result_set"):
            return
        for row in res["result_set"]:
            seen += 1
            yield row["identifier"]
        start += page
        time.sleep(0.2)


def comp_id_for(entity_id):
    entry, eid = entity_id.split("_", 1)
    d = _get(DATA_ENTITY.format(entry=entry, eid=eid), is_json=True)
    if not d:
        return entry, None
    return entry, (d.get("pdbx_entity_nonpoly") or {}).get("comp_id")


def drug_like_sdf(sdf_bytes, *, min_heavy, max_heavy):
    """True iff the CCD ideal SDF is a sanitizable organic molecule in size range."""
    from rdkit import Chem
    from rdkit.Chem import AllChem  # noqa: F401 - registers parsers
    try:
        mol = Chem.MolFromMolBlock(sdf_bytes.decode("utf-8", "replace"),
                                   sanitize=True, removeHs=True)
    except Exception:  # noqa: BLE001
        return False
    if mol is None:
        return False
    elems = {a.GetSymbol().upper() for a in mol.GetAtoms()}
    if not elems <= ORGANIC or "C" not in elems:
        return False
    nheavy = mol.GetNumHeavyAtoms()
    return min_heavy <= nheavy <= max_heavy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=120, help="target accepted complexes")
    ap.add_argument("--resolution", type=float, default=2.2)
    ap.add_argument("--mw-from", type=float, default=250.0)
    ap.add_argument("--mw-to", type=float, default=600.0)
    ap.add_argument("--min-heavy", type=int, default=14)
    ap.add_argument("--max-heavy", type=int, default=60)
    ap.add_argument("--max-per-ligand", type=int, default=2,
                    help="cap entries sharing one ligand comp_id (diversity)")
    ap.add_argument("--out-dir", default="data/m12/raw")
    ap.add_argument("--manifest", default="data/m12/manifest.txt")
    args = ap.parse_args()

    raw = Path(args.out_dir)
    pdb_dir, sdf_dir = raw / "pdb", raw / "sdf"
    pdb_dir.mkdir(parents=True, exist_ok=True)
    sdf_dir.mkdir(parents=True, exist_ok=True)
    man_path = Path(args.manifest)
    man_path.parent.mkdir(parents=True, exist_ok=True)

    accepted: dict[str, str] = {}      # pdb_id -> comp_id
    if man_path.exists():
        for line in man_path.read_text().splitlines():
            if ":" in line:
                p, c = line.strip().split(":", 1)
                accepted[p.upper()] = c.upper()
        print(f"resuming: {len(accepted)} already in manifest")

    per_lig: dict[str, int] = {}
    for c in accepted.values():
        per_lig[c] = per_lig.get(c, 0) + 1

    sdf_cache: dict[str, bool] = {}    # comp_id -> drug_like
    tried = 0
    for ent in search_entities(args.n, resolution=args.resolution,
                               mw_from=args.mw_from, mw_to=args.mw_to):
        if len(accepted) >= args.n:
            break
        tried += 1
        entry, comp = comp_id_for(ent)
        if not comp:
            continue
        comp = comp.upper()
        entry = entry.upper()
        if entry in accepted or comp in BLOCKLIST:
            continue
        if per_lig.get(comp, 0) >= args.max_per_ligand:
            continue

        # --- ligand CCD ideal SDF: fetch (cache by comp) + drug-like filter ---
        sdf_path = sdf_dir / f"{comp}_ideal.sdf"
        if comp in sdf_cache and not sdf_cache[comp]:
            continue
        if sdf_path.exists():
            sdf_bytes = sdf_path.read_bytes()
        else:
            sdf_bytes = _get(SDF_URL.format(comp=comp))
            if sdf_bytes is None:
                sdf_cache[comp] = False
                continue
        ok = sdf_cache.get(comp)
        if ok is None:
            ok = drug_like_sdf(sdf_bytes, min_heavy=args.min_heavy,
                               max_heavy=args.max_heavy)
            sdf_cache[comp] = ok
        if not ok:
            continue

        # --- entry PDB coordinates (skip entries with no legacy PDB file) ---
        pdb_path = pdb_dir / f"{entry}.pdb"
        if not pdb_path.exists():
            pdb_bytes = _get(PDB_URL.format(pdb=entry))
            if pdb_bytes is None:
                continue
            pdb_path.write_bytes(pdb_bytes)
        if not sdf_path.exists():
            sdf_path.write_bytes(sdf_bytes)

        accepted[entry] = comp
        per_lig[comp] = per_lig.get(comp, 0) + 1
        man_path.write_text("\n".join(f"{p}:{c}" for p, c in sorted(accepted.items())) + "\n")
        print(f"  [{len(accepted):3d}/{args.n}] {entry}:{comp}  "
              f"(tried {tried}, ligands {len(per_lig)})", flush=True)
        time.sleep(0.15)

    print(f"\ndone: {len(accepted)} complexes, {len(per_lig)} distinct ligands "
          f"(tried {tried} entities). manifest -> {man_path}")
    if len(accepted) < args.n:
        print("note: fewer than requested — widen --resolution/--mw or raise --max-per-ligand",
              file=sys.stderr)


if __name__ == "__main__":
    main()
