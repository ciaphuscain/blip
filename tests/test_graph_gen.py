"""BG-gate tests: pocket-conditioned autoregressive molecular GRAPH generation.

Covers the connectivity fix's guarantees that must hold BY CONSTRUCTION, not by
training luck: BFS ordering gives every atom an earlier neighbour; sampled graphs
are a single connected component; no atom exceeds its max valence; sampling is
reproducible; checkpoints reproduce samples bit-for-bit; and sampled graphs decode
through the RDKit bond decoder. Self-contained: synthetic ligands from SMILES."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("rdkit")

from esp_dti.dti_gen.bonds import bond_matrix_from_mol, decode_with_bonds
from esp_dti.dti_gen.graph_gen import (
    GEN_ELEMENTS,
    N_GEN,
    STOP,
    GraphGenConfig,
    GraphGenerator,
    bfs_order,
)
from esp_dti.dti_gen.represent import LIGAND_ELEMENTS, MAX_VALENCE, GenExample


def _mol_with_coords(smiles, seed=1):
    from rdkit import Chem
    from rdkit.Chem import AllChem
    m = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(m, randomSeed=seed)
    AllChem.MMFFOptimizeMolecule(m)
    return Chem.RemoveHs(m)


def _synth(smiles, mp=16, seed=0):
    from rdkit import Chem
    mol = _mol_with_coords(smiles, seed=seed)
    coords, types, bm = bond_matrix_from_mol(mol)
    r = np.random.default_rng(seed)
    pcoords = coords.mean(0) + r.normal(0, 5, (mp, 3))
    return GenExample(f"PDB{seed}", types, coords, r.integers(1, 5, mp), pcoords,
                      np.zeros(3), smiles=Chem.MolToSmiles(mol), bond_types=bm)


_SMILES = ["c1ccccc1", "CCO", "CC(=O)Nc1ccc(O)cc1", "c1ccncc1", "CC(C)Cc1ccccc1"]


def _connected(bm):
    n = bm.shape[0]
    if n == 0:
        return False
    adj = [np.nonzero(bm[i] > 0)[0].tolist() for i in range(n)]
    seen, stack = {0}, [0]
    while stack:
        u = stack.pop()
        for v in adj[u]:
            if v not in seen:
                seen.add(v)
                stack.append(v)
    return len(seen) == n


# ---- vocabulary invariants ----

def test_gen_vocab_excludes_unk_and_stop_index():
    assert GEN_ELEMENTS == LIGAND_ELEMENTS[1:]
    assert "UNK" not in GEN_ELEMENTS
    assert N_GEN == len(LIGAND_ELEMENTS) - 1
    assert STOP == N_GEN  # element head has N_GEN + 1 classes; STOP is the last


# ---- BFS ordering: every non-root node has an earlier neighbour ----

def test_bfs_order_every_node_has_earlier_neighbour():
    ex = _synth("CC(=O)Nc1ccc(O)cc1", seed=3)
    bm = np.asarray(ex.bond_types)
    order = bfs_order(bm)
    assert len(order) >= 1
    pos = {node: i for i, node in enumerate(order)}
    for i, node in enumerate(order[1:], start=1):
        nbrs = np.nonzero(bm[node] > 0)[0]
        earlier = [n for n in nbrs if n in pos and pos[n] < i]
        assert earlier, f"node {node} at step {i} has no earlier neighbour"


def test_bfs_order_returns_largest_component():
    # two disjoint edges; BFS should return the 2-node component, not a singleton
    bm = np.zeros((4, 4), dtype=int)
    bm[0, 1] = bm[1, 0] = 1
    bm[2, 3] = bm[3, 2] = 1
    order = bfs_order(bm)
    assert len(order) == 2


# ---- training reduces loss ----

def test_training_reduces_loss():
    train = [_synth(s, seed=i) for i, s in enumerate(_SMILES)]
    gg = GraphGenerator(GraphGenConfig(epochs=25, d_model=32, device="cpu", seed=0))
    hist = gg.train(train)
    assert hist[-1]["loss"] < hist[0]["loss"], hist


# ---- the central guarantee: sampled graphs are connected by construction ----

def test_sampled_graphs_are_connected():
    train = [_synth(s, seed=i) for i, s in enumerate(_SMILES)]
    gg = GraphGenerator(GraphGenConfig(epochs=20, d_model=32, device="cpu", seed=0))
    gg.train(train)
    n_conn = 0
    for i, ex in enumerate(train):
        type_idx, bm = gg.sample(ex, seed=10 + i)
        if len(type_idx) >= 2:  # a 0/1-atom molecule is trivially (non-)connected
            assert _connected(bm), f"sample {i} fragmented"
            n_conn += 1
    assert n_conn >= 1  # at least some multi-atom molecules were produced


# ---- valence is never exceeded in a sampled graph ----

def test_sampled_graphs_respect_valence():
    train = [_synth(s, seed=i) for i, s in enumerate(_SMILES)]
    gg = GraphGenerator(GraphGenConfig(epochs=20, d_model=32, device="cpu", seed=1))
    gg.train(train)
    bond_order_val = {0: 0, 1: 1, 2: 2, 3: 3, 4: 2}
    for i, ex in enumerate(train):
        type_idx, bm = gg.sample(ex, seed=20 + i)
        for a in range(len(type_idx)):
            sym = LIGAND_ELEMENTS[int(type_idx[a])]
            used = sum(bond_order_val[int(bm[a, b])] for b in range(len(type_idx)))
            assert used <= MAX_VALENCE.get(sym, 4), f"atom {a} ({sym}) valence {used}"


# ---- reproducibility ----

def test_sampling_is_reproducible():
    train = [_synth(s, seed=i) for i, s in enumerate(_SMILES)]
    gg = GraphGenerator(GraphGenConfig(epochs=10, d_model=32, device="cpu", seed=0))
    gg.train(train)
    a = gg.sample(train[0], seed=42)
    b = gg.sample(train[0], seed=42)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


# ---- sampled graphs decode through the RDKit bond decoder ----

def test_sampled_graph_decodes():
    train = [_synth(s, seed=i) for i, s in enumerate(_SMILES)]
    gg = GraphGenerator(GraphGenConfig(epochs=20, d_model=32, device="cpu", seed=0))
    gg.train(train)
    type_idx, bm = gg.sample(train[0], seed=5)
    mol, flags = decode_with_bonds(
        type_idx, np.zeros((len(type_idx), 3)), bm,
        sanitize=True, valence_aware=False, largest_fragment=True,
    )
    # decoder must not raise and must report what it did; mol may be None only
    # with an explicit failure flag (honest failure, never a silent drop)
    assert isinstance(flags, list) and flags
    if mol is None:
        assert any(f.startswith("sanitize_failed") or f == "no_valid_atoms"
                   for f in flags)


# ---- end-to-end graph -> 3D conformer ----

def test_sample_3d_conformer_or_honest_failure():
    train = [_synth(s, seed=i) for i, s in enumerate(_SMILES)]
    gg = GraphGenerator(GraphGenConfig(epochs=20, d_model=32, device="cpu", seed=0))
    gg.train(train)
    got_a_conformer = False
    for i, ex in enumerate(train):
        mol, flags = gg.sample_3d(ex, seed=30 + i, optimize=False)
        assert isinstance(flags, list) and flags
        if mol is not None and mol.GetNumConformers() > 0:
            # a produced conformer must be labelled, and placed, not docked
            assert "etkdg_3d" in flags
            assert "centred_on_pocket_centroid" in flags
            got_a_conformer = True
        else:
            # failure is allowed but must be explicit, never a silent drop
            assert any(f in ("graph_invalid_no_3d", "etkdg_embed_failed_2d_only")
                       for f in flags)
    assert got_a_conformer  # at least one small molecule embeds


# ---- checkpoint reproduces samples ----

def test_checkpoint_roundtrip_reproduces_samples(tmp_path):
    train = [_synth(s, seed=i) for i, s in enumerate(_SMILES)]
    gg = GraphGenerator(GraphGenConfig(epochs=10, d_model=32, device="cpu", seed=0))
    gg.train(train)
    p = tmp_path / "gg.pt"
    gg.save(p)
    before = gg.sample(train[1], seed=99)
    gg2 = GraphGenerator.load(p)
    after = gg2.sample(train[1], seed=99)
    assert np.array_equal(before[0], after[0]) and np.array_equal(before[1], after[1])


def test_device_resolution_cpu():
    gg = GraphGenerator(GraphGenConfig(epochs=1, d_model=16, device="cpu"))
    assert gg.device == "cpu"
