# FusionCLIP: dataset wrapper that supplies a full-protein AA sequence for each
# sample by looking up the PDB ID in a precomputed mapping, with a fallback to
# the pocket residue sequence when the ID is absent from the map.

import pickle
from functools import lru_cache

from unicore.data import BaseWrapperDataset

THREE_TO_ONE = {
    'ALA': 'A', 'ARG': 'R', 'ASN': 'N', 'ASP': 'D', 'CYS': 'C',
    'GLN': 'Q', 'GLU': 'E', 'GLY': 'G', 'HIS': 'H', 'ILE': 'I',
    'LEU': 'L', 'LYS': 'K', 'MET': 'M', 'PHE': 'F', 'PRO': 'P',
    'SER': 'S', 'THR': 'T', 'TRP': 'W', 'TYR': 'Y', 'VAL': 'V',
    'HSD': 'H', 'HSE': 'H', 'HSP': 'H',
    'MSE': 'M', 'SEP': 'S', 'TPO': 'T', 'CSO': 'C', 'PTR': 'Y',
    'HYP': 'P', 'LYZ': 'K',
}


def _residues_to_seq(residue_list):
    """Convert a per-atom 3-letter residue list to a space-separated 1-letter sequence."""
    seq = []
    prev = None
    for r in residue_list:
        if r != prev:
            seq.append(THREE_TO_ONE.get(r.upper(), 'X'))
            prev = r
    return ' '.join(seq)


class PdbSeqDataset(BaseWrapperDataset):
    """Return a space-separated single-letter amino-acid sequence for each
    sample, suitable for ProtBERT tokenization.

    For each sample the dataset:
      1. Reads the 4-letter PDB ID from ``pocket_id_dataset``.
      2. If found in the precomputed ``seq_map`` (loaded from ``seq_map_path``),
         returns the full canonical protein sequence from the PDB SEQRES records.
      3. Otherwise falls back to extracting a pocket-residue sequence from
         ``residue_fallback_dataset`` (list of 3-letter codes per atom).

    Args:
        pocket_id_dataset:      dataset yielding PDB ID strings (e.g. '4wq2').
        residue_fallback_dataset: dataset yielding per-atom 3-letter residue
                                  code lists (same index space), used when the
                                  PDB ID is not in the map.
        seq_map_path:           path to a pickle file ``{pdb_id: seq_str}``.
                                If None or the file is missing, always falls
                                back to the pocket residue sequence.
    """

    def __init__(self, pocket_id_dataset, residue_fallback_dataset, seq_map_path=None):
        super().__init__(pocket_id_dataset)   # self.dataset = pocket_id_dataset
        self.residue_fallback = residue_fallback_dataset
        self.seq_map_path = seq_map_path
        self._seq_map = None   # lazy-loaded on first access

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _load_map(self):
        if self._seq_map is not None:
            return self._seq_map
        if self.seq_map_path is None:
            self._seq_map = {}
            return self._seq_map
        try:
            with open(self.seq_map_path, 'rb') as f:
                self._seq_map = pickle.load(f)
            print(f'[PdbSeqDataset] Loaded {len(self._seq_map)} sequences from {self.seq_map_path}')
        except (OSError, pickle.UnpicklingError) as e:
            print(f'[PdbSeqDataset] Could not load seq map ({e}); using pocket-residue fallback.')
            self._seq_map = {}
        return self._seq_map

    # ------------------------------------------------------------------
    # BaseWrapperDataset interface
    # ------------------------------------------------------------------

    @lru_cache(maxsize=16)
    def __getitem__(self, idx):
        pdb_id = self.dataset[idx]
        seq_map = self._load_map()
        if pdb_id in seq_map:
            return seq_map[pdb_id]
        # Fallback: build sequence from pocket residue atoms.
        # Some records lack the 'residue' key; return a single unknown-residue
        # placeholder so ProtBERT still gets a valid (if uninformative) sequence.
        try:
            return _residues_to_seq(self.residue_fallback[idx])
        except (KeyError, TypeError):
            return 'X'
