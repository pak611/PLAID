# FusionCLIP: dataset wrapper that converts per-atom 3-letter residue codes
# to a space-separated single-letter amino acid sequence string suitable for
# ProtBERT tokenization (e.g. "M A T K L V ...").

from functools import lru_cache
from unicore.data import BaseWrapperDataset

THREE_TO_ONE = {
    'ALA': 'A', 'ARG': 'R', 'ASN': 'N', 'ASP': 'D', 'CYS': 'C',
    'GLN': 'Q', 'GLU': 'E', 'GLY': 'G', 'HIS': 'H', 'ILE': 'I',
    'LEU': 'L', 'LYS': 'K', 'MET': 'M', 'PHE': 'F', 'PRO': 'P',
    'SER': 'S', 'THR': 'T', 'TRP': 'W', 'TYR': 'Y', 'VAL': 'V',
    # common non-standard / modified residues
    'HSD': 'H', 'HSE': 'H', 'HSP': 'H',
    'MSE': 'M', 'SEP': 'S', 'TPO': 'T', 'CSO': 'C', 'PTR': 'Y',
}


class ResidueToSeqDataset(BaseWrapperDataset):
    """Convert a per-atom list of 3-letter residue codes into a
    space-separated single-letter amino acid sequence string for ProtBERT.

    Consecutive atoms belonging to the same residue type are collapsed to
    one residue token (approximate; does not distinguish two immediately
    adjacent residues of the same type).

    Unknown residue codes are mapped to 'X'.
    """

    @lru_cache(maxsize=16)
    def __getitem__(self, idx):
        residue_list = self.dataset[idx]  # list[str] of 3-letter codes
        seq = []
        prev = None
        for r in residue_list:
            if r != prev:
                seq.append(THREE_TO_ONE.get(r.upper(), 'X'))
                prev = r
        return ' '.join(seq)
