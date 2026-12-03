import copy
import re
import torch
import numpy as np
from Bio.PDB import NeighborSearch, PDBParser
from Bio.PDB.Polypeptide import is_aa
from Bio.SeqUtils import seq1

alphabet = '-ACDEFGHIKLMNPQRSTVWY'

_COLON_MUT_RE = re.compile(r'^([A-Za-z0-9]+):([A-Za-z\-])(-?\d+)([A-Za-z]?)([A-Za-z\-])$')
_STD_MUT_RE = re.compile(r'^([A-Za-z\-])([A-Za-z0-9])(-?\d+)([A-Za-z]?)([A-Za-z\-])$')


def parse_single_mutation(snp: str):
    """Parse a single mutation token into (ori_aa, chain, pos, icode, mut_aa).

    Supports both standard format (e.g. 'FA25L', 'FA25AL') and colon format
    used in benchmark CSVs (e.g. 'C:D101A', 'C:D101AA').
    """
    token = snp.strip()
    m = _COLON_MUT_RE.match(token)
    if m:
        chain, ori_aa, pos_str, icode, mut_aa = m.groups()
        return ori_aa.upper(), chain, int(pos_str), icode.upper(), mut_aa.upper()

    m = _STD_MUT_RE.match(token)
    if m:
        ori_aa, chain, pos_str, icode, mut_aa = m.groups()
        return ori_aa.upper(), chain, int(pos_str), icode.upper(), mut_aa.upper()

    raise ValueError(
        f"Invalid mutation format '{token}'. Expected e.g. 'FA25L' or 'A:F25L'."
    )


def parse_chains_info(chains_info: str):
    """Validate and split 'AB_AG' chains string into (ab_chains, ag_chains)."""
    if not chains_info or '_' not in chains_info:
        raise ValueError(
            f"Invalid chains specification '{chains_info}'. Expected format '<AntibodyChains>_<AntigenChains>', e.g. 'A_B' or 'HL_A'."
        )
    parts = chains_info.split('_')
    if len(parts) != 2 or not parts[0] or not parts[1]:
        raise ValueError(
            f"Invalid chains specification '{chains_info}'. Expected format '<AntibodyChains>_<AntigenChains>', e.g. 'A_B' or 'HL_A'."
        )
    return parts[0], parts[1]

class MutationMismatchError(Exception):
    pass

class Proteins():

    def __init__(self, pdb_dir, chains_info, radius = 5.0):
        self.radius = radius
        parser = PDBParser(QUIET=True)
        try: model = parser.get_structure('structure', pdb_dir)[0]
        except Exception as e:
            print('pdb structure cannot be parsed, please check the input file.')
            raise
        self.complex = self.make_protein(model, chains_info)

    def get_valided_res(self, chain):

        chain_name = str(chain.get_id())
        seq_index = []
        residues = []

        for residue in chain:

            if is_aa(residue.get_resname(), standard=True):
                index = int(residue.get_id()[1])
                if index not in seq_index: seq_index.append(index)      # ensure the uniqueness and continuity of the sequence
                residues.append(residue)
            else:
                seq_index.append(0)

        return chain_name, seq_index, residues

    def select_interface(self, ligand, ns):

        residue_selected = []
        for chain in ligand:
            for residue in chain:
                for atom in residue:
                    neighbors = ns.search(atom.coord, self.radius, level='R')
                    for neighbor in neighbors:
                        num = int(neighbor.get_id()[1])
                        residue_selected.append(num)
        
        residue_selected = sorted(set(residue_selected))

        return residue_selected
    
    def form_seq_coords(self, chain_dict):

        residues = chain_dict['residues']
        residues_icode = []
        res_dict = {}
        backbone_atom = ['N', 'CA', 'C', 'O']
        for residue in residues:
            index = int(residue.get_id()[1])
            icode = residue.get_id()[2]

            if icode != ' ':
                residues_icode.append(residue)
                continue

            res_dict[index] = {}
            res_dict[index]['aa_one'] = seq1(residue.get_resname(), custom_map={"UNK": "X"})

            b_factor = 0.0
            if 'CA' in residue:
                b_factor = residue['CA'].get_bfactor()
            elif len(residue.get_list()) > 0:
                b_factor = residue.get_list()[0].get_bfactor()
            res_dict[index]['b_factor'] = round(b_factor, 3)

            for atom in backbone_atom:
                if atom in residue:
                    coord = residue[atom].get_coord().tolist()
                    res_dict[index][atom] = [round(num,3) for num in coord]
                else:
                    res_dict[index][atom] = [0.0, 0.0, 0.0]
        
        
        seq_index = chain_dict['seq_index']
        chain_seq = ""
        coord_dict = {key: [] for key in backbone_atom}
        b_factors = []
        for index in seq_index:
            if index in res_dict: 
                chain_seq += res_dict[index]['aa_one']
                for key in coord_dict: coord_dict[key].append(res_dict[index][key])
                b_factors.append(res_dict[index]['b_factor'])
            else: 
                chain_seq += '-'
                for key in coord_dict: coord_dict[key].append([0,0,0])
                b_factors.append(0.0)
        
        return chain_seq, coord_dict, b_factors, residues_icode
    
    def trim_proteins(self, structure):

        for chain in structure:
            if chain == 'flag': continue
            start_index = (structure[chain]['mask'] != 0).nonzero()[0].item()
            end_index = (structure[chain]['mask'] != 0).nonzero(as_tuple=False).max().item()
            if end_index - start_index + 1 == len(structure[chain]['mask']): continue
            for key in structure[chain]:
                if key == 'coords':
                    for atom in structure[chain][key]: 
                        structure[chain][key][atom] = structure[chain][key][atom][start_index:end_index+1]
                elif key == 'residues_icode': continue
                elif key == 'b_factors':
                    structure[chain][key] = structure[chain][key][start_index:end_index+1]
                else: 
                    structure[chain][key] = structure[chain][key][start_index:end_index+1]
                    
        return structure

    def form_resicode_dict(self, res_icode):

        backbone_atom = ['N', 'CA', 'C', 'O']
        icode_dict = {}

        for residue in res_icode:
            coords = {}
            index = int(residue.get_id()[1])
            if index not in icode_dict: icode_dict[index] = {}
            icode = residue.get_id()[2]
            if icode not in icode_dict[index]: icode_dict[index][icode] = {}
            aa_name = seq1(residue.get_resname(), custom_map={"UNK": "X"})
            for atom in backbone_atom:
                if atom in residue:
                    coord = residue[atom].get_coord().tolist()
                    coords[atom] = [round(num,3) for num in coord]
                else:
                    coords[atom] = [0.0, 0.0, 0.0]

            icode_dict[index][icode]['aa_name'] = aa_name
            icode_dict[index][icode]['coords'] = coords
            # icode_dict[index][icode]['icode'] = icode

        return icode_dict
    
    def make_protein(self, model, chains_info):
        ab_chains, ag_chains = parse_chains_info(chains_info)
        requested_chains = set(ab_chains) | set(ag_chains)

        # Filter the standard residues and generate mask
        protein = {}
        available_chains = [str(c.get_id()) for c in model]
        for chain in model:
            chain_name, seq_index, residues = self.get_valided_res(chain)
            if chain_name not in requested_chains: continue    # excluding chains of non-antibody or non-antigen
            mask = torch.zeros(len(seq_index))
            # print('length:', len(seq_index))
            standard_aa_indices = torch.tensor(seq_index).nonzero().squeeze()
            if standard_aa_indices.numel() == 0:
                continue
            mask[standard_aa_indices] = 1
            # print("mask:", mask)
            protein[chain_name] = {}
            protein[chain_name]['seq_index'] = seq_index
            protein[chain_name]['residues'] = residues
            protein[chain_name]['mask'] = mask

        missing_chains = sorted(requested_chains - set(protein.keys()))
        if missing_chains:
            raise ValueError(
                f"Requested chain(s) {', '.join(missing_chains)} not found (or have no standard residues) in PDB. "
                f"Available chains: {', '.join(available_chains)}"
            )

        # Identify interaction regions
        for chain in protein:
            ns = NeighborSearch([atom for residue in protein[chain]['residues'] for atom in residue.get_atoms()])
            if chain in ab_chains:
                ligands = [protein[x]['residues'] for x in ag_chains]
            else:
                ligands = [protein[x]['residues'] for x in ab_chains]
            interface = self.select_interface(ligands, ns)
            for site in interface:
                if site in protein[chain]['seq_index']:
                    index = protein[chain]['seq_index'].index(site)
                    protein[chain]['mask'][index] += 1
            # genertate sequences and coordinates
            protein[chain]['sequence'], protein[chain]['coords'], protein[chain]['b_factors'], residues_icode = self.form_seq_coords(protein[chain])
            if residues_icode != []: protein[chain]['residues_icode'] = self.form_resicode_dict(residues_icode)

        # Keep residues for structural context calculations later
        # for chain in protein: 
        #     if chain == 'flag': continue
        #     del protein[chain]['residues']
        
        protein = self.trim_proteins(protein)   # Trim non-standard residues at the head and tail
        for chain in protein:
            if isinstance(protein[chain]['mask'], torch.Tensor): protein[chain]['mask'] = protein[chain]['mask'].tolist()

        return protein

    def get_structural_context(self, chain_id, pos, chains_info):
        if chain_id not in self.complex:
            return None
            
        ab_chains, ag_chains = parse_chains_info(chains_info)
        
        is_ab = chain_id in ab_chains
        target_chains = ag_chains if is_ab else ab_chains
        
        chain_data = self.complex[chain_id]
        if pos not in chain_data['seq_index']:
            return None
            
        idx = chain_data['seq_index'].index(pos)
        
        # 1. Interface status
        # In make_protein, mask was incremented (+1) if it was in the interface.
        # But wait, trim_proteins modifies mask. The simplest way is to check the mask value.
        # If it's an interface residue, it was +1. But form_mut_chain might add +2.
        # We can just check distance manually.
        
        mut_coords = []
        residues = chain_data.get('residues', [])
        for res in residues:
            if res.get_id()[1] == pos:
                for atom in res:
                    mut_coords.append(atom.coord)
                break
                
        if not mut_coords:
            return None
            
        # Get target chains coordinates
        target_coords = []
        for c in target_chains:
            if c in self.complex:
                c_residues = self.complex[c].get('residues', [])
                for res in c_residues:
                    for atom in res:
                        target_coords.append(atom.coord)
                        
        # 2. Distance to antigen
        min_dist = float('inf')
        if target_coords:
            mut_coords = np.array(mut_coords)
            target_coords = np.array(target_coords)
            # pairwise distances
            for mc in mut_coords:
                dists = np.linalg.norm(target_coords - mc, axis=1)
                min_dist = min(min_dist, np.min(dists))
                
        is_interface = min_dist <= self.radius
        
        # 3. Neighborhood
        seq = chain_data['sequence']
        neighborhood = []
        for i in range(max(0, idx-2), min(len(seq), idx+3)):
            n_pos = chain_data['seq_index'][i]
            n_res = seq[i]
            # e.g. VH48
            neighborhood.append(f"{chain_id}{n_pos}")
            
        return {
            'distance_to_antigen': round(float(min_dist), 2) if min_dist != float('inf') else None,
            'is_interface': bool(is_interface),
            'neighborhood': neighborhood
        }

    def get_partner_contacts(self, chain_id, pos, chains_info, radius=5.0, max_contacts=12):
        """Return partner-chain residues with any atom within `radius` Angstroms of (chain_id, pos)."""
        if chain_id not in self.complex:
            return []

        ab_chains, ag_chains = parse_chains_info(chains_info)
        target_chains = ag_chains if chain_id in ab_chains else ab_chains

        mut_coords = []
        for res in self.complex[chain_id].get('residues', []):
            if res.get_id()[1] == pos:
                mut_coords = [atom.coord for atom in res]
                break
        if not mut_coords:
            return []

        mut_arr = np.array(mut_coords)
        contacts = []
        for tc in target_chains:
            if tc not in self.complex:
                continue
            for res in self.complex[tc].get('residues', []):
                res_coords = [atom.coord for atom in res]
                if not res_coords:
                    continue
                res_arr = np.array(res_coords)
                dists = np.linalg.norm(mut_arr[:, None, :] - res_arr[None, :, :], axis=-1)
                min_d = float(np.min(dists))
                if min_d <= radius:
                    contacts.append({
                        'chain': tc,
                        'position': int(res.get_id()[1]),
                        'residue': seq1(res.get_resname(), custom_map={"UNK": "X"}),
                        'distance': round(min_d, 2),
                    })

        contacts.sort(key=lambda c: c['distance'])
        return contacts[:max_contacts]


def get_mut_pos(mut_pos):

    mutation = {}

    for snp in mut_pos.split(','):
        snp = snp.strip()
        if not snp:
            continue
        ori_aa, mut_chain, mut_index, icode, mut_aa = parse_single_mutation(snp)

        if mut_chain not in mutation: mutation[mut_chain] = [[], [], [], []]
        if mut_index in mutation[mut_chain][0]: continue
        mutation[mut_chain][0].append(mut_index)
        mutation[mut_chain][1].append(mut_aa)
        mutation[mut_chain][2].append(ori_aa)
        mutation[mut_chain][3].append(icode)

    return mutation
    

def form_mut_chain(chain,  mutation_chain):

    mut_index = []
    for index in mutation_chain[0]:
        if index not in mut_index: mut_index.append(index)
            
    mut_aa = mutation_chain[1]
    ori_aa = mutation_chain[2]
    mut_icode = mutation_chain[3]

    sequence = chain['sequence']
    seq_index = chain['seq_index']
    mask = copy.deepcopy(chain['mask'])
    coords = copy.deepcopy(chain['coords'])
    b_factors = copy.deepcopy(chain['b_factors'])

    if 'residues_icode' in chain:
        residues_icode = {}
        for pos in chain['residues_icode'] :
            residues_icode[int(pos)] = chain['residues_icode'][pos]

        for i, mut in enumerate(mut_index):

            if mut not in residues_icode: continue
            icode = mut_icode[i]

            if icode not in residues_icode[mut]: continue
            index = seq_index.index(mut)
            aa_dict = residues_icode[mut][icode]

            sequence = sequence[:index] + ori_aa[i] + sequence[index + 1 :]

            coords_new = aa_dict['coords']
            for atom in coords:
                coords[atom][index] = coords_new[atom]
    ori_sequence = sequence

    for i, mut in enumerate(mut_index):
        if mut not in seq_index:
            raise MutationMismatchError(f"Position {mut} not found in chain sequence index.")
        index = seq_index.index(mut)
        mask[index] += 2

        if sequence[index] == ori_aa[i]:
            # print('mut from', ori_aa[i], 'to', mut_aa[i], 'at', mut)
            sequence = sequence[:index] + mut_aa[i] + sequence[index + 1: ]
        else:
            raise MutationMismatchError(f"Expected '{ori_aa[i]}' at pos {mut} but found '{sequence[index]}' in structure.")

    return ori_sequence, mask, sequence, coords, b_factors

def strip_residues_copy(strct: dict) -> dict:
    """Return a copy of a complex dict without heavy Biopython Residue objects (for fast mutation prep)."""
    out = {}
    for cid, cdata in strct.items():
        if not isinstance(cdata, dict):
            continue
        out[cid] = {k: copy.deepcopy(v) for k, v in cdata.items() if k != "residues"}
    return out


def get_chains_dict(mutation_info, strct):

    cplx_muts = get_mut_pos(mutation_info)
    missing_mut_chains = sorted(set(cplx_muts.keys()) - set(strct.keys()))
    if missing_mut_chains:
        raise MutationMismatchError(
            f"Mutation chain(s) {', '.join(missing_mut_chains)} not found in complex chains {list(strct.keys())}."
        )

    pairs = []
    for chain in strct:
        pair = {}
        # pair['No'] = flag_new
        # pair['ddG'] = cplx['ddG']
        if chain in cplx_muts:
            pair['ori_seq'], pair['mask'], pair['mut_seq'], pair['coords'], pair['b_factors'] = form_mut_chain(strct[chain], cplx_muts[chain])
        else:
            pair['ori_seq'], pair['mask'], pair['mut_seq'], pair['coords'], pair['b_factors'] = strct[chain]['sequence'], strct[chain]['mask'], [], strct[chain]['coords'], strct[chain]['b_factors']
        pairs.append(pair)

    return pairs


def completize(protein, esm = None):

    l_max = 0
    for chain in protein:
        l_max = max(l_max, len(chain['mask']))
    chain_num = len(protein)

    M = np.zeros([chain_num, l_max], dtype=np.float32)
    L = np.zeros([chain_num, l_max], dtype=np.float32)
    X = np.zeros([chain_num, l_max, 4, 3])
    B = np.zeros([chain_num, l_max], dtype=np.float32)
    if esm == None:
        oS = np.zeros([chain_num, l_max], dtype=np.float32)
        mS = np.zeros([chain_num, l_max], dtype=np.float32)
    else:
        oS = np.ones([chain_num, l_max + 2], dtype=np.int32)
        mS = np.ones([chain_num, l_max + 2], dtype=np.int32)
        oS[:,0], mS[:,0] = 0, 0

    for i, chain in enumerate(protein):
        N = len(chain['mask'])
        # print('l_max:', self.l_max)
        M[i,:N] = [1 if mask_val >0 else 0 for mask_val in chain['mask']]
        L[i,:N] = [1 if mask_val >1 else 0 for mask_val in chain['mask']]
        X[i,:N,:] = np.stack([chain['coords'][c] for c in ['N', 'CA', 'C', 'O']], 1)
        B[i,:N] = chain['b_factors']
        if esm == None:
            oS[i,:N] = [alphabet.index(a) for a in chain['ori_seq']]
            if chain['mut_seq'] == []: mS[i,:N] = copy.deepcopy(oS[i,:N])
            else: mS[i,:N] = [alphabet.index(a) if a in alphabet else alphabet.index('-') for a in chain['mut_seq']]
        else:
            # Map amino acids directly to their indices in esm2 alphabet, mapping '-' to 30
            esm_map = {'<cls>': 0, '<pad>': 1, '<eos>': 2, '<unk>': 3, 'L': 4, 'A': 5, 'G': 6, 'V': 7, 'S': 8, 'E': 9, 'R': 10, 'T': 11, 'I': 12, 'D': 13, 'P': 14, 'K': 15, 'Q': 16, 'N': 17, 'F': 18, 'Y': 19, 'M': 20, 'H': 21, 'W': 22, 'C': 23, 'X': 24, 'B': 25, 'U': 26, 'Z': 27, 'O': 28, '.': 29, '-': 30, '<null_1>': 31, '<mask>': 32}
            oS[i,1:N+1] = [esm_map.get(a, 3) for a in chain['ori_seq']] # default to <unk>
            oS[i,N+1] = 2
            if chain['mut_seq'] == []: mS[i,1:N+2] = copy.deepcopy(oS[i,1:N+2])
            else: 
                mS[i,1:N+1] = [esm_map.get(a, 3) for a in chain['mut_seq']]
                mS[i,N+1] = 2
            # print('oS/mS:', oS.shape, mS.shape)

    X = torch.from_numpy(X).float()        # [C, L_max, 4, 3]
    oS = torch.from_numpy(oS).long()       # [C, L_max]
    mS = torch.from_numpy(mS).long()       # [C, L_max]
    L = torch.from_numpy(L).float()      # [C, L_max]
    M = torch.from_numpy(M).float()      # [C, L_max]
    B = torch.from_numpy(B).float()      # [C, L_max]

    return [X.unsqueeze(0), oS.unsqueeze(0), mS.unsqueeze(0), L.unsqueeze(0), M.unsqueeze(0), B.unsqueeze(0)]
