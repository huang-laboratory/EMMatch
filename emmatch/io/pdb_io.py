"""
Legacy PDB helpers retained for compatibility utilities.

The main EMBuild input contract now lives in ``structure_io.read_structure``.
This module is still kept because ``run_stride_per_chain`` extracts the Nth
TER-delimited chain exactly the way the original Fortran workflow expects, and
some older helper scripts still import that behavior directly.
"""

import os
import random
import string
import tempfile
import subprocess
import numpy as np

from emmatch.utils.class_utils import Chain


def random_name(length=12):
    """generate a random name"""
    return ''.join(random.choices(string.ascii_letters + string.digits, k=length))


def get_nth_chain_from_pdb(pdb_file, chain_idx, output_file):
    """Extract the Nth TER-delimited chain (1-based) into a temporary PDB."""
    current_chain = 1
    ter_found = False
    with open(pdb_file, 'r') as f_in, open(output_file, 'w') as f_out:
        for line in f_in:
            line_stripped = line.strip()
            if not line_stripped:
                continue
            
            if line.startswith(("ATOM  ", "HETATM")):
                if current_chain == chain_idx:
                    f_out.write(line.ljust(80)[:80] + '\n')
            elif line.startswith("TER"):
                if current_chain == chain_idx:
                    f_out.write(line.ljust(80)[:80] + '\n')
                    ter_found = True
                    break
                current_chain += 1
            elif line.startswith("END"):
                if current_chain == chain_idx and not ter_found:
                    f_out.write("TER\n")
                    f_out.write("END\n")
                break

    if not ter_found:
        with open(output_file, 'a') as f_out:
            f_out.write("TER\n")
            f_out.write("END\n")


def read_stride(stride_file):
    sresidue_names = []
    sresidue_ids = []
    residue_sec_strs = []
    with open(stride_file, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith("ASG") and len(line) >= 25:
                sres_name = line[5:8].strip()
                sres_id = line[11:16].strip()
                sec_str = line[24]
                sresidue_names.append(sres_name)
                sresidue_ids.append(sres_id)
                residue_sec_strs.append(sec_str)
    return (sresidue_names, sresidue_ids, residue_sec_strs)


def run_stride_per_chain(pdb_file, chain_idx, stride_exe="stride"):
    """Run STRIDE on the Nth TER-delimited chain from a PDB file."""
    temp_dir = tempfile.mkdtemp()
    rand_namep = os.path.join(temp_dir, f"P{chain_idx:02d}_{random_name(8)}")
    rand_names = os.path.join(temp_dir, f"S{chain_idx:02d}_{random_name(8)}")
    
    try:
        get_nth_chain_from_pdb(pdb_file, chain_idx, rand_namep)
        
        stride_cmd = f"{stride_exe} {rand_namep} -f{rand_names}"
        print(f"# [STRIDE] Running command: {stride_cmd}")
        
        result = subprocess.run(
            stride_cmd,
            shell=True,
            capture_output=True,
            text=True
        )
        
        if result.stdout:
            print(f"# [STRIDE] Stdout (Chain #{chain_idx:02d}): {result.stdout[:200]}")
        if result.stderr:
            print(f"# [STRIDE] Stderr (Chain #{chain_idx:02d}): {result.stderr}")
        
        # check if STRIDE output file exists and is not empty
        if not os.path.exists(rand_names) or os.path.getsize(rand_names) == 0:
            print(f"# [ReadPDB] Warning. No STRIDE output for Chain #{chain_idx:02d}.")
            return {}, False
        
        # parse STRIDE output
        sres_names, sres_ids, sec_strs = read_stride(rand_names)
        ss_map = {}
        for name, resid, sec in zip(sres_names, sres_ids, sec_strs):
            if sec in ["H", "G", "I"]:
                ss_type = 1  # helix
            elif sec in ["E", "B", "b"]:
                ss_type = 2  # sheet
            else:
                ss_type = 3  # coil
            ss_map[(name.strip(), resid.strip())] = ss_type
        
        return ss_map, True
    except Exception as e:
        print(f"# [STRIDE] Error processing Chain #{chain_idx:02d}: {str(e)}")
        return {}, False
    finally:
        # clean up temporary files
        if os.path.exists(rand_namep):
            os.remove(rand_namep)
        if os.path.exists(rand_names):
            os.remove(rand_names)
        if os.path.exists(temp_dir):
            os.rmdir(temp_dir)


def is_num(s):
    """check if string is a valid positive integer"""
    try:
        val = int(s.strip())
        return val > 0
    except ValueError:
        return False


def read_pdb(file_name_pdb, flag_score=False, stride_path="stride"):
    # =============================================================
    # count basic numbers
    # =============================================================
    n_atoms = 0
    n_residues = 0
    n_chains = 0
    if_ter = False
    n_links = 0
    line_previous = ""
    
    with open(file_name_pdb, 'r') as f:
        for line in f:
            line = line.rstrip('\n')
            if line.startswith(("ATOM  ", "HETATM")):
                n_atoms += 1
                if line[17:27] != line_previous[17:27] if line_previous else True:
                    n_residues += 1
                line_previous = line
                if_ter = False
            elif line.startswith("TER"):
                n_chains += 1
                if_ter = True
            elif line.startswith("REMARK LINK"):
                n_links += 1

    # validate empty file
    if n_atoms < 1 or n_residues < 1:
        print("# [ReadPDB] ERROR. The input PDB file is empty.")
        exit(1)
    
    # validate chain count
    if n_chains < 1:
        print("# [ReadPDB] ERROR. The input PDB file has no chain.")
        exit(1)
    
    # validate link count
    if n_links < 1:
        print("# [ReadPDB] ERROR. The input PDB file has no link.")
        exit(1)
    
    # validate TER record
    if not if_ter:
        print("# [ReadPDB] Warning. TER record is not found at the end of the input PDB file.")
        n_chains += 1

    # =============================================================
    # initialize data structures
    # =============================================================
    # atom level data
    atom_names = [""] * n_atoms
    coords = np.zeros((3, n_atoms))  # (3, n_atoms)
    residue_number_atoms = np.zeros(n_atoms, dtype=int)
    chain_number_atoms = np.zeros(n_atoms, dtype=int)
    segment_numbers = np.zeros(n_atoms, dtype=int)
    
    # residue level data
    residue_names = [""] * n_residues
    residue_ids = [""] * n_residues
    chain_number_residues = np.zeros(n_residues, dtype=int)
    segment_number_residues = np.zeros(n_residues, dtype=int)
    
    # chain level data
    n_segments_chains = np.zeros(n_chains, dtype=int)
    is_ill_chains = np.zeros(n_chains, dtype=bool)
    
    # link level data
    links = np.zeros((4, n_links), dtype=int)  # (4, n_links)
    link_residue_ids = [["", ""] for _ in range(n_links)]

    # =============================================================
    # read PDB file
    # =============================================================
    n_atoms = 0
    n_residues = 0
    n_chains_scan = 0
    if_ter = False
    n_links = 0
    line_previous = ""
    
    with open(file_name_pdb, 'r') as f:
        for line in f:
            line = line.rstrip('\n')
            if line.startswith(("ATOM  ", "HETATM")):
                n_atoms += 1
                
                # count residue number
                if line[17:27] != line_previous[17:27] if line_previous else True:
                    n_residues += 1
                
                # parse atom information
                atom_name = line[12:16].strip()
                try:
                    x = float(line[30:38])
                    y = float(line[38:46])
                    z = float(line[46:54])
                except ValueError:
                    x = y = z = 0.0
                
                residue_name = line[17:20].strip()
                residue_id = line[22:27].strip()
                
                # fill atom level data
                atom_names[n_atoms-1] = atom_name
                coords[:, n_atoms-1] = [x, y, z]
                residue_number_atoms[n_atoms-1] = n_residues
                chain_number_atoms[n_atoms-1] = n_chains_scan + 1  # chain number starts from 1
                
                # fill residue level data
                residue_names[n_residues-1] = residue_name
                residue_ids[n_residues-1] = residue_id
                chain_number_residues[n_residues-1] = n_chains_scan + 1
                
                # parse segment number (71-74 column, corresponding to Python 70:74)
                chain_idx = n_chains_scan
                if not is_ill_chains[chain_idx]:
                    seg_str = line[70:74].strip()
                    if is_num(seg_str):
                        segment_number = int(seg_str)
                        if segment_number <= 0:
                            print(f"# [ReadPDB] Warning. Failed to find valid domain ID in column 71:74 in ATOM/HETATM records for Chain #{chain_idx+1:02d}.")
                            is_ill_chains[chain_idx] = True
                        segment_numbers[n_atoms-1] = segment_number
                        segment_number_residues[n_residues-1] = segment_number
                    else:
                        print(f"# [ReadPDB] Warning. Failed to find valid domain ID in column 71:74 in ATOM/HETATM records for Chain #{chain_idx+1:02d}.")
                        is_ill_chains[chain_idx] = True
                
                line_previous = line
                if_ter = False
            
            elif line.startswith("TER"):
                n_chains_scan += 1
                if_ter = True
            
            elif line.startswith("REMARK LINK"):
                n_links += 1
                # parse REMARK LINK
                link_res1 = line[11:16].strip()
                link_res2 = line[17:22].strip()
                link_seg1 = int(line[23:26].strip()) if line[23:26].strip().isdigit() else 0
                link_seg2 = int(line[27:30].strip()) if line[27:30].strip().isdigit() else 0
                
                link_residue_ids[n_links-1] = [link_res1, link_res2]
                links[:2, n_links-1] = [link_seg1, link_seg2]
                links[2:, n_links-1] = [n_chains_scan + 1, n_chains_scan + 1]  # 链编号
            
            elif line.startswith("END"):
                break

    # supplement chain number
    if not if_ter:
        n_chains_scan += 1
    n_chains = n_chains_scan

    # =============================================================
    # align segment ID
    # =============================================================
    for chain_idx in range(n_chains):
        n_segments = 0
        # fix invalid segment number
        if is_ill_chains[chain_idx]:
            n_segments = 1
            # reset segment number of all atoms in this chain to 1
            mask = chain_number_atoms == (chain_idx + 1)
            segment_numbers[mask] = 1
        else:
            # maximum segment number in this chain
            mask = chain_number_atoms == (chain_idx + 1)
            if np.any(mask):
                n_segments = int(np.max(segment_numbers[mask]))
            else:
                n_segments = 0
        
        # check segment number
        if n_segments < 1:
            print(f"# [ReadPDB] Warning. No domain assignment is found for Chain #{chain_idx+1:02d}.")
            is_ill_chains[chain_idx] = True
            n_segments = 1
            mask = chain_number_atoms == (chain_idx + 1)
            segment_numbers[mask] = 1
        
        n_segments_chains[chain_idx] = n_segments

    # =============================================================
    # initialize Chain objects
    # =============================================================
    chains = [Chain(i+1) for i in range(n_chains)]
    for chain_idx, chain in enumerate(chains):
        chain.n_segments = n_segments_chains[chain_idx]
        chain.is_ill = is_ill_chains[chain_idx]

    # =============================================================
    # secondary structure assignment (STRIDE)
    # =============================================================
    sec_strs = None
    if flag_score:
        sec_strs = np.full(n_atoms, 3)  # default 3=coil
        for chain_idx in range(n_chains):
            chain_id = chain_idx + 1
            # call STRIDE per chain
            ss_map, success = run_stride_per_chain(file_name_pdb, chain_id, stride_path)
            if not success:
                continue
            
            # map secondary structure to atom indices
            mask = chain_number_atoms == chain_id
            atom_indices = np.where(mask)[0]
            for atom_idx in atom_indices:
                res_num = residue_number_atoms[atom_idx] - 1  # 0-based
                res_name = residue_names[res_num]
                res_id = residue_ids[res_num].strip()
                
                # find matching secondary structure
                found = False
                for (s_name, s_id), ss_type in ss_map.items():
                    if res_name == s_name and res_id == s_id:
                        sec_strs[atom_idx] = ss_type
                        found = True
                        break
                
                if not found:
                    sec_strs[atom_idx] = 3
                    print(f"# [STRIDE] Warning. Atom: {atom_idx+1:6d} of residue: {res_id:5s} from chain: {chain_id:2d} not assigned.")

        # =============================================================
        # fragment (frag) division
        # =============================================================
        frag_number_atoms = np.zeros(n_atoms, dtype=int)
        n_frag_chains = np.zeros(n_chains, dtype=int)
        
        for chain_idx in range(n_chains):
            chain_id = chain_idx + 1
            mask = chain_number_atoms == chain_id
            atom_indices = np.where(mask)[0]
            if len(atom_indices) == 0:
                n_frag_chains[chain_idx] = 0
                continue
            
            # initialize frag_id
            frag_id = 1
            frag_number_atoms[atom_indices[0]] = frag_id
            
            # traverse atoms to divide fragments
            for i in range(len(atom_indices)-1):
                curr_idx = atom_indices[i]
                next_idx = atom_indices[i+1]
                
                # secondary structure or segment change then frag_id + 1
                if (sec_strs[curr_idx] != sec_strs[next_idx] or 
                    segment_numbers[curr_idx] != segment_numbers[next_idx]):
                    frag_id += 1
                frag_number_atoms[next_idx] = frag_id
            
            n_frag_chains[chain_idx] = frag_id
            chains[chain_idx].n_frags = frag_id

    # =============================================================
    # adjacency matrix construction (REMARK LINK)
    # =============================================================
    restraints = np.zeros((4, 0), dtype=int)
    n_restraints = 0
    
    if not flag_score:
        # initialize adjacency matrix
        for chain in chains:
            chain.adj_mat = np.zeros((chain.n_segments, chain.n_segments), dtype=int)
        
        # parse REMARK LINK to construct adjacency matrix
        for link_idx in range(len(link_residue_ids)):
            res1, res2 = link_residue_ids[link_idx]
            seg1, seg2, chain1, chain2 = links[:, link_idx]
            
            # handle only intra-chain links
            if chain1 != chain2:
                continue
            chain_idx = chain1 - 1  # 0-based
            chain = chains[chain_idx]
            
            # handle invalid chain
            if chain.is_ill:
                continue
            
            # validate segment existence
            if seg1 < 1 or seg1 > chain.n_segments or seg2 < 1 or seg2 > chain.n_segments:
                print(f"# [ReadPDB] ERROR. Domain #{seg1}/{seg2} from chain #{chain1:02d} is not found.")
                exit(1)
            
            # validate linked residue existence
            flag1 = flag2 = False
            for res_num in range(n_residues):
                if chain_number_residues[res_num] != chain1:
                    continue
                curr_res_id = residue_ids[res_num].strip()
                curr_seg = segment_number_residues[res_num]
                
                if curr_res_id == res1.strip() and curr_seg == seg1:
                    flag1 = True
                elif curr_res_id == res2.strip() and curr_seg == seg2:
                    flag2 = True
                
                if flag1 and flag2:
                    break
            
            if not flag1:
                print(f"# [ReadPDB] ERROR. Linked residue {res1:5s} from Domain {seg1:02d} from chain #{chain1:02d} is not found in PDB file.")
                exit(1)
            if not flag2:
                print(f"# [ReadPDB] ERROR. Linked residue {res2:5s} from Domain {seg2:02d} from chain #{chain1:02d} is not found in PDB file.")
                exit(1)
            
            # update adjacency matrix (0-based)
            chain.adj_mat[seg1-1, seg2-1] = 1
            chain.adj_mat[seg2-1, seg1-1] = 1
            n_restraints += 1
        
        # check adjacency matrix connectivity
        for chain_idx, chain in enumerate(chains):
            if chain.n_segments <= 1:
                continue
            
            # BFS check connectivity
            visited = np.zeros(chain.n_segments, dtype=bool)
            queue = [0]  # start from the first segment
            visited[0] = True
            
            while queue:
                curr = queue.pop(0)
                # find connected segments
                neighbors = np.where(chain.adj_mat[curr] == 1)[0]
                for neighbor in neighbors:
                    if not visited[neighbor]:
                        visited[neighbor] = True
                        queue.append(neighbor)
            
            # check if all segments are visited
            if not np.all(visited):
                print(f"# [ReadPDB] ERROR. There are island domains in chain {chain_idx+1:02d}")
                exit(1)

    # =============================================================
    # fill Chain atom data
    # =============================================================
    # count atoms in each chain
    chain_atom_counts = np.zeros(n_chains, dtype=int)
    for atom_idx in range(n_atoms):
        atom_name = atom_names[atom_idx]
        if atom_name in ["N", "CA", "C"]:
            chain_idx = chain_number_atoms[atom_idx] - 1  # 0-based
            chain_atom_counts[chain_idx] += 1

    # initialize atom arrays for each chain
    for chain_idx, chain in enumerate(chains):
        n_atoms_chain = chain_atom_counts[chain_idx]
        if n_atoms_chain == 0:
            print(f"# [ReadPDB] ERROR. Chain #{chain_idx+1:02d} is empty.")
            exit(1)
        
        chain.coords = np.zeros((3, n_atoms_chain))
        chain.residue_numbers = np.zeros(n_atoms_chain, dtype=int)
        chain.segment_numbers = np.zeros(n_atoms_chain, dtype=int)
        chain.weights = np.ones(n_atoms_chain)
        if flag_score:
            chain.frag_numbers = np.zeros(n_atoms_chain, dtype=int)
        chain.n_atoms = 0

    # fill atom data for each chain
    for atom_idx in range(n_atoms):
        atom_name = atom_names[atom_idx]
        if atom_name in ["N", "CA", "C"]:
            chain_idx = chain_number_atoms[atom_idx] - 1  # 0-based
            chain = chains[chain_idx]
            pos = chain.n_atoms
            
            # fill core atom data
            chain.coords[:, pos] = coords[:, atom_idx]
            chain.residue_numbers[pos] = residue_number_atoms[atom_idx]
            chain.segment_numbers[pos] = max(segment_numbers[atom_idx], 1)
            chain.weights[pos] = 1.0
            
            # fill secondary structure data
            if flag_score:
                chain.sec_strs.append(sec_strs[atom_idx])
                chain.frag_numbers[pos] = max(frag_number_atoms[atom_idx], 1)
            
            # count residues (CA atoms)
            if atom_name == "CA":
                chain.n_residues += 1
            
            chain.n_atoms += 1

    # =============================================================
    # calculate centroid for each chain
    # =============================================================
    for chain in chains:
        chain.calculate_centroid()

    # =============================================================
    # validate data consistency for each chain
    # =============================================================
    total_residues = sum(chain.n_residues for chain in chains)
    if total_residues != n_residues:
        print(f"# [ReadPDB] Warning. There are residues without CA atom.")

    # validate segment number for each chain
    for chain_idx, chain in enumerate(chains):
        if len(chain.segment_numbers) == 0:
            continue
        min_seg = np.min(chain.segment_numbers)
        max_seg = np.max(chain.segment_numbers)
        if min_seg != 1 or max_seg != chain.n_segments:
            print(f"# [ReadPDB] ERROR. Wrong Domain numbers in Chain #{chain_idx+1:02d}.")
            exit(1)
        
        # validate fragment number for each chain
        if flag_score and len(chain.frag_numbers) > 0:
            min_frag = np.min(chain.frag_numbers)
            max_frag = np.max(chain.frag_numbers)
            if min_frag != 1 or max_frag != chain.n_frags:
                print(f"# [ReadPDB] ERROR. Wrong Fragment numbers in Chain #{chain_idx+1:02d}.")
                exit(1)

    print(f"# [ReadPDB] Input structure has {n_chains} chain(s).")
    for chain_idx, chain in enumerate(chains):
        print(f"# [ReadPDB] Chain #{chain_idx+1:02d} has {chain.n_segments} domain(s).")

    return chains


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python script.py <pdb_file>")
        sys.exit(1)
    
    file_name_pdb = sys.argv[1]
    chains = read_pdb(file_name_pdb, flag_score=True, stride_path="/home/shuang/share/bin/stride")
