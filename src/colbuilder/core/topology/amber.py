"""
Amber topology generation module.

This module provides functionality for generating AMBER99 force field topology files
for molecular systems, particularly focused on collagen microfibrils with proper
crosslink handling between models.
"""

import os
import shutil
from pathlib import Path
import asyncio
import numpy as np
from colorama import Fore, Style
from typing import List, Optional, Dict, Union, Tuple, Set
import re

from colbuilder.core.geometry.system import System
from colbuilder.core.geometry.crosslink import read_crosslink, Crosslink
from colbuilder.core.utils.dec import timeit
from colbuilder.core.utils.files import FileManager
from colbuilder.core.utils.config import ColbuilderConfig
from colbuilder.core.utils.exceptions import TopologyGenerationError
from colbuilder.core.utils.logger import setup_logger

LOG = setup_logger(__name__)

REQUIRED_FF_FILES = ['residuetypes.dat', 'specbond.dat']

class Amber:
    """AMBER99 force field topology generator with crosslink handling."""

    def __init__(self, system: Optional[System] = None, ff: Optional[str] = None) -> None:
        self.system = system
        self.ff = ff + '.ff' if ff else None
        self.pdb_line_types = ('ATOM  ', 'HETATM', 'ANISOU', 'TER   ')
    
    def get_connected_groups(self) -> List[List[int]]:
        """Group models that are connected together."""
        if not self.system:
            return []
            
        all_models = list(self.system.get_models())
        processed = set()
        groups = []
        
        for model_id in all_models:
            if model_id in processed:
                continue
                
            model = self.system.get_model(model_id=model_id)
            if not model or not model.connect:
                groups.append([model_id])
                processed.add(model_id)
                continue
            
            group = set()
            to_process = [model_id]
            
            while to_process:
                current_id = to_process.pop()
                if current_id in group:
                    continue
                    
                group.add(current_id)
                current_model = self.system.get_model(model_id=current_id)
                
                if current_model and current_model.connect:
                    for connected_id in current_model.connect:
                        if connected_id not in group:
                            to_process.append(connected_id)
            
            if group:
                groups.append(sorted(list(group)))
                processed.update(group)
        
        return groups
    
    def merge_connected_models(
        self, 
        model_group: List[int]
    ) -> Optional[Tuple[str, str, List[Tuple[Crosslink, Crosslink]]]]:
        """
        Merge connected models and detect crosslink pairs from individual model files.
        
        Returns:
            Tuple of (model_type, group_id, crosslink_pairs) or None
        """
        if not model_group or not self.system:
            return None

        first_model = self.system.get_model(model_id=float(model_group[0]))
        if not first_model or not first_model.type:
            return None

        model_type = first_model.type
        os.makedirs(model_type, exist_ok=True)

        group_id = "_".join(str(int(mid)) for mid in sorted(model_group))
        output_file = os.path.join(model_type, f"{group_id}.merge.pdb")
        
        # DETECT CROSSLINKS FROM INDIVIDUAL MODEL FILES BEFORE MERGING
        crosslink_pairs = []
        if len(model_group) > 1:
            all_crosslinks = []
            
            for mid in model_group:
                caps_file = os.path.join(model_type, f"{int(mid)}.caps.pdb")
                if os.path.exists(caps_file):
                    try:
                        cls = read_crosslink(caps_file)
                        for cl in cls:
                            cl.model_id = int(mid) # tag
                            all_crosslinks.append(cl)
                        LOG.debug(f"Found {len(cls)} crosslinks in model {int(mid)}")
                    except Exception as e:
                        LOG.warning(f"Could not read crosslinks from {caps_file}: {e}")
            
            # Each crosslink marker atom forms exactly ONE covalent bond, so pair
            # them by GREEDY one-to-one nearest-neighbour matching: collect every
            # compatible cross-model pair within the cutoff, then assign shortest
            # first, using each marker atom at most once. This is what guarantees
            # a trivalent LYX yields only its two true bonds (C13-CG, C12-CB) and
            # not the 4 that "bond every compatible pair < 5 A" produced — C13 and
            # C12 are adjacent ring atoms, so both fall within range of both arms.
            candidate_pairs = []
            for i, cl1 in enumerate(all_crosslinks):
                for j in range(i + 1, len(all_crosslinks)):
                    cl2 = all_crosslinks[j]
                    if cl1.model_id == cl2.model_id:
                        continue
                    if not self._are_compatible_crosslinks(cl1, cl2):
                        continue
                    distance = float(np.linalg.norm(cl1.position - cl2.position))
                    if distance < 5.0:
                        candidate_pairs.append((distance, i, j))

            candidate_pairs.sort(key=lambda t: t[0])
            used_markers: Set[int] = set()
            for distance, i, j in candidate_pairs:
                if i in used_markers or j in used_markers:
                    continue
                used_markers.add(i)
                used_markers.add(j)
                cl1, cl2 = all_crosslinks[i], all_crosslinks[j]
                crosslink_pairs.append((cl1, cl2))
                LOG.debug(
                    f"  Crosslink pair: model {cl1.model_id} ({cl1.resname}{getattr(cl1, 'atom', '')}) - "
                    f"model {cl2.model_id} ({cl2.resname}{getattr(cl2, 'atom', '')}), distance: {distance:.2f} Å"
                )
            
            if crosslink_pairs:
                LOG.info(f"Found {len(crosslink_pairs)} crosslink pairs for group {group_id}")

        def write_caps(path, out):
            if os.path.exists(path):
                with open(path, "r") as f_in:
                    for line in f_in:
                        if line.startswith(self.pdb_line_types):
                            out.write(line)
            else:
                LOG.debug(f"Caps file not found: {path}")

        with open(output_file, "w") as f_out:
            for mid in model_group:
                caps = os.path.join(model_type, f"{int(mid)}.caps.pdb")
                write_caps(caps, f_out)

            for mid in model_group:
                model = self.system.get_model(model_id=float(mid))
                if model and model.connect:
                    for cid in model.connect:
                        if int(cid) not in model_group:
                            caps = os.path.join(model_type, f"{int(cid)}.caps.pdb")
                            write_caps(caps, f_out)

            f_out.write("END\n")

        if os.path.exists(output_file) and os.path.getsize(output_file) > 0:
            return (model_type, group_id, crosslink_pairs)
        
        LOG.error(f"Failed to create merged PDB for group {model_group}")
        return None

    def _are_compatible_crosslinks(self, cl1: Crosslink, cl2: Crosslink) -> bool:
        """
        Check if two crosslinks are compatible for bonding.
        
        Args:
            cl1: First crosslink
            cl2: Second crosslink
            
        Returns:
            True if crosslinks can form a bond
        """
        # Divalent crosslinks (D-type)
        divalent_aldehyde = {'L4Y', 'L4X', 'LY4', 'LX4', 'LGX', 'LPS', 'LZD'}
        divalent_amine = {'L5Y', 'L5X', 'LY5', 'LX5', 'AGS', 'APD', 'LZS'}
        
        # Trivalent crosslinks (T-type). Each aldehyde (ring) residue bonds two
        # specific arms — one via ring carbon C13, one via C12 — fixed per type
        # (data/sequence/crosslinks.csv). Blocks cross-arm and cross-type bonds.
        trivalent_bond_map = {
            "LYX": {"C13": "LY3", "C12": "LY2"},  # PYD
            "LXX": {"C13": "LX3", "C12": "LX2"},  # DPD
            "LXY": {"C13": "L3Y", "C12": "L2Y"},  # PYL
            "LYY": {"C13": "L3X", "C12": "L2X"},  # DPL
        }
        
        # Divalent pairs: aldehyde + amine
        if cl1.resname in divalent_aldehyde and cl2.resname in divalent_amine:
            return True
        if cl1.resname in divalent_amine and cl2.resname in divalent_aldehyde:
            return True
        
        # Trivalent pairs: the aldehyde ring carbon must bond its designated arm.
        def _trivalent_ok(aldehyde: Crosslink, amine: Crosslink) -> bool:
            arms = trivalent_bond_map.get(aldehyde.resname)
            if arms is None:
                return False
            atom = (getattr(aldehyde, "atom", "") or "").strip()
            if atom in arms:
                return arms[atom] == amine.resname
            # Atom name unknown: restrict to this central's two valid arms (still
            # blocks cross-type; the greedy 1-to-1 match below resolves C13 vs C12).
            return amine.resname in arms.values()
        
        if _trivalent_ok(cl1, cl2):
            return True
        if _trivalent_ok(cl2, cl1):
            return True
        
        return False
    
    def find_atom_indices_for_crosslinks(
        self,
        itp_file: str,
        crosslink_pairs: List[Tuple[Crosslink, Crosslink]],
        merged_pdb_file: str,
    ) -> List[Tuple[Tuple[Crosslink, Crosslink], Tuple[int, int]]]:
        """Map crosslink markers to atom indices, skipping invalid same-side T pairs."""
        mapped: List[Tuple[Tuple[Crosslink, Crosslink], Tuple[int, int]]] = []

        with open(itp_file, 'r') as f:
            lines = f.readlines()

        atoms_section = False
        atom_data = []
        for line in lines:
            if line.strip().startswith('[ atoms ]'):
                atoms_section = True
                continue
            elif atoms_section and line.strip().startswith('['):
                break
            elif atoms_section and not line.strip().startswith(';') and line.strip():
                parts = line.split()
                if len(parts) >= 8:
                    atom_data.append({
                        'index': int(parts[0]),
                        'atom_name': parts[4],
                        'residue_nr': int(parts[2]),
                        'residue_name': parts[3],
                    })

        atom_by_index = {a['index']: a for a in atom_data}

        # Read coordinates from GRO file
        gro_file = str(Path(itp_file).with_suffix('.gro'))
        gro_coords: Dict[int, np.ndarray] = {}
        if os.path.exists(gro_file):
            with open(gro_file, 'r') as f:
                gro_lines = f.readlines()
            for line in gro_lines[2:-1]:
                if len(line) >= 44:
                    try:
                        atom_idx = int(line[15:20].strip())
                        x = float(line[20:28]) * 10  # nm to Å
                        y = float(line[28:36]) * 10
                        z = float(line[36:44]) * 10
                        gro_coords[atom_idx] = np.array([x, y, z])
                    except (ValueError, IndexError):
                        continue

        # Map each crosslink pair to atom indices
        for cl1, cl2 in crosslink_pairs:
            best_atom1_idx = None
            best_atom2_idx = None
            best_dist1 = float('inf')
            best_dist2 = float('inf')

            for atom in atom_data:
                atom_idx = atom['index']

                # Check if this atom matches cl1
                if (atom['residue_name'] == cl1.resname and
                    self._is_crosslink_atom(atom['atom_name'], cl1.resname, cl1.type)):
                    if atom_idx in gro_coords:
                        d = np.linalg.norm(gro_coords[atom_idx] - cl1.position)
                        if d < best_dist1 and d < 5.0:
                            best_dist1 = d
                            best_atom1_idx = atom_idx

                # Check if this atom matches cl2
                if (atom['residue_name'] == cl2.resname and
                    self._is_crosslink_atom(atom['atom_name'], cl2.resname, cl2.type)):
                    if atom_idx in gro_coords:
                        d = np.linalg.norm(gro_coords[atom_idx] - cl2.position)
                        if d < best_dist2 and d < 5.0:
                            best_dist2 = d
                            best_atom2_idx = atom_idx

            # Reject invalid same-side T–T selections
            if best_atom1_idx and best_atom2_idx:
                a1 = atom_by_index.get(best_atom1_idx)
                a2 = atom_by_index.get(best_atom2_idx)
                if cl1.type == "T" and cl2.type == "T" and a1 and a2:
                    a1_isA = self._is_crosslink_atom(a1['atom_name'], a1['residue_name'], "T", "A")
                    a1_isB = self._is_crosslink_atom(a1['atom_name'], a1['residue_name'], "T", "B")
                    a2_isA = self._is_crosslink_atom(a2['atom_name'], a2['residue_name'], "T", "A")
                    a2_isB = self._is_crosslink_atom(a2['atom_name'], a2['residue_name'], "T", "B")
                    if (a1_isA and a2_isA) or (a1_isB and a2_isB):
                        LOG.debug(
                            f"Skipping same-side T pair "
                            f"{a1['residue_name']}{a1['residue_nr']}–{a2['residue_name']}{a2['residue_nr']}"
                        )
                        continue

                mapped.append(((cl1, cl2), (best_atom1_idx, best_atom2_idx)))
            else:
                LOG.warning(
                    f"Could not find atoms for crosslink pair: "
                    f"{cl1.resname}{cl1.resid} - {cl2.resname}{cl2.resid}"
                )

        return mapped

    def _is_crosslink_atom(
        self,
        atom_name: str,
        resname: str,
        crosslink_type: str,
        want_side: Optional[str] = None,
    ) -> bool:
        """
        Check if this atom is the target bonding atom for the crosslink type.
        For T-type crosslinks we distinguish sides to block same-side bonds:
        - Side "A": aldehyde side (e.g., LYX carbonyl C13/C12)
        - Side "B": amine side (e.g., LY3 CG or LY2 CB)
        """
        if crosslink_type == "T":
            is_A = (resname in ("LYX", "LXY", "LYY", "LXX") and atom_name in ("C13", "C12"))
            is_B = (
                (resname in ("LY3", "LX3", "L3Y", "L2Y", "L3X", "L2X") and atom_name == "CG")
                or (resname in ("LY2", "LX2") and atom_name == "CB")
            )
            if want_side == "A":
                return is_A
            if want_side == "B":
                return is_B
            return is_A or is_B

        elif crosslink_type == "D":
            if resname in ("L4Y", "L4X", "LY4", "LX4") and atom_name == "CE":
                return True
            elif resname in ("L5Y", "L5X", "LY5", "LX5") and atom_name == "NZ":
                return True
            elif resname in ("LGX", "LPS") and atom_name == "CE":
                return True
            elif resname in ("AGS", "APD") and atom_name == "NZ":
                return True
            elif resname in ("LZD") and atom_name == "CE":
                return True   
            elif resname in ("LZS") and atom_name == "NZ1":
                return True  

        return False

    def parse_topology_sections(self, itp_file: str) -> Dict[str, List[List[int]]]:
        """Parse existing bonded topology, including scaled 1-4 pairs."""
        # Pairs must be tracked with the bonded graph so a post-pdb2gmx crosslink
        # can add missing Amber 1-4 interactions without duplicating existing ones.
        topology = {
            'bonds': [],
            'pairs': [],
            'angles': [],
            'dihedrals': [],
            'proper_dihedrals': [],
        }
        
        try:
            with open(itp_file, 'r') as f:
                lines = f.readlines()
        except Exception as e:
            LOG.warning(f"Could not read {itp_file}: {e}")
            return topology
        
        current_section = None
        
        for line in lines:
            line = line.strip()
            if not line or line.startswith(';'):
                continue
                
            if line.startswith('[ bonds ]'):
                current_section = 'bonds'
            elif line.startswith('[ pairs ]'):
                # The first two columns identify a scaled 1-4 pair; later columns
                # contain the function and optional explicit parameters.
                current_section = 'pairs'
            elif line.startswith('[ angles ]'):
                current_section = 'angles'
            elif line.startswith('[ dihedrals ]'):
                current_section = 'dihedrals'
            elif line.startswith('['):
                current_section = None
            elif current_section and not line.startswith(';'):
                parts = line.split()
                try:
                    if len(parts) >= 3 and current_section == 'bonds':
                        topology['bonds'].append([int(parts[0]), int(parts[1])])
                    elif len(parts) >= 3 and current_section == 'pairs':
                        topology['pairs'].append([int(parts[0]), int(parts[1])])
                    elif len(parts) >= 4 and current_section == 'angles':
                        topology['angles'].append([int(parts[0]), int(parts[1]), int(parts[2])])
                    elif len(parts) >= 5 and current_section == 'dihedrals':
                        dihedral = [int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3])]
                        topology['dihedrals'].append(dihedral)
                        # Only an existing proper can suppress a generated proper;
                        # an improper may legitimately use the same four atoms.
                        if int(parts[4]) in {1, 3, 5, 8, 9}:
                            topology['proper_dihedrals'].append(dihedral)
                except (ValueError, IndexError):
                    continue
        
        return topology

    def build_connectivity_graph(self, bonds: List[List[int]]) -> Dict[int, Set[int]]:
        """Build a connectivity graph from bond list."""
        graph = {}
        for bond in bonds:
            atom1, atom2 = bond[0], bond[1]
            if atom1 not in graph:
                graph[atom1] = set()
            if atom2 not in graph:
                graph[atom2] = set()
            graph[atom1].add(atom2)
            graph[atom2].add(atom1)
        
        return graph

    def generate_crosslink_angles(self, crosslink_bonds: List[Tuple[int, int]], connectivity: Dict[int, Set[int]]) -> List[Tuple[int, int, int]]:
        """Generate every bond-graph angle containing a new crosslink bond."""
        # Canonical tuples make output deterministic and prevent reverse duplicates.
        angles: Set[Tuple[int, int, int]] = set()

        def add_angle(angle: Tuple[int, int, int]) -> None:
            angles.add(min(angle, tuple(reversed(angle))))
        
        for atom1, atom2 in crosslink_bonds:
            if atom1 in connectivity:
                for x in connectivity[atom1]:
                    if x != atom2:
                        add_angle((x, atom1, atom2))
            
            if atom2 in connectivity:
                for y in connectivity[atom2]:
                    if y != atom1:
                        add_angle((atom1, atom2, y))
        
        return sorted(angles)

    def generate_crosslink_dihedrals(self, crosslink_bonds: List[Tuple[int, int]], connectivity: Dict[int, Set[int]]) -> List[Tuple[int, int, int, int]]:
        """Generate every simple four-atom path containing a crosslink bond."""
        # A new bond can be the central or either terminal edge of a proper
        # dihedral; the former implementation generated only the central case.
        dihedrals: Set[Tuple[int, int, int, int]] = set()

        def add_dihedral(dihedral: Tuple[int, int, int, int]) -> None:
            # Ring closures can revisit an atom, but a proper dihedral requires
            # four distinct atoms and is equivalent to its reverse ordering.
            if len(set(dihedral)) == 4:
                dihedrals.add(min(dihedral, tuple(reversed(dihedral))))
        
        for atom1, atom2 in crosslink_bonds:
            if atom1 in connectivity and atom2 in connectivity:
                for x in sorted(connectivity[atom1]):
                    if x != atom2:
                        for y in sorted(connectivity[atom2]):
                            if y != atom1 and y != x:
                                add_dihedral((x, atom1, atom2, y))

                        # Include paths where the new bond is the final edge.
                        for outer in sorted(connectivity.get(x, set())):
                            if outer != atom1:
                                add_dihedral((outer, x, atom1, atom2))

                for y in sorted(connectivity[atom2]):
                    if y != atom1:
                        # Include paths where the new bond is the first edge.
                        for outer in sorted(connectivity.get(y, set())):
                            if outer != atom2:
                                add_dihedral((atom1, atom2, y, outer))
        
        return sorted(dihedrals)

    def generate_crosslink_pairs(
        self,
        crosslink_dihedrals: List[Tuple[int, int, int, int]],
        connectivity: Dict[int, Set[int]],
    ) -> List[Tuple[int, int]]:
        """Generate Amber scaled 1-4 pairs introduced by crosslink paths."""
        # GROMACS/Amber retains scaled H-H 1-4 interactions as well as heavy-atom
        # pairs, so every unique three-bond endpoint pair must be considered.
        pairs: Set[Tuple[int, int]] = set()
        for atom1, _, _, atom4 in crosslink_dihedrals:
            # A ring can make the same endpoints only one or two bonds apart;
            # those shorter graph relationships must not receive a 1-4 pair.
            if atom4 in connectivity.get(atom1, set()):
                continue
            if any(atom4 in connectivity.get(mid, set()) for mid in connectivity.get(atom1, set())):
                continue

            pairs.add(tuple(sorted((atom1, atom4))))

        return sorted(pairs)

    def add_crosslink_topology_to_itp(
        self,
        itp_file: str,
        crosslink_pairs: List[Tuple[Crosslink, Crosslink]],
        merged_pdb_file: str
    ) -> None:
        """Add complete crosslink bonds, angles, proper dihedrals, and pairs."""
        if not crosslink_pairs:
            return

        LOG.debug(f"        Adding crosslink topology for {len(crosslink_pairs)} crosslink pairs to {itp_file}")

        try:
            mapped_pairs = self.find_atom_indices_for_crosslinks(itp_file, crosslink_pairs, merged_pdb_file)

            # Surface mapping failures because a dropped marker cannot receive
            # any of the graph-derived junction terms required for stable MD.
            total = len(crosslink_pairs)
            n_mapped = len(mapped_pairs)
            if n_mapped < total:
                LOG.error(
                    f"Crosslink mapping incomplete in {os.path.basename(itp_file)}: "
                    f"{n_mapped}/{total} pair(s) mapped, {total - n_mapped} dropped. "
                    f"Dropped crosslinks get no complete bonded junction (likely "
                    f"instability during equilibration). Check atom-name coverage in "
                    f"_is_crosslink_atom and the 5 A marker cutoff."
                )

            if not mapped_pairs:
                LOG.warning(f"No atom indices found for crosslink topology in {itp_file}")
                return

            valid_bonds: Set[Tuple[int, int]] = set()
            valid_bond_data: List[Dict] = []

            for (cl1, cl2), (atom1_idx, atom2_idx) in mapped_pairs:
                if atom1_idx == atom2_idx:
                    continue
                bond_key = tuple(sorted((atom1_idx, atom2_idx)))
                if bond_key not in valid_bonds:
                    valid_bonds.add(bond_key)
                    valid_bond_data.append({
                        'atoms': bond_key,
                        'cl1': cl1,
                        'cl2': cl2,
                        'original_indices': (atom1_idx, atom2_idx),
                    })

            if not valid_bond_data:
                LOG.warning(f"No valid crosslink topology to add to {itp_file}")
                return

            self._add_crosslink_bonds(itp_file, valid_bond_data)

            # Treat the complete graph-derived junction as mandatory: continuing
            # with a bond-only topology produces an unsafe, partially defined model.
            self._add_crosslink_bonded_terms(itp_file, valid_bond_data)

            LOG.debug(f"    Successfully added crosslink topology to {itp_file}")

        except Exception as e:
            LOG.error(f"Failed to add crosslink topology to {itp_file}: {str(e)}")
            # Surface topology failures to the pipeline instead of silently writing
            # files that can compile but fail later during minimization or LINCS.
            raise TopologyGenerationError(
                message=f"Failed to add complete crosslink topology to {itp_file}",
                original_error=e,
                error_code="TOP_ERR_001",
                context={"itp_file": itp_file},
            ) from e

    def _add_crosslink_bonds(self, itp_file: str, valid_bond_data: List[Dict]) -> None:
        """Add crosslink bonds using standard GROMACS format."""
        with open(itp_file, 'r') as f:
            lines = f.readlines()
        
        bonds_section_start = -1
        bonds_section_end = -1
        
        for i, line in enumerate(lines):
            if line.strip().startswith('[ bonds ]'):
                bonds_section_start = i
            elif bonds_section_start >= 0 and line.strip().startswith('[') and not line.strip().startswith('[ bonds ]'):
                bonds_section_end = i
                break
        
        if bonds_section_start >= 0:
            if bonds_section_end >= 0:
                last_content_line = bonds_section_end - 1
                while (last_content_line > bonds_section_start and 
                       (not lines[last_content_line].strip() or 
                        lines[last_content_line].strip().startswith(';'))):
                    last_content_line -= 1
                insert_pos = last_content_line + 1
            else:
                insert_pos = len(lines)
        else:
            insert_pos = -1
            for i, line in enumerate(lines):
                if line.strip().startswith('[ atoms ]'):
                    for j in range(i+1, len(lines)):
                        if lines[j].strip().startswith('['):
                            insert_pos = j
                            break
                    break
            
            if insert_pos >= 0:
                lines.insert(insert_pos, '\n[ bonds ]\n')
                lines.insert(insert_pos + 1, ';   ai    aj funct\n')
                insert_pos += 2
        
        if insert_pos >= 0:
            crosslink_entries = []
            for i, bond_data in enumerate(valid_bond_data):
                atom1_idx, atom2_idx = bond_data['atoms']
                cl1, cl2 = bond_data['cl1'], bond_data['cl2']
                
                comment = f"; Crosslink bond {i+1}: {cl1.resname}{cl1.resid}{cl1.chain} - {cl2.resname}{cl2.resid}{cl2.chain} (Type: {cl1.type}-{cl2.type})\n"
                bond_entry = f"{atom1_idx} {atom2_idx}     1\n"
                
                crosslink_entries.append(comment)
                crosslink_entries.append(bond_entry)
            
            for entry in reversed(crosslink_entries):
                lines.insert(insert_pos, entry)
            
            final_pos = insert_pos + len(crosslink_entries)
            if (final_pos < len(lines) and 
                lines[final_pos].strip().startswith('[') and 
                (final_pos == 0 or lines[final_pos - 1].strip())):
                lines.insert(final_pos, '\n')
        
        with open(itp_file, 'w') as f:
            f.writelines(lines)
            
    def _add_crosslink_exclusions(
        self,
        itp_file: str,
        valid_bond_data: List[Dict],
        cutoff: float = 4.5,
    ) -> None:
        """Legacy Cartesian exclusion writer retained for compatibility only.

        This method is intentionally no longer called by topology generation;
        complete bonded terms and scaled 1-4 pairs are now derived from the graph.

        nrexcl=3 only excludes atoms within 3 bonds along the bond graph. Covalently
        joining two residues (e.g. HLKNL: L4Y CE - L5Y NZ) brings several heavy atoms
        into close contact that are more than 3 bonds apart through the new bond, so
        they are NOT auto-excluded and can clash during equilibration. The legacy
        implementation excludes atom pairs within `cutoff` Angstrom and falls back
        to every inter-residue pair if matching coordinates are unavailable.
        """
        if not valid_bond_data:
            return

        with open(itp_file, "r") as f:
            lines = f.readlines()

        # Map atom index -> (residue_nr, residue_name) and residue -> [indices]
        atom_res: Dict[int, Tuple[int, str]] = {}
        res_atoms: Dict[Tuple[int, str], List[int]] = {}
        atoms_section = False
        for line in lines:
            s = line.strip()
            if s.startswith("[ atoms ]"):
                atoms_section = True
                continue
            if atoms_section and s.startswith("["):
                break
            if atoms_section and s and not s.startswith(";"):
                parts = s.split()
                if len(parts) >= 8:
                    idx = int(parts[0])
                    key = (int(parts[2]), parts[3])
                    atom_res[idx] = key
                    res_atoms.setdefault(key, []).append(idx)

        # Coordinates (Angstrom) from the matching GRO, if present
        gro_file = str(Path(itp_file).with_suffix(".gro"))
        coords: Dict[int, np.ndarray] = {}
        if os.path.exists(gro_file):
            with open(gro_file, "r") as f:
                glines = f.readlines()
            for line in glines[2:-1]:
                if len(line) >= 44:
                    try:
                        aidx = int(line[15:20].strip())
                        coords[aidx] = np.array([
                            float(line[20:28]) * 10,
                            float(line[28:36]) * 10,
                            float(line[36:44]) * 10,
                        ])
                    except (ValueError, IndexError):
                        continue

        # Build exclusion sets between each crosslinked residue pair
        excl: Dict[int, Set[int]] = {}
        pairs_added = 0
        for bond_data in valid_bond_data:
            a1, a2 = bond_data["atoms"]
            r1 = atom_res.get(a1)
            r2 = atom_res.get(a2)
            if not r1 or not r2 or r1 == r2:
                continue
            for i in res_atoms.get(r1, []):
                for j in res_atoms.get(r2, []):
                    if i == j:
                        continue
                    if coords:
                        pi, pj = coords.get(i), coords.get(j)
                        if pi is not None and pj is not None and np.linalg.norm(pi - pj) > cutoff:
                            continue
                    lo, hi = (i, j) if i < j else (j, i)
                    if hi not in excl.setdefault(lo, set()):
                        excl[lo].add(hi)
                        pairs_added += 1

        if not pairs_added:
            return

        # Locate an existing [ exclusions ] section (amber pdb2gmx output has none)
        start = end = -1
        for i, line in enumerate(lines):
            if line.strip().startswith("[ exclusions ]"):
                start = i
            elif start >= 0 and line.strip().startswith("[") and not line.strip().startswith("[ exclusions ]"):
                end = i
                break

        body = [f"{ai} " + " ".join(str(x) for x in sorted(excl[ai])) + "\n" for ai in sorted(excl)]

        if start >= 0:
            insert_at = end if end >= 0 else len(lines)
            for entry in reversed(body):
                lines.insert(insert_at, entry)
        else:
            lines.append("\n[ exclusions ]\n")
            lines.append("; crosslink through-space exclusions (beyond nrexcl)\n")
            lines.extend(body)

        with open(itp_file, "w") as f:
            f.writelines(lines)

        LOG.debug(
            f"Added {pairs_added} crosslink exclusion pair(s) "
            f"({'distance-filtered' if coords else 'all inter-residue'}) "
            f"to {os.path.basename(itp_file)}"
        )

    def _filter_angles_by_bonds(
        self,
        angles: List[Tuple[int, int, int]],
        bond_set: Set[Tuple[int, int]],
    ) -> List[Tuple[int, int, int]]:
        """Keep i–j–k only if (i–j) and (j–k) are real bonds."""
        def as_bond(a, b): return (a, b) if a < b else (b, a)
        out = []
        for i, j, k in angles:
            if as_bond(i, j) in bond_set and as_bond(j, k) in bond_set:
                out.append((i, j, k))
        return out

    def _filter_dihedrals_by_bonds(
        self,
        dihs: List[Tuple[int, int, int, int]],
        bond_set: Set[Tuple[int, int]],
    ) -> List[Tuple[int, int, int, int]]:
        """Keep i–j–k–l only if (i–j), (j–k) and (k–l) are real bonds."""
        def as_bond(a, b): return (a, b) if a < b else (b, a)
        out = []
        for i, j, k, l in dihs:
            if (as_bond(i, j) in bond_set and
                as_bond(j, k) in bond_set and
                as_bond(k, l) in bond_set):
                out.append((i, j, k, l))
        return out

    def _add_crosslink_bonded_terms(self, itp_file: str, valid_bond_data: List[Dict]) -> None:
        """Add complete graph-derived angles, dihedrals, and Amber 1-4 pairs."""
        try:
            existing_topology = self.parse_topology_sections(itp_file)

            all_bonds = existing_topology['bonds'].copy()
            crosslink_bonds = [tuple(bd['atoms']) for bd in valid_bond_data]
            all_bonds.extend(crosslink_bonds)

            as_bond = lambda a, b: (a, b) if a < b else (b, a)
            bond_set: Set[Tuple[int, int]] = {as_bond(a, b) for (a, b) in all_bonds}

            connectivity = self.build_connectivity_graph(all_bonds)

            proposed_angles = self.generate_crosslink_angles(crosslink_bonds, connectivity)
            proposed_dihedrals = self.generate_crosslink_dihedrals(crosslink_bonds, connectivity)

            angles_seq = self._filter_angles_by_bonds(proposed_angles, bond_set)
            diheds_seq = self._filter_dihedrals_by_bonds(proposed_dihedrals, bond_set)

            # Preserve hydrogen-containing and terminal-edge paths because the
            # published capped AGE topology contains both classes of terms.
            proposed_pairs = self.generate_crosslink_pairs(
                diheds_seq,
                connectivity,
            )

            # Canonical comparison prevents reverse-order duplicates already emitted
            # by pdb2gmx or by another crosslink sharing part of the same graph.
            canonical = lambda term: min(tuple(term), tuple(reversed(term)))
            existing_angles = {canonical(angle) for angle in existing_topology["angles"]}
            existing_diheds = {
                canonical(dihedral)
                for dihedral in existing_topology["proper_dihedrals"]
            }
            existing_pairs = {tuple(sorted(pair)) for pair in existing_topology["pairs"]}

            def unique_new(seq, existing, canonicalize):
                out = []
                seen = set()
                for t in seq:
                    key = canonicalize(t)
                    if key in existing or key in seen:
                        continue
                    seen.add(key)
                    out.append(key)
                return out

            crosslink_angles = unique_new(angles_seq, existing_angles, canonical)
            crosslink_dihedrals = unique_new(diheds_seq, existing_diheds, canonical)
            crosslink_pairs = unique_new(
                proposed_pairs,
                existing_pairs,
                lambda pair: tuple(sorted(pair)),
            )

            if not (crosslink_angles or crosslink_dihedrals or crosslink_pairs):
                return

            with open(itp_file, 'r') as f:
                lines = f.readlines()

            if crosslink_angles:
                lines = self._add_angles_to_lines(lines, crosslink_angles)
            if crosslink_dihedrals:
                lines = self._add_dihedrals_to_lines(lines, crosslink_dihedrals)
            if crosslink_pairs:
                # Scaled 1-4 pairs replace the former Cartesian exclusion workaround
                # and keep the Hamiltonian tied only to immutable bond connectivity.
                lines = self._add_pairs_to_lines(lines, crosslink_pairs)

            with open(itp_file, 'w') as f:
                f.writelines(lines)

        except Exception as e:
            # Let the required-term failure reach add_crosslink_topology_to_itp,
            # which aborts rather than leaving a bond-only topology on disk.
            raise RuntimeError(f"Could not add complete crosslink terms: {str(e)}") from e

    def _add_pairs_to_lines(
        self,
        lines: List[str],
        crosslink_pairs: List[Tuple[int, int]],
    ) -> List[str]:
        """Add graph-derived Amber scaled 1-4 pairs to topology lines."""
        if not crosslink_pairs:
            return lines

        pairs_section_start = -1
        pairs_section_end = -1
        for i, line in enumerate(lines):
            if line.strip().startswith('[ pairs ]'):
                pairs_section_start = i
            elif pairs_section_start >= 0 and line.strip().startswith('['):
                pairs_section_end = i
                break

        if pairs_section_start >= 0:
            insert_pos = pairs_section_end if pairs_section_end >= 0 else len(lines)
            # Keep the generated terms inside the existing section but after its
            # current content so the original pdb2gmx ordering remains unchanged.
            while insert_pos > pairs_section_start + 1 and not lines[insert_pos - 1].strip():
                insert_pos -= 1
        else:
            # A minimal or hand-written ITP may lack [ pairs ]; place the new
            # section directly after bonds, matching normal pdb2gmx topology order.
            insert_pos = self._find_section_end(lines, '[ bonds ]')
            lines.insert(insert_pos, '\n[ pairs ]\n')
            lines.insert(insert_pos + 1, ';  ai    aj funct\n')
            insert_pos += 2

        pair_entries = [
            '; Crosslink graph-derived 1-4 pairs\n',
            *(f"{atom1} {atom4}     1\n" for atom1, atom4 in crosslink_pairs),
        ]
        for entry in reversed(pair_entries):
            lines.insert(insert_pos, entry)

        return lines

    def _add_angles_to_lines(self, lines: List[str], crosslink_angles: List[Tuple[int, int, int]]) -> List[str]:
        """Add crosslink angles using standard GROMACS format."""
        if not crosslink_angles:
            return lines
            
        angles_section_start = -1
        angles_section_end = -1
        
        for i, line in enumerate(lines):
            if line.strip().startswith('[ angles ]'):
                angles_section_start = i
            elif angles_section_start >= 0 and line.strip().startswith('[') and not line.strip().startswith('[ angles ]'):
                angles_section_end = i
                break
        
        if angles_section_start >= 0:
            if angles_section_end >= 0:
                last_content_line = angles_section_end - 1
                while (last_content_line > angles_section_start and 
                       (not lines[last_content_line].strip() or 
                        lines[last_content_line].strip().startswith(';'))):
                    last_content_line -= 1
                insert_pos = last_content_line + 1
            else:
                insert_pos = len(lines)
        else:
            insert_pos = self._find_section_end(lines, '[ bonds ]')
            if insert_pos >= 0:
                lines.insert(insert_pos, '\n[ angles ]\n')
                lines.insert(insert_pos + 1, ';   ai    aj    ak funct\n')
                insert_pos += 2
        
        if insert_pos >= 0:
            angle_entries = []
            angle_entries.append("; Crosslink angles\n")
            for atom1, atom2, atom3 in crosslink_angles:
                angle_entry = f"{atom1} {atom2} {atom3}     1\n"
                angle_entries.append(angle_entry)
            
            for entry in reversed(angle_entries):
                lines.insert(insert_pos, entry)
            
            final_pos = insert_pos + len(angle_entries)
            if (final_pos < len(lines) and 
                lines[final_pos].strip().startswith('[') and 
                (final_pos == 0 or lines[final_pos - 1].strip())):
                lines.insert(final_pos, '\n')
        
        return lines

    def _add_dihedrals_to_lines(self, lines: List[str], crosslink_dihedrals: List[Tuple[int, int, int, int]]) -> List[str]:
        """Add graph-path crosslink dihedrals as Amber proper function 9."""
        if not crosslink_dihedrals:
            return lines

        dihedrals_section_start = -1
        dihedrals_section_end = -1
        for i, line in enumerate(lines):
            if line.strip().startswith('[ dihedrals ]'):
                dihedrals_section_start = i
            elif dihedrals_section_start >= 0 and line.strip().startswith('[') and not line.strip().startswith('[ dihedrals ]'):
                dihedrals_section_end = i
                break

        if dihedrals_section_start >= 0:
            if dihedrals_section_end >= 0:
                last_content_line = dihedrals_section_end - 1
                while (last_content_line > dihedrals_section_start and
                    (not lines[last_content_line].strip() or
                        lines[last_content_line].strip().startswith(';'))):
                    last_content_line -= 1
                insert_pos = last_content_line + 1
            else:
                insert_pos = len(lines)
        else:
            insert_pos = self._find_section_end(lines, '[ angles ]')
            lines.insert(insert_pos, '\n[ dihedrals ]\n')
            lines.insert(insert_pos + 1, ';   ai    aj    ak    al funct\n')
            insert_pos += 2

        dihedral_entries = []
        dihedral_entries.append("; Crosslink dihedrals\n")
        for a, b, c, d in crosslink_dihedrals:
            # A four-atom bonded path is a proper torsion even when it contains a
            # backbone-named atom; function 4 is reserved for explicit impropers.
            dihedral_entries.append(f"{a} {b} {c} {d}     9\n")

        for entry in reversed(dihedral_entries):
            lines.insert(insert_pos, entry)
        final_pos = insert_pos + len(dihedral_entries)
        if (final_pos < len(lines) and
            lines[final_pos].strip().startswith('[') and
            (final_pos == 0 or lines[final_pos - 1].strip())):
            lines.insert(final_pos, '\n')

        return lines

    def _find_section_end(self, lines: List[str], section_header: str) -> int:
        """Find the end of a given section."""
        for i, line in enumerate(lines):
            if line.strip().startswith(section_header):
                for j in range(i+1, len(lines)):
                    if lines[j].strip().startswith('['):
                        return j
        return len(lines)

    def ensure_posre_include(self, itp_path, group_id):
        """Normalize POSRES include placement."""
        from pathlib import Path
        itp_path = Path(itp_path)
        posre_name = f"posre_{group_id}.itp"
        posre_path = itp_path.parent / posre_name

        generic = itp_path.parent / "posre.itp"
        if not posre_path.exists() and generic.exists():
            try:
                shutil.copy2(generic, posre_path)
            except Exception as e:
                LOG.warning(f"Failed to normalize generic posre.itp -> {posre_name}: {e}")
        if not posre_path.exists():
            LOG.warning(f"Position restraint file not found for {group_id}: expected {posre_name}")
            return

        lines = itp_path.read_text().splitlines()

        new_lines = []
        skip_block = False
        for ln in lines:
            s = ln.strip()
            if s.startswith("#ifdef") and "POSRES" in s:
                if new_lines and new_lines[-1].strip().startswith(";") and (
                    "posre" in new_lines[-1].lower() or "position restraint" in new_lines[-1].lower()
                ):
                    new_lines.pop()
                    if new_lines and not new_lines[-1].strip():
                        new_lines.pop()
                skip_block = True
                continue
            if skip_block:
                if s.startswith("#endif"):
                    skip_block = False
                continue
            if s.startswith("#include") and "posre" in s:
                if new_lines and new_lines[-1].strip().startswith(";") and (
                    "posre" in new_lines[-1].lower() or "position restraint" in new_lines[-1].lower()
                ):
                    new_lines.pop()
                    if new_lines and not new_lines[-1].strip():
                        new_lines.pop()
                continue
            new_lines.append(ln)
        lines = new_lines

        block = [
            "",
            "; Include Position restraint file",
            "#ifdef POSRES",
            f'#include "{posre_name}"',
            "#endif",
            ""
        ]
        lines.extend(block)

        itp_path.write_text("\n".join(lines) + "\n")

    def write_itp(
        self, 
        itp_file: Union[str, Path], 
        molecule_name: str, 
        merged_pdb_file: Optional[str] = None,
        crosslink_pairs: Optional[List[Tuple[Crosslink, Crosslink]]] = None
    ) -> None:
        """Process and write Include Topology (ITP) file with crosslink bonds."""
        itp_file = Path(itp_file)
        
        with open(itp_file, 'r') as f:
            itp_model = f.readlines()

        try:
            itp_file.unlink()
        except Exception:
            pass
        
        output_file = itp_file.with_suffix(".itp")

        # pdb2gmx writes a single moleculetype block. GROMACS <2023 names it
        # "Protein_chain_A"; GROMACS >=2023 names it just "Protein". Match either,
        # anchored so comments/other lines don't trigger.
        molname_re = re.compile(r'^\s*Protein(?:_chain_\w+)?\s+\d+\s*$')

        with open(output_file, 'w') as f:
            write = False
            for line in itp_model:
                if 'Include water topology' in line:
                    break
                if write:
                    f.write(line)
                elif molname_re.match(line):
                    f.write('[ moleculetype ]\n')
                    f.write(f'{molecule_name}  3\n')
                    write = True

        if crosslink_pairs and merged_pdb_file:
            LOG.info(f"Adding {len(crosslink_pairs)} crosslink pairs to {output_file.name}")
            self.add_crosslink_topology_to_itp(str(output_file), crosslink_pairs, merged_pdb_file)

    def write_topology(self, topology_file: str, processed_groups: List[Tuple[str, str]]) -> None:
        """Generate AMBER99-ILDNP-STAR force field topology file for connected model groups."""
        if not processed_groups:
            raise ValueError("processed_groups cannot be empty")
        if not self.ff:
            raise ValueError("Force field (self.ff) is not set")
            
        with open(topology_file, 'w') as f:
            f.write('; Topology for Collagen Microfibril from Colbuilder 2.0\n')
            f.write(f'#include "./{self.ff}/forcefield.itp"\n')
            
            for group_type, group_id in processed_groups:
                itp_file = f"col_{group_id}.itp"
                if os.path.exists(itp_file):
                    f.write(f'#include "{itp_file}"\n')
            
            f.write(f'#include "./{self.ff}/ions.itp"\n')
            f.write(f'#include "./{self.ff}/tip3p.itp"\n')
            f.write('\n\n[ system ]\n ;name\nCollagen Microfibril in Water\n\n[ molecules ]\n;name  number\n')
            
            for group_type, group_id in processed_groups:
                itp_file = f"col_{group_id}.itp"
                if os.path.exists(itp_file):
                    f.write(f'col_{group_id}   1\n')

    def write_gro(self, gro_file: str, processed_groups: List[Tuple[str, str]]) -> None:
        """Write GRO file for connected model groups."""
        if not processed_groups:
            raise ValueError("processed_groups cannot be empty")

        all_atom_lines = []
        last_box_line = "   1.00000   1.00000   1.00000\n"

        for group_type, group_id in processed_groups:
            group_gro = f"col_{group_id}.gro"
            if os.path.exists(group_gro):
                with open(group_gro, 'r') as gro_f:
                    gro_lines = gro_f.readlines()
                    all_atom_lines.extend(gro_lines[2:-1])
                    last_box_line = gro_lines[-1]
                os.remove(group_gro)
            else:
                LOG.warning(f"GRO file not found for group: {group_id}")

        with open(gro_file, 'w') as f:
            f.write("GROMACS GRO-FILE\n")
            f.write(f"{len(all_atom_lines)}\n")
            for line in all_atom_lines:
                f.write(line)
            f.write(last_box_line)

        LOG.info(f"GRO file written with {len(all_atom_lines)} atoms from {len(processed_groups)} groups")


@timeit
async def build_amber99(system: System, config: ColbuilderConfig, file_manager: Optional[FileManager] = None) -> Amber:
    """Build an AMBER99 topology for the given molecular system."""
    ff = f"{config.force_field}sb-star-ildnp"
    ff_name = f"{ff}.ff"
    source_ff_dir = config.FORCE_FIELD_DIR / ff_name
    working_dir = Path.cwd()
    copied_ff_dir = working_dir / ff_name
    
    # Keep the established Amber path as the default. BondedAmber is isolated
    # in a subclass and selected only when explicitly configured.
    from colbuilder.core.topology.amber_bonded import create_amber

    amber = create_amber(
        system=system,
        ff=ff,
        crosslink_terms=getattr(config, "amber_crosslink_terms", "legacy"),
    )
    file_manager = file_manager or FileManager(config)
    steps = 3

    LOG.info(f'Step 1/{steps} Setting up Amber99 force field')
    try:
        if not copied_ff_dir.exists():
            if not source_ff_dir.exists():
                raise TopologyGenerationError(
                    message=f"Force field directory not found: {source_ff_dir}",
                    error_code="TOP_ERR_002",
                    context={"ff_dir": str(source_ff_dir)}
                )

            try:
                shutil.copytree(source_ff_dir, copied_ff_dir)
                for filename in REQUIRED_FF_FILES:
                    src_file = source_ff_dir / filename
                    if not src_file.exists():
                        raise TopologyGenerationError(
                            message=f"Required force field file not found: {filename}",
                            error_code="TOP_ERR_003",
                            context={"missing_file": filename}
                        )
                    dest_file = working_dir / filename
                    shutil.copy2(src_file, dest_file)

            except Exception as e:
                raise TopologyGenerationError(
                    message="Force field setup failed",
                    original_error=e,
                    error_code="TOP_ERR_002",
                    context={"ff_dir": str(source_ff_dir)}
                )

        LOG.info(f'Step 2/{steps} Grouping connected models and processing with GROMACS')
        
        connected_groups = amber.get_connected_groups()
        LOG.debug(f"    Found {len(connected_groups)} molecular groups: {connected_groups}")
        
        processed_groups = []

        for group in connected_groups:
            try:
                merge_result = amber.merge_connected_models(group)
                if merge_result is None:
                    LOG.warning(f"Skipping group {group} - merge failed")
                    continue
                
                model_type, group_id, crosslink_pairs = merge_result
                merge_pdb_path = working_dir / model_type / f"{group_id}.merge.pdb"
                
                if not merge_pdb_path.exists() or not os.path.getsize(merge_pdb_path):
                    LOG.error(f'Invalid merged PDB file: {merge_pdb_path}')
                    continue

                gmx_cmd = (f'export GMXLIB={working_dir} && gmx pdb2gmx -f {merge_pdb_path} '
                          f'-ignh -merge all -ff {ff} -water tip3p '
                          f'-p col_{group_id}.top -o col_{group_id}.gro '
                          f'-i posre_{group_id}.itp')
                
                result = await asyncio.create_subprocess_shell(
                    gmx_cmd,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE
                )
                stdout, stderr = await result.communicate()

                if result.returncode != 0:
                    LOG.error(f"GROMACS stderr for group {group}: {stderr.decode()}")
                    raise TopologyGenerationError(
                        message=f'GROMACS pdb2gmx failed for group {group}',
                        error_code="TOP_ERR_005",
                        context={
                            "group": str(group),
                            "stderr": stderr.decode()
                        }
                    )

                molecule_name = f"col_{group_id}"
                amber.write_itp(
                    itp_file=working_dir / f'col_{group_id}.top',
                    molecule_name=f'col_{group_id}',
                    merged_pdb_file=str(merge_pdb_path),
                    crosslink_pairs=crosslink_pairs
                )
                amber.ensure_posre_include(working_dir / f'col_{group_id}.itp', group_id)

                processed_groups.append((model_type, group_id))
                LOG.debug(f"    Successfully processed connected group {group} as {molecule_name}")

            except TopologyGenerationError:
                raise
            except Exception as e:
                LOG.error(f'Group {group} processing failed: {str(e)}')

        if not processed_groups:
            raise TopologyGenerationError(
                message='No model groups were successfully processed',
                error_code="TOP_ERR_006"
            )

        LOG.info(f'Step 3/{steps} Generating system topology files')
        try:
            topology_file = str(working_dir / f"collagen_fibril_{config.species}.top")
            gro_file = str(working_dir / f"collagen_fibril_{config.species}.gro")
            
            amber.write_topology(topology_file=topology_file, processed_groups=processed_groups)
            amber.write_gro(gro_file=gro_file, processed_groups=processed_groups)
            
            LOG.info(f"Successfully generated topology for {len(processed_groups)} molecular groups")
            LOG.debug(f"    Groups processed: {[group_id for _, group_id in processed_groups]}")

        except Exception as e:
            raise TopologyGenerationError(
                message='Final topology file generation failed',
                original_error=e,
                error_code="TOP_ERR_007",
                context={"output": config.species}
            )
            
        return amber
    
    except TopologyGenerationError:
        raise
    except Exception as e:
        raise TopologyGenerationError(
            message="Amber topology generation failed",
            original_error=e,
            error_code="TOP_ERR_001",
            context={"force_field": ff}
        )
