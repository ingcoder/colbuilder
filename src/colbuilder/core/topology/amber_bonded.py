"""Optional bond-derived crosslink terms for Amber topologies.

The legacy :class:`Amber` implementation remains the default. ``BondedAmber``
overrides only crosslink-term generation and writing, allowing the new behavior
to be enabled and tested without changing established Amber workflows.
"""

import os
from typing import Dict, List, Optional, Set, Tuple

from colbuilder.core.geometry.crosslink import Crosslink
from colbuilder.core.geometry.system import System
from colbuilder.core.topology.amber import Amber
from colbuilder.core.utils.exceptions import TopologyGenerationError
from colbuilder.core.utils.logger import setup_logger


LOG = setup_logger(__name__)


class BondedAmber(Amber):
    """Amber builder that derives crosslink terms from the bonds."""

    def parse_topology_sections(
        self, itp_file: str
    ) -> Dict[str, List[List[int]]]:
        """Parse bonded topology, including scaled 1-4 pairs."""
        topology = {
            "bonds": [],
            "pairs": [],
            "angles": [],
            "dihedrals": [],
            "proper_dihedrals": [],
        }

        try:
            with open(itp_file, "r") as file_handle:
                lines = file_handle.readlines()
        except Exception as exc:
            LOG.warning(f"Could not read {itp_file}: {exc}")
            return topology

        current_section = None
        for line in lines:
            line = line.strip()
            if not line or line.startswith(";"):
                continue

            if line.startswith("[ bonds ]"):
                current_section = "bonds"
            elif line.startswith("[ pairs ]"):
                current_section = "pairs"
            elif line.startswith("[ angles ]"):
                current_section = "angles"
            elif line.startswith("[ dihedrals ]"):
                current_section = "dihedrals"
            elif line.startswith("["):
                current_section = None
            elif current_section:
                parts = line.split()
                try:
                    if len(parts) >= 3 and current_section == "bonds":
                        topology["bonds"].append(
                            [int(parts[0]), int(parts[1])]
                        )
                    elif len(parts) >= 3 and current_section == "pairs":
                        topology["pairs"].append(
                            [int(parts[0]), int(parts[1])]
                        )
                    elif len(parts) >= 4 and current_section == "angles":
                        topology["angles"].append(
                            [int(parts[0]), int(parts[1]), int(parts[2])]
                        )
                    elif len(parts) >= 5 and current_section == "dihedrals":
                        dihedral = [
                            int(parts[0]),
                            int(parts[1]),
                            int(parts[2]),
                            int(parts[3]),
                        ]
                        topology["dihedrals"].append(dihedral)
                        # An improper may use the same atoms as a proper and must
                        # not suppress generation of the proper torsion.
                        if int(parts[4]) in {1, 3, 5, 8, 9}:
                            topology["proper_dihedrals"].append(dihedral)
                except (ValueError, IndexError):
                    continue

        return topology

    def generate_crosslink_angles(
        self,
        crosslink_bonds: List[Tuple[int, int]],
        connectivity: Dict[int, Set[int]],
    ) -> List[Tuple[int, int, int]]:
        """Generate every angle containing a new crosslink bond."""
        angles: Set[Tuple[int, int, int]] = set()

        def add_angle(angle: Tuple[int, int, int]) -> None:
            angles.add(min(angle, tuple(reversed(angle))))

        for atom1, atom2 in crosslink_bonds:
            for neighbor in connectivity.get(atom1, set()):
                if neighbor != atom2:
                    add_angle((neighbor, atom1, atom2))

            for neighbor in connectivity.get(atom2, set()):
                if neighbor != atom1:
                    add_angle((atom1, atom2, neighbor))

        return sorted(angles)

    def generate_crosslink_dihedrals(
        self,
        crosslink_bonds: List[Tuple[int, int]],
        connectivity: Dict[int, Set[int]],
    ) -> List[Tuple[int, int, int, int]]:
        """Generate every simple four-atom path containing a crosslink bond."""
        dihedrals: Set[Tuple[int, int, int, int]] = set()

        def add_dihedral(dihedral: Tuple[int, int, int, int]) -> None:
            if len(set(dihedral)) == 4:
                dihedrals.add(min(dihedral, tuple(reversed(dihedral))))

        for atom1, atom2 in crosslink_bonds:
            if atom1 not in connectivity or atom2 not in connectivity:
                continue

            for neighbor1 in sorted(connectivity[atom1]):
                if neighbor1 == atom2:
                    continue

                for neighbor2 in sorted(connectivity[atom2]):
                    if neighbor2 != atom1 and neighbor2 != neighbor1:
                        add_dihedral((neighbor1, atom1, atom2, neighbor2))

                # The crosslink can also be the final edge of a proper torsion.
                for outer in sorted(connectivity.get(neighbor1, set())):
                    if outer != atom1:
                        add_dihedral((outer, neighbor1, atom1, atom2))

            for neighbor2 in sorted(connectivity[atom2]):
                if neighbor2 == atom1:
                    continue

                # The crosslink can also be the first edge of a proper torsion.
                for outer in sorted(connectivity.get(neighbor2, set())):
                    if outer != atom2:
                        add_dihedral((atom1, atom2, neighbor2, outer))

        return sorted(dihedrals)

    def generate_crosslink_pairs(
        self,
        crosslink_dihedrals: List[Tuple[int, int, int, int]],
        connectivity: Dict[int, Set[int]],
    ) -> List[Tuple[int, int]]:
        """Generate Amber scaled 1-4 pairs introduced by crosslink paths."""
        pairs: Set[Tuple[int, int]] = set()
        for atom1, _, _, atom4 in crosslink_dihedrals:
            # Do not add a 1-4 pair if a ring connects the endpoints by only one
            # or two bonds.
            if atom4 in connectivity.get(atom1, set()):
                continue
            if any(
                atom4 in connectivity.get(middle, set())
                for middle in connectivity.get(atom1, set())
            ):
                continue

            pairs.add(tuple(sorted((atom1, atom4))))

        return sorted(pairs)

    def add_crosslink_topology_to_itp(
        self,
        itp_file: str,
        crosslink_pairs: List[Tuple[Crosslink, Crosslink]],
        merged_pdb_file: str,
    ) -> None:
        """Add complete bond-derived terms for each mapped crosslink."""
        if not crosslink_pairs:
            return

        LOG.debug(
            "Adding bonded crosslink topology for %d pair(s) to %s",
            len(crosslink_pairs),
            itp_file,
        )

        try:
            mapped_pairs = self.find_atom_indices_for_crosslinks(
                itp_file, crosslink_pairs, merged_pdb_file
            )

            total = len(crosslink_pairs)
            mapped_count = len(mapped_pairs)
            if mapped_count < total:
                LOG.error(
                    "Crosslink mapping incomplete in %s: %d/%d pair(s) mapped, "
                    "%d dropped",
                    os.path.basename(itp_file),
                    mapped_count,
                    total,
                    total - mapped_count,
                )

            if not mapped_pairs:
                LOG.warning(
                    f"No atom indices found for crosslink topology in {itp_file}"
                )
                return

            valid_bonds: Set[Tuple[int, int]] = set()
            valid_bond_data: List[Dict] = []
            for (crosslink1, crosslink2), (
                atom1_index,
                atom2_index,
            ) in mapped_pairs:
                if atom1_index == atom2_index:
                    continue

                bond = tuple(sorted((atom1_index, atom2_index)))
                if bond not in valid_bonds:
                    valid_bonds.add(bond)
                    valid_bond_data.append(
                        {
                            "atoms": bond,
                            "cl1": crosslink1,
                            "cl2": crosslink2,
                            "original_indices": (
                                atom1_index,
                                atom2_index,
                            ),
                        }
                    )

            if not valid_bond_data:
                LOG.warning(f"No valid crosslink topology to add to {itp_file}")
                return

            self._add_crosslink_bonds(itp_file, valid_bond_data)
            self._add_bonded_crosslink_terms(itp_file, valid_bond_data)
            LOG.debug(f"Successfully added bonded crosslink topology to {itp_file}")

        except Exception as exc:
            LOG.error(
                f"Failed to add bonded crosslink topology to {itp_file}: {exc}"
            )
            raise TopologyGenerationError(
                message=(
                    f"Failed to add complete bonded crosslink topology to "
                    f"{itp_file}"
                ),
                original_error=exc,
                error_code="TOP_ERR_001",
                context={"itp_file": itp_file},
            ) from exc

    def _add_bonded_crosslink_terms(
        self, itp_file: str, valid_bond_data: List[Dict]
    ) -> None:
        """Add complete bond-derived angles, dihedrals, and 1-4 pairs."""
        try:
            existing_topology = self.parse_topology_sections(itp_file)
            all_bonds = existing_topology["bonds"].copy()
            crosslink_bonds = [
                tuple(bond_data["atoms"]) for bond_data in valid_bond_data
            ]
            all_bonds.extend(crosslink_bonds)

            def as_bond(atom1: int, atom2: int) -> Tuple[int, int]:
                return (
                    (atom1, atom2)
                    if atom1 < atom2
                    else (atom2, atom1)
                )

            bond_set = {as_bond(atom1, atom2) for atom1, atom2 in all_bonds}
            connectivity = self.build_connectivity_graph(all_bonds)

            proposed_angles = self.generate_crosslink_angles(
                crosslink_bonds, connectivity
            )
            proposed_dihedrals = self.generate_crosslink_dihedrals(
                crosslink_bonds, connectivity
            )
            angles = self._filter_angles_by_bonds(
                proposed_angles, bond_set
            )
            dihedrals = self._filter_dihedrals_by_bonds(
                proposed_dihedrals, bond_set
            )
            proposed_pairs = self.generate_crosslink_pairs(
                dihedrals, connectivity
            )

            def canonical(term: Tuple[int, ...]) -> Tuple[int, ...]:
                return min(tuple(term), tuple(reversed(term)))

            existing_angles = {
                canonical(tuple(angle))
                for angle in existing_topology["angles"]
            }
            existing_dihedrals = {
                canonical(tuple(dihedral))
                for dihedral in existing_topology["proper_dihedrals"]
            }
            existing_pairs = {
                tuple(sorted(pair)) for pair in existing_topology["pairs"]
            }

            def unique_new(
                terms: List[Tuple],
                existing: Set[Tuple],
                canonicalize,
            ) -> List[Tuple]:
                result = []
                seen = set()
                for term in terms:
                    key = canonicalize(term)
                    if key in existing or key in seen:
                        continue
                    seen.add(key)
                    result.append(key)
                return result

            new_angles = unique_new(angles, existing_angles, canonical)
            new_dihedrals = unique_new(
                dihedrals, existing_dihedrals, canonical
            )
            new_pairs = unique_new(
                proposed_pairs,
                existing_pairs,
                lambda pair: tuple(sorted(pair)),
            )

            if not (new_angles or new_dihedrals or new_pairs):
                return

            with open(itp_file, "r") as file_handle:
                lines = file_handle.readlines()

            if new_angles:
                lines = self._add_angles_to_lines(lines, new_angles)
            if new_dihedrals:
                lines = self._add_dihedrals_to_lines(lines, new_dihedrals)
            if new_pairs:
                lines = self._add_pairs_to_lines(lines, new_pairs)

            with open(itp_file, "w") as file_handle:
                file_handle.writelines(lines)

        except Exception as exc:
            raise RuntimeError(
                f"Could not add complete bonded crosslink terms: {exc}"
            ) from exc

    def _add_pairs_to_lines(
        self,
        lines: List[str],
        crosslink_pairs: List[Tuple[int, int]],
    ) -> List[str]:
        """Add bond-derived Amber scaled 1-4 pairs to topology lines."""
        if not crosslink_pairs:
            return lines

        section_start = -1
        section_end = -1
        for index, line in enumerate(lines):
            if line.strip().startswith("[ pairs ]"):
                section_start = index
            elif section_start >= 0 and line.strip().startswith("["):
                section_end = index
                break

        if section_start >= 0:
            insert_position = (
                section_end if section_end >= 0 else len(lines)
            )
            while (
                insert_position > section_start + 1
                and not lines[insert_position - 1].strip()
            ):
                insert_position -= 1
        else:
            insert_position = self._find_section_end(lines, "[ bonds ]")
            lines.insert(insert_position, "\n[ pairs ]\n")
            lines.insert(insert_position + 1, ";  ai    aj funct\n")
            insert_position += 2

        entries = [
            "; Crosslink bond-derived 1-4 pairs\n",
            *(
                f"{atom1} {atom4}     1\n"
                for atom1, atom4 in crosslink_pairs
            ),
        ]
        for entry in reversed(entries):
            lines.insert(insert_position, entry)

        return lines

    def _add_dihedrals_to_lines(
        self,
        lines: List[str],
        crosslink_dihedrals: List[Tuple[int, int, int, int]],
    ) -> List[str]:
        """Add bond-path crosslink dihedrals as Amber proper function 9."""
        if not crosslink_dihedrals:
            return lines

        section_start = -1
        section_end = -1
        for index, line in enumerate(lines):
            if line.strip().startswith("[ dihedrals ]"):
                section_start = index
            elif (
                section_start >= 0
                and line.strip().startswith("[")
                and not line.strip().startswith("[ dihedrals ]")
            ):
                section_end = index
                break

        if section_start >= 0:
            if section_end >= 0:
                last_content_line = section_end - 1
                while (
                    last_content_line > section_start
                    and (
                        not lines[last_content_line].strip()
                        or lines[last_content_line].strip().startswith(";")
                    )
                ):
                    last_content_line -= 1
                insert_position = last_content_line + 1
            else:
                insert_position = len(lines)
        else:
            insert_position = self._find_section_end(lines, "[ angles ]")
            lines.insert(insert_position, "\n[ dihedrals ]\n")
            lines.insert(
                insert_position + 1,
                ";   ai    aj    ak    al funct\n",
            )
            insert_position += 2

        entries = ["; Crosslink dihedrals\n"]
        entries.extend(
            f"{atom1} {atom2} {atom3} {atom4}     9\n"
            for atom1, atom2, atom3, atom4 in crosslink_dihedrals
        )

        for entry in reversed(entries):
            lines.insert(insert_position, entry)

        final_position = insert_position + len(entries)
        if (
            final_position < len(lines)
            and lines[final_position].strip().startswith("[")
            and (
                final_position == 0
                or lines[final_position - 1].strip()
            )
        ):
            lines.insert(final_position, "\n")

        return lines


def create_amber(
    system: Optional[System],
    ff: Optional[str],
    crosslink_terms: str = "legacy",
) -> Amber:
    """Create the selected Amber implementation."""
    if crosslink_terms == "bonded":
        return BondedAmber(system=system, ff=ff)
    return Amber(system=system, ff=ff)
