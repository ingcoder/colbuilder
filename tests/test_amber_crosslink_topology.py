"""Regression tests for bond-derived Amber crosslink junction terms."""

from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from colbuilder.core.topology.amber import Amber
from colbuilder.core.topology.amber_bonded import BondedAmber, create_amber
from colbuilder.core.utils.config import ColbuilderConfig


# This 16-atom tree mirrors the published LGX-CE--AGS-NZ neighborhood:
# three LGX neighbors, two AGS neighbors, and each heavy branch's second shell.
CROSSLINK_BOND = (4, 5)
BASE_BONDS = [
    (1, 4), (2, 4), (3, 4),
    (5, 6), (5, 7),
    (1, 8), (1, 9), (1, 10),
    (6, 11), (6, 12), (6, 13),
    (7, 14), (7, 15), (7, 16),
]
HYDROGEN_ATOMS = {2, 3, 9, 10, 12, 14, 15}

# Exact reference sets make the test independent of the implementation under test.
EXPECTED_ANGLES = {
    (1, 4, 5), (2, 4, 5), (3, 4, 5), (4, 5, 6), (4, 5, 7),
}
EXPECTED_DIHEDRALS = {
    (1, 4, 5, 6), (1, 4, 5, 7),
    (2, 4, 5, 6), (2, 4, 5, 7),
    (3, 4, 5, 6), (3, 4, 5, 7),
    (5, 4, 1, 8), (5, 4, 1, 9), (5, 4, 1, 10),
    (4, 5, 6, 11), (4, 5, 6, 12), (4, 5, 6, 13),
    (4, 5, 7, 14), (4, 5, 7, 15), (4, 5, 7, 16),
}
EXPECTED_PAIRS = {
    (1, 6), (1, 7), (2, 6), (2, 7), (3, 6), (3, 7),
    (5, 8), (5, 9), (5, 10),
    (4, 11), (4, 12), (4, 13), (4, 14), (4, 15), (4, 16),
}

# Atom names retain the real LGX/AGS hydrogen pattern for realistic fixtures.
ATOM_DEFINITIONS = {
    1: ("CT", 1, "LGX", "CD"),
    2: ("H1", 1, "LGX", "HE1"),
    3: ("H1", 1, "LGX", "HE2"),
    4: ("CT", 1, "LGX", "CE"),
    5: ("N3", 2, "AGS", "NZ"),
    6: ("CT", 2, "AGS", "C15"),
    7: ("CT", 2, "AGS", "C17"),
    8: ("CT", 1, "LGX", "CG"),
    9: ("HC", 1, "LGX", "HD1"),
    10: ("HC", 1, "LGX", "HD2"),
    11: ("N*", 2, "AGS", "NH2"),
    12: ("H2", 2, "AGS", "H15"),
    13: ("C", 2, "AGS", "C16"),
    14: ("H1", 2, "AGS", "H171"),
    15: ("H1", 2, "AGS", "H172"),
    16: ("CT", 2, "AGS", "C18"),
}


def canonical(path):
    """Return the reversal-independent representation used by GROMACS paths."""
    path = tuple(path)
    return min(path, tuple(reversed(path)))


def section_rows(text: str, section_name: str):
    """Extract non-comment rows from one ITP section."""
    rows = []
    in_section = False
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("["):
            in_section = stripped == f"[ {section_name} ]"
        elif in_section and stripped and not stripped.startswith(";"):
            rows.append(stripped.split())
    return rows


def write_synthetic_itp(
    path: Path,
    atom_definitions=ATOM_DEFINITIONS,
    base_bonds=BASE_BONDS,
    hydrogen_atoms=HYDROGEN_ATOMS,
    extra_improper="1 4 5 6 4 105.4 0.75 1\n",
) -> None:
    """Write a tiny pre-crosslink ITP with one colliding-coordinate adversary."""
    lines = [
        "[ moleculetype ]\n",
        "; name nrexcl\n",
        "crosslink_smoke 3\n\n",
        "[ atoms ]\n",
        "; nr type resnr residue atom cgnr charge mass\n",
    ]
    for atom_index, (atom_type, resnr, residue, atom_name) in atom_definitions.items():
        # Masses are sufficient for parser-level integration; GROMACS coverage is
        # provided separately by the documented dynamic smoke test.
        mass = 1.008 if atom_index in hydrogen_atoms else 12.01
        lines.append(
            f"{atom_index:5d} {atom_type:>4s} {resnr:5d} {residue:>5s} "
            f"{atom_name:>5s} {atom_index:5d} 0.000000 {mass:.3f}\n"
        )

    lines.extend(["\n[ bonds ]\n", "; ai aj funct\n"])
    lines.extend(f"{atom1} {atom2} 1\n" for atom1, atom2 in base_bonds)
    lines.extend([
        "\n[ pairs ]\n",
        "; ai aj funct\n",
        "\n[ angles ]\n",
        "; ai aj ak funct\n",
        "\n[ dihedrals ]\n",
        "; Existing improper must not suppress the matching proper torsion.\n",
        extra_improper,
    ])
    path.write_text("".join(lines))


def write_overlapping_gro(path: Path, atom_definitions=ATOM_DEFINITIONS) -> None:
    """Write identical coordinates that would trigger the removed cutoff logic."""
    lines = ["Overlapping coordinates must not alter bonded terms\n", f"{len(atom_definitions)}\n"]
    for atom_index, (_, resnr, residue, atom_name) in atom_definitions.items():
        lines.append(
            f"{resnr:5d}{residue:<5.5s}{atom_name:>5.5s}{atom_index:5d}"
            "   0.000   0.000   0.000\n"
        )
    lines.append("   5.00000   5.00000   5.00000\n")
    path.write_text("".join(lines))


class AmberCrosslinkTopologyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.amber = BondedAmber()
        self.graph = self.amber.build_connectivity_graph(
            BASE_BONDS + [CROSSLINK_BOND]
        )

    def test_divalent_bonding_atoms_include_glucosepane_and_hlknl(self) -> None:
        # BondedAmber reuses Amber atom recognition; both divalent chemistries
        # must map CE/NZ onto the new intermolecular bond.
        amber = Amber()
        self.assertTrue(amber._is_crosslink_atom("CE", "LGX", "D"))
        self.assertTrue(amber._is_crosslink_atom("NZ", "AGS", "D"))
        self.assertTrue(amber._is_crosslink_atom("CE", "L4Y", "D"))
        self.assertTrue(amber._is_crosslink_atom("NZ", "L5Y", "D"))

    def test_implementation_selection_keeps_legacy_as_default(self) -> None:
        legacy = create_amber(None, None)
        self.assertIs(type(legacy), Amber)
        self.assertFalse(hasattr(legacy, "generate_crosslink_pairs"))
        self.assertIs(
            type(create_amber(None, None, crosslink_terms="bonded")),
            BondedAmber,
        )
        self.assertEqual(
            ColbuilderConfig(species="rattus_norvegicus").amber_crosslink_terms,
            "legacy",
        )
        self.assertEqual(
            ColbuilderConfig(
                species="rattus_norvegicus",
                amber_crosslink_terms="bonded",
            ).amber_crosslink_terms,
            "bonded",
        )

    def test_generates_complete_glucosepane_bonded_terms(self) -> None:
        # The exact sets catch omitted H paths and cases with the crosslink at a
        # terminal rather than central position in the proper dihedral.
        angles = self.amber.generate_crosslink_angles([CROSSLINK_BOND], self.graph)
        dihedrals = self.amber.generate_crosslink_dihedrals(
            [CROSSLINK_BOND], self.graph
        )
        pairs = self.amber.generate_crosslink_pairs(
            dihedrals, self.graph
        )

        self.assertEqual({canonical(angle) for angle in angles}, EXPECTED_ANGLES)
        self.assertEqual(
            {canonical(dihedral) for dihedral in dihedrals}, EXPECTED_DIHEDRALS
        )
        self.assertEqual(set(pairs), EXPECTED_PAIRS)

    def test_omits_pair_when_ring_has_shorter_path(self) -> None:
        # A proper length-three path still exists, but its endpoints are also two
        # bonds apart through atom 5 and therefore must not receive a 1-4 pair.
        ring_graph = self.amber.build_connectivity_graph(
            [(1, 2), (2, 3), (3, 4), (1, 5), (5, 4)]
        )
        pairs = self.amber.generate_crosslink_pairs(
            [(1, 2, 3, 4)], ring_graph
        )

        self.assertEqual(pairs, [])

    def test_retains_hydrogen_hydrogen_pair(self) -> None:
        # Amber topologies contain scaled H-H 1-4 interactions, so a crosslink
        # must not drop the pair merely because both path endpoints are hydrogens.
        pairs = self.amber.generate_crosslink_pairs(
            [(1, 2, 3, 4)],
            self.amber.build_connectivity_graph([(1, 2), (2, 3), (3, 4)]),
        )

        self.assertEqual(pairs, [(1, 4)])

    def test_writer_is_bond_derived_and_emits_complete_terms(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            itp_path = Path(temporary_directory) / "crosslink.itp"
            write_synthetic_itp(itp_path)
            write_overlapping_gro(itp_path.with_suffix(".gro"))

            lgx = SimpleNamespace(resname="LGX", resid=1, chain="A", type="D")
            ags = SimpleNamespace(resname="AGS", resid=2, chain="B", type="D")
            mapped = [((lgx, ags), CROSSLINK_BOND)]

            # Bypass coordinate mapping only; every topology-writing stage remains
            # real, including the old exclusion path this test is meant to reject.
            with patch.object(
                self.amber,
                "find_atom_indices_for_crosslinks",
                return_value=mapped,
            ):
                self.amber.add_crosslink_topology_to_itp(
                    str(itp_path), [(lgx, ags)], "unused.merge.pdb"
                )

            output = itp_path.read_text()
            parsed = self.amber.parse_topology_sections(str(itp_path))
            proper_rows = [
                row for row in section_rows(output, "dihedrals") if row[4] == "9"
            ]

            self.assertIn(list(CROSSLINK_BOND), parsed["bonds"])
            self.assertEqual(
                {canonical(angle) for angle in parsed["angles"]}, EXPECTED_ANGLES
            )
            self.assertEqual(
                {canonical(int(value) for value in row[:4]) for row in proper_rows},
                EXPECTED_DIHEDRALS,
            )
            self.assertEqual(len(proper_rows), len(EXPECTED_DIHEDRALS))
            self.assertEqual(
                {tuple(sorted(pair)) for pair in parsed["pairs"]}, EXPECTED_PAIRS
            )
            self.assertTrue(all(row[2] == "1" for row in section_rows(output, "pairs")))
            self.assertTrue(all(row[3] == "1" for row in section_rows(output, "angles")))
            self.assertNotIn("[ exclusions ]", output)

    def test_writer_emits_terms_for_two_hlknl_bonds(self) -> None:
        # An HLKNL component can contain two L4Y-CE--L5Y-NZ junctions. Each must
        # receive its own bond-derived angles, propers, and 1-4 pairs.
        offset = 16
        second_bond = (CROSSLINK_BOND[0] + offset, CROSSLINK_BOND[1] + offset)
        hlknl_atoms = {}
        hydrogen_atoms = set(HYDROGEN_ATOMS)
        for atom_index, (atom_type, resnr, residue, atom_name) in ATOM_DEFINITIONS.items():
            first_residue = "L4Y" if residue == "LGX" else "L5Y"
            hlknl_atoms[atom_index] = (atom_type, resnr, first_residue, atom_name)
            second_residue = "L4Y" if residue == "LGX" else "L5Y"
            hlknl_atoms[atom_index + offset] = (
                atom_type,
                resnr + 2,
                second_residue,
                atom_name,
            )
            if atom_index in HYDROGEN_ATOMS:
                hydrogen_atoms.add(atom_index + offset)

        base_bonds = list(BASE_BONDS) + [
            (atom1 + offset, atom2 + offset) for atom1, atom2 in BASE_BONDS
        ]
        expected_angles = EXPECTED_ANGLES | {
            tuple(atom + offset for atom in angle) for angle in EXPECTED_ANGLES
        }
        expected_dihedrals = EXPECTED_DIHEDRALS | {
            tuple(atom + offset for atom in dihedral)
            for dihedral in EXPECTED_DIHEDRALS
        }
        expected_pairs = EXPECTED_PAIRS | {
            tuple(sorted((atom1 + offset, atom2 + offset)))
            for atom1, atom2 in EXPECTED_PAIRS
        }

        with TemporaryDirectory() as temporary_directory:
            itp_path = Path(temporary_directory) / "hlknl.itp"
            write_synthetic_itp(
                itp_path,
                atom_definitions=hlknl_atoms,
                base_bonds=base_bonds,
                hydrogen_atoms=hydrogen_atoms,
            )
            write_overlapping_gro(itp_path.with_suffix(".gro"), hlknl_atoms)

            first_l4y = SimpleNamespace(resname="L4Y", resid=1, chain="A", type="D")
            first_l5y = SimpleNamespace(resname="L5Y", resid=2, chain="B", type="D")
            second_l4y = SimpleNamespace(resname="L4Y", resid=3, chain="A", type="D")
            second_l5y = SimpleNamespace(resname="L5Y", resid=4, chain="B", type="D")
            mapped = [
                ((first_l4y, first_l5y), CROSSLINK_BOND),
                ((second_l4y, second_l5y), second_bond),
            ]

            with patch.object(
                self.amber,
                "find_atom_indices_for_crosslinks",
                return_value=mapped,
            ):
                self.amber.add_crosslink_topology_to_itp(
                    str(itp_path),
                    [(first_l4y, first_l5y), (second_l4y, second_l5y)],
                    "unused.merge.pdb",
                )

            output = itp_path.read_text()
            parsed = self.amber.parse_topology_sections(str(itp_path))
            proper_rows = [
                row for row in section_rows(output, "dihedrals") if row[4] == "9"
            ]

            self.assertIn(list(CROSSLINK_BOND), parsed["bonds"])
            self.assertIn(list(second_bond), parsed["bonds"])
            self.assertEqual(
                {canonical(angle) for angle in parsed["angles"]}, expected_angles
            )
            self.assertEqual(
                {canonical(int(value) for value in row[:4]) for row in proper_rows},
                expected_dihedrals,
            )
            self.assertEqual(
                {tuple(sorted(pair)) for pair in parsed["pairs"]}, expected_pairs
            )
            self.assertNotIn("[ exclusions ]", output)


if __name__ == "__main__":
    unittest.main()
