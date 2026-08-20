from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from colbuilder.core.geometry.geometry_replacer import CrosslinkReplacer


def _atom_line(serial: int, chain: str) -> str:
    return (
        f"ATOM  {serial:5d}  CA  GLY {chain}{1:4d}    "
        f"{0.0:8.3f}{0.0:8.3f}{0.0:8.3f}  1.00  0.00           C  \n"
    )


class GeometryReplacerTests(unittest.TestCase):
    def test_restore_replaced_caps_terminators(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            tmp_path = Path(temporary_directory)
            caps_dir = tmp_path / "D"
            caps_dir.mkdir()
            caps_file = caps_dir / "5.caps.pdb"
            caps_file.write_text(
                "CRYST1   10.000   10.000   10.000  90.00  90.00  90.00 P 1           1\n"
                + _atom_line(1, "A")
                + _atom_line(2, "B")
                + _atom_line(3, "C")
                + "CONECT    1    2\nEND\n"
            )
            replace_file = tmp_path / "replace.txt"
            replace_file.write_text("5.caps.pdb LYS 286 C\n")

            CrosslinkReplacer._restore_replaced_caps_terminators(
                replace_file=replace_file,
                type_dir=caps_dir,
            )

            repaired = caps_file.read_text().splitlines()
            self.assertEqual(sum(line == "TER" for line in repaired), 3)
            self.assertEqual(repaired[-1], "END")
            self.assertFalse(any(line.startswith("CONECT") for line in repaired))


if __name__ == "__main__":
    unittest.main()
