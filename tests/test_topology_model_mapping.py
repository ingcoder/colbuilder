from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from colbuilder.colbuilder import _remap_extracted_models_to_system_ids
from colbuilder.core.geometry.model import Model
from colbuilder.core.geometry.system import System


class TopologyModelMappingTests(unittest.TestCase):
    def test_remaps_ter_ordinals_to_sparse_system_ids(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            type_dir = Path(temporary_directory)
            for ordinal in range(3):
                (type_dir / f"{ordinal}.pdb").write_text(f"MODEL {ordinal}\n")
                (type_dir / f"{ordinal}.caps.pdb").write_text(f"CAPS {ordinal}\n")

            system = System()
            for model_id in (0, 4, 9):
                system.add_model(Model(id=float(model_id), transformation=[]))

            _remap_extracted_models_to_system_ids(type_dir, system)

            self.assertEqual(
                sorted(path.name for path in type_dir.glob("[0-9]*.pdb")),
                [
                    "0.caps.pdb",
                    "0.pdb",
                    "4.caps.pdb",
                    "4.pdb",
                    "9.caps.pdb",
                    "9.pdb",
                ],
            )
            self.assertEqual((type_dir / "4.pdb").read_text(), "MODEL 1\n")
            self.assertEqual((type_dir / "9.caps.pdb").read_text(), "CAPS 2\n")


if __name__ == "__main__":
    unittest.main()
