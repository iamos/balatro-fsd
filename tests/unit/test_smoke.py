import unittest

import balatro_fsd


class SmokeUnitTest(unittest.TestCase):
    def test_package_version(self) -> None:
        self.assertEqual(balatro_fsd.__version__, "0.1.0")


if __name__ == "__main__":
    unittest.main()
