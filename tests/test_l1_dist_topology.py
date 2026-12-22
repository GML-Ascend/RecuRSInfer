from unittest import TestCase

from recursinfer.level1.distributed.topology import check_devices


class TopologyTests(TestCase):
    def test_non_contiguous_and_disjoint_pairs(self):
        check_devices("0,5", "2,7")
        for group, peer in (
            ("2,2", None),
            ("0,1", "1,2"),
            ("0", None),
            ("0,1", ""),
            ("1,01", None),
        ):
            with self.assertRaises(ValueError):
                check_devices(group, peer)
