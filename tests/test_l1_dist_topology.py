from unittest import TestCase

from recursinfer.level1.distributed.topology import (
    FABRIC_SPECS,
    ascend_a3_topology,
    check_devices,
    parse_devices,
    recommend_tp_placement,
    validate_device_groups,
)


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

    def test_parse_and_validate_device_groups(self):
        self.assertEqual(parse_devices("0, 1, 2, 3"), ("0", "1", "2", "3"))
        validate_device_groups((("0", "1"), ("2", "3")))
        with self.assertRaises(ValueError):
            validate_device_groups((("0", "1"), ("1", "2")))
        with self.assertRaises(ValueError):
            validate_device_groups((("0", "1"), ("2",)))

    def test_ascend_a3_two_die_intra_card_topology(self):
        topo = ascend_a3_topology(num_dies=2, devices="0,1", hbm_gb=64.0, shm_gb=16.0)
        self.assertEqual(topo.device_ids(), ("0", "1"))
        self.assertEqual(topo.card_groups(), {0: ("0", "1")})
        self.assertTrue(topo.is_intra_card(("0", "1")))
        link = topo.link_between("0", "1")
        self.assertEqual(link.fabric, "hccs_intra_card")
        self.assertEqual(link.bandwidth_gbps, FABRIC_SPECS["hccs_intra_card"][0])
        self.assertEqual(topo.domain_bandwidth_gbps(("0", "1")), 392.0)
        self.assertEqual(topo.domain_latency_us(("0", "1")), 1.8)
        desc = topo.describe()
        self.assertEqual(desc["num_dies"], 2)
        self.assertEqual(desc["num_cards"], 1)

    def test_multi_card_eight_die_placement_keeps_tp_intra_card(self):
        # Supply shuffled device IDs across 4 cards (8 dies).
        topo = ascend_a3_topology(num_dies=8, devices="7,0,5,2,1,6,3,4")
        self.assertEqual(len(topo.card_groups()), 4)
        self.assertEqual(len(topo.intra_card_pairs()), 4)
        self.assertFalse(topo.is_intra_card(("0", "2")))
        self.assertEqual(topo.link_between("0", "2").fabric, "hccs_mesh")

        groups = recommend_tp_placement(topo, tp=2, dp=4)
        self.assertEqual(groups, (("0", "1"), ("2", "3"), ("4", "5"), ("6", "7")))
        metrics = topo.placement_metrics(groups)
        self.assertEqual(metrics["intra_card_ratio"], 1.0)
        self.assertEqual(metrics["min_tp_bandwidth_gbps"], 392.0)
        self.assertTrue(metrics["dp_crosses_cards"])

        bad_groups = (("0", "2"), ("1", "3"), ("4", "6"), ("5", "7"))
        bad_metrics = topo.placement_metrics(bad_groups)
        self.assertEqual(bad_metrics["intra_card_ratio"], 0.0)
        self.assertEqual(bad_metrics["min_tp_bandwidth_gbps"], 196.0)

    def test_inter_node_roce_link_tier(self):
        topo = ascend_a3_topology(num_dies=4, devices="0,1,16,17", dies_per_node=16)
        self.assertEqual(topo.link_between("0", "1").fabric, "hccs_intra_card")
        self.assertEqual(topo.link_between("0", "16").fabric, "roce_inter_node")
        self.assertEqual(topo.domain_bandwidth_gbps(("0", "1", "16", "17")), 50.0)
        self.assertEqual(topo.domain_latency_us(("0", "1", "16", "17")), 12.0)
