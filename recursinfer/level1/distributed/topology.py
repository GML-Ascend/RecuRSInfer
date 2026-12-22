"""Topology supported by the paired Ascend benchmark."""

from ...records import check

TP = 2


def check_devices(devices, peer_devices=None):
    cards = set()
    for group in [devices] + ([peer_devices] if peer_devices is not None else []):
        ids = group.split(",")
        check(len(ids) == TP and all(c.isdecimal() for c in ids), "Supply two device IDs")
        cards.update(map(int, ids))
    check(len(cards) == (2 * TP if peer_devices else TP), "Supply distinct devices")
