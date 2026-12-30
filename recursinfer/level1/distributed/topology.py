"""Topology descriptors, link-graph modeling, and placement checks (L1-DIST).

Preserves the legacy ``TP = 2`` constant and :func:`check_devices` signature
while adding multi-die Ascend 910C/A3 card-pair topology modeling, HCCS/RoCE
interconnect link graphs, and bandwidth-aware TP/DP placement selection.
"""

from dataclasses import asdict, dataclass

from ...records import check

TP = 2

# Default Ascend 910C / Atlas A3 interconnect tiers (unidirectional effective GB/s, base us).
FABRIC_SPECS = {
    "hccs_intra_card": (392.0, 1.8),
    "hccs_mesh": (196.0, 3.6),
    "roce_inter_node": (50.0, 12.0),
}


@dataclass(frozen=True)
class DieSpec:
    """Single Ascend DaVinci die inside a multi-die card / server topology."""

    device_id: str
    card_id: int
    die_on_card: int
    numa_node: int = 0
    hbm_gb: float = 64.0
    soc_arch: str = "ascend910_9391"


@dataclass(frozen=True)
class LinkSpec:
    """Directed/symmetric physical interconnect link between two dies."""

    src: str
    dst: str
    fabric: str
    bandwidth_gbps: float
    latency_us: float


@dataclass(frozen=True)
class Topology:
    """Multi-die Ascend hardware topology with card grouping and link graph."""

    name: str
    dies: tuple[DieSpec, ...]
    links: tuple[LinkSpec, ...]
    shm_gb: float = 16.0

    def device_ids(self) -> tuple[str, ...]:
        return tuple(d.device_id for d in self.dies)

    def die_map(self) -> dict[str, DieSpec]:
        return {d.device_id: d for d in self.dies}

    def card_groups(self) -> dict[int, tuple[str, ...]]:
        grouped: dict[int, list[str]] = {}
        for die in self.dies:
            grouped.setdefault(die.card_id, []).append(die.device_id)
        return {cid: tuple(ids) for cid, ids in sorted(grouped.items())}

    def intra_card_pairs(self) -> tuple[tuple[str, ...], ...]:
        return tuple(ids for ids in self.card_groups().values() if len(ids) >= 2)

    def link_between(self, a: str, b: str) -> LinkSpec:
        check(a != b, "Self-link requested")
        for link in self.links:
            if (link.src == a and link.dst == b) or (link.src == b and link.dst == a):
                return link
        raise ValueError(f"No link between devices {a} and {b}")

    def is_intra_card(self, devices) -> bool:
        ids = parse_devices(devices)
        dmap = self.die_map()
        check(all(d in dmap for d in ids), "Unknown device ID in group")
        return len({dmap[d].card_id for d in ids}) == 1

    def domain_bandwidth_gbps(self, devices) -> float:
        """Bottleneck pairwise bandwidth across a communication domain."""
        ids = parse_devices(devices)
        if len(ids) <= 1:
            return float("inf")
        bws = [
            self.link_between(ids[i], ids[j]).bandwidth_gbps
            for i in range(len(ids))
            for j in range(i + 1, len(ids))
        ]
        return min(bws)

    def domain_latency_us(self, devices) -> float:
        """Worst-case pairwise base latency across a communication domain."""
        ids = parse_devices(devices)
        if len(ids) <= 1:
            return 0.0
        lats = [
            self.link_between(ids[i], ids[j]).latency_us
            for i in range(len(ids))
            for j in range(i + 1, len(ids))
        ]
        return max(lats)

    def placement_metrics(self, device_groups: tuple[tuple[str, ...], ...]) -> dict:
        """Evaluate TP locality and inter-card traffic exposure of a placement."""
        validate_device_groups(device_groups)
        dmap = self.die_map()
        flat = [d for group in device_groups for d in group]
        check(all(d in dmap for d in flat), "Placement references unknown device")
        intra_groups = sum(1 for g in device_groups if self.is_intra_card(g))
        tp_bws = [
            self.domain_bandwidth_gbps(g) for g in device_groups if len(g) > 1
        ]
        dp_cross_cards = len({dmap[g[0]].card_id for g in device_groups}) > 1
        return dict(
            num_groups=len(device_groups),
            intra_card_groups=intra_groups,
            intra_card_ratio=intra_groups / len(device_groups) if device_groups else 1.0,
            min_tp_bandwidth_gbps=min(tp_bws) if tp_bws else float("inf"),
            dp_crosses_cards=dp_cross_cards,
            total_devices=len(flat),
        )

    def describe(self) -> dict:
        return dict(
            name=self.name,
            num_dies=len(self.dies),
            num_cards=len(self.card_groups()),
            shm_gb=self.shm_gb,
            dies=[asdict(d) for d in self.dies],
            links=[asdict(l) for l in self.links],
        )


def parse_devices(devices) -> tuple[str, ...]:
    """Parse comma-separated or sequence device IDs and enforce distinct decimals."""
    if isinstance(devices, str):
        ids = [part.strip() for part in devices.split(",")]
    else:
        ids = [str(part).strip() for part in devices]
    check(len(ids) > 0 and all(c.isdecimal() for c in ids), "Supply decimal device IDs")
    check(len(set(map(int, ids))) == len(ids), "Supply distinct devices")
    return tuple(ids)


def validate_device_groups(groups) -> None:
    """Ensure TP/DP device groups are non-empty, uniform-sized, and pairwise disjoint."""
    check(len(groups) > 0, "Supply at least one device group")
    sizes = set()
    seen = set()
    for group in groups:
        ids = parse_devices(group)
        sizes.add(len(ids))
        for dev in ids:
            key = int(dev)
            check(key not in seen, f"Duplicate device {dev} across groups")
            seen.add(key)
    check(len(sizes) == 1, "All device groups must have identical size")


def ascend_a3_topology(
    num_dies: int = 2,
    devices=None,
    hbm_gb: float = 64.0,
    shm_gb: float = 16.0,
    dies_per_card: int = 2,
    dies_per_node: int = 16,
    soc_arch: str = "ascend910_9391",
) -> Topology:
    """Build an Ascend 910C / Atlas A3 dual-die-per-card topology descriptor."""
    check(type(num_dies) is int and num_dies >= 1, "num_dies must be a positive int")
    check(type(dies_per_card) is int and dies_per_card >= 1, "dies_per_card must be >= 1")
    check(hbm_gb > 0 and shm_gb > 0, "hbm_gb and shm_gb must be positive")
    ids = parse_devices(devices) if devices is not None else tuple(str(i) for i in range(num_dies))
    check(len(ids) == num_dies, f"Expected {num_dies} devices, got {len(ids)}")

    dies = []
    for idx, dev in enumerate(ids):
        raw_id = int(dev)
        card_id = raw_id // dies_per_card
        die_on_card = raw_id % dies_per_card
        numa_node = (raw_id // (dies_per_card * 2)) % 2
        dies.append(
            DieSpec(
                device_id=dev,
                card_id=card_id,
                die_on_card=die_on_card,
                numa_node=numa_node,
                hbm_gb=float(hbm_gb),
                soc_arch=soc_arch,
            )
        )

    links = []
    for i in range(len(dies)):
        for j in range(i + 1, len(dies)):
            a, b = dies[i], dies[j]
            if a.card_id == b.card_id:
                fabric = "hccs_intra_card"
            elif (int(a.device_id) // dies_per_node) == (int(b.device_id) // dies_per_node):
                fabric = "hccs_mesh"
            else:
                fabric = "roce_inter_node"
            bw, lat = FABRIC_SPECS[fabric]
            links.append(
                LinkSpec(
                    src=a.device_id,
                    dst=b.device_id,
                    fabric=fabric,
                    bandwidth_gbps=bw,
                    latency_us=lat,
                )
            )
    return Topology(
        name=f"ascend-a3-{num_dies}die",
        dies=tuple(dies),
        links=tuple(links),
        shm_gb=float(shm_gb),
    )


def recommend_tp_placement(topology: Topology, tp: int, dp: int) -> tuple[tuple[str, ...], ...]:
    """Assign dies to ``dp`` TP-groups of size ``tp`` keeping TP traffic intra-card first."""
    check(type(tp) is int and tp >= 1 and type(dp) is int and dp >= 1, "tp and dp must be >= 1")
    check(tp * dp == len(topology.dies), f"tp*dp={tp * dp} != topology dies={len(topology.dies)}")
    # Order dies by (card_id, die_on_card) so intra-card partners stay contiguous.
    ordered = sorted(topology.dies, key=lambda d: (d.card_id, d.die_on_card, int(d.device_id)))
    ids = [d.device_id for d in ordered]
    groups = tuple(tuple(ids[i : i + tp]) for i in range(0, len(ids), tp))
    validate_device_groups(groups)
    return groups


def check_devices(devices, peer_devices=None):
    cards = set()
    for group in [devices] + ([peer_devices] if peer_devices is not None else []):
        ids = group.split(",")
        check(len(ids) == TP and all(c.isdecimal() for c in ids), "Supply two device IDs")
        cards.update(map(int, ids))
    check(len(cards) == (2 * TP if peer_devices else TP), "Supply distinct devices")
