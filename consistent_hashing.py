"""
Advanced Consistent Hashing Ring
with Weighted Virtual Nodes & Bounded Loads

For: IF2120 Discrete Mathematics Paper

Name: Ghina Emelia Yantes
NIM: 13525119
Class: K01
"""

import hashlib
import math
import random
from collections import defaultdict


# ─────────────────────────────────────────────
# 1. SERVER MODEL
# ─────────────────────────────────────────────

class Server:
    """Represents a physical server with a capacity weight."""

    def __init__(self, server_id: str, capacity: int):
        self.id = server_id
        self.capacity = capacity  # e.g., in TB
        self.load = 0             # current number of keys assigned

    def __repr__(self):
        return f"Server({self.id}, cap={self.capacity}TB, load={self.load})"


# ─────────────────────────────────────────────
# 2. HASH FUNCTION
# ─────────────────────────────────────────────

RING_SIZE = 2**16  # 65536 positions on the ring

def ring_hash(key: str) -> int:
    """Map any string key to a position on the ring [0, RING_SIZE)."""
    digest = hashlib.md5(key.encode()).hexdigest()
    return int(digest, 16) % RING_SIZE


# ─────────────────────────────────────────────
# 3. WEIGHTED VIRTUAL NODE CALCULATION
# ─────────────────────────────────────────────

TOTAL_VIRTUAL_NODES = 150  # V_total across all servers

def compute_virtual_nodes(servers: list[Server]) -> dict[str, int]:
    """
    W_i = floor( (C_i / C_total) * V_total )

    Returns a dict: server_id -> number of virtual nodes
    """
    c_total = sum(s.capacity for s in servers)
    weights = {}
    allocated = 0

    for s in servers[:-1]:  # assign all but last
        w = math.floor((s.capacity / c_total) * TOTAL_VIRTUAL_NODES)
        weights[s.id] = w
        allocated += w

    # Last server gets the remainder to ensure sum == V_total
    weights[servers[-1].id] = TOTAL_VIRTUAL_NODES - allocated
    return weights


# ─────────────────────────────────────────────
# 4. CONSISTENT HASHING RING
# ─────────────────────────────────────────────

class ConsistentHashRing:
    """
    Advanced Consistent Hashing Ring with:
    - Weighted Virtual Nodes (proportional to server capacity)
    - Bounded Loads (hotspot mitigation via overflow routing)
    """

    def __init__(self, servers: list[Server], epsilon: float = 0.25):
        """
        epsilon: tolerance factor for bounded loads.
        L_max = ceil( (1 + epsilon) * (total_load / N) )
        """
        self.servers: dict[str, Server] = {s.id: s for s in servers}
        self.epsilon = epsilon

        # ring: sorted list of (position, server_id, virtual_node_index)
        self.ring: list[tuple[int, str, int]] = []
        self._build_ring()

    # ── Build / Rebuild ──────────────────────

    def _build_ring(self):
        """Populate the ring with virtual nodes for all servers."""
        self.ring.clear()
        weights = compute_virtual_nodes(list(self.servers.values()))

        for server_id, vnode_count in weights.items():
            for i in range(vnode_count):
                vnode_key = f"{server_id}#vnode{i}"
                pos = ring_hash(vnode_key)
                self.ring.append((pos, server_id, i))

        self.ring.sort(key=lambda x: x[0])

    # ── Core Lookup ──────────────────────────

    def _primary_server(self, key: str) -> str:
        """
        Standard consistent hashing lookup:
        find the first server clockwise from hash(key).
        """
        pos = ring_hash(key)

        # Binary search for first vnode position >= pos
        lo, hi = 0, len(self.ring) - 1
        result_idx = 0
        found = False

        while lo <= hi:
            mid = (lo + hi) // 2
            if self.ring[mid][0] >= pos:
                result_idx = mid
                found = True
                hi = mid - 1
            else:
                lo = mid + 1

        if not found:
            result_idx = 0  # wrap around

        return self.ring[result_idx][1]

    # ── Bounded Loads ────────────────────────

    def _load_threshold(self) -> int:
        """
        L_max = ceil( (1 + epsilon) * (total_load / N) )
        """
        n = len(self.servers)
        if n == 0:
            return 0
        total_load = sum(s.load for s in self.servers.values())
        return math.ceil((1 + self.epsilon) * (total_load / n))

    def assign(self, key: str) -> str:
        """
        Assign a key to a server using Bounded Loads:
        - Start from primary server (clockwise from hash(key))
        - If that server is overloaded (load >= L_max), move to next server on ring
        - Repeat until a non-overloaded server is found
        Returns the assigned server_id.
        """
        pos = ring_hash(key)
        threshold = self._load_threshold()

        # Find starting index (primary)
        lo, hi = 0, len(self.ring) - 1
        start_idx = 0
        found = False
        while lo <= hi:
            mid = (lo + hi) // 2
            if self.ring[mid][0] >= pos:
                start_idx = mid
                found = True
                hi = mid - 1
            else:
                lo = mid + 1
        if not found:
            start_idx = 0

        # Walk clockwise until non-overloaded server found
        visited = set()
        idx = start_idx
        while True:
            server_id = self.ring[idx][1]
            server = self.servers[server_id]

            # Accept if under threshold OR all servers visited (must assign somewhere)
            if server.load < threshold or server_id in visited or len(visited) >= len(self.servers):
                server.load += 1
                return server_id

            visited.add(server_id)
            idx = (idx + 1) % len(self.ring)

    # ── Server Add / Remove ──────────────────

    def add_server(self, server: Server):
        """Add a new server and rebuild the ring."""
        self.servers[server.id] = server
        self._build_ring()

    def remove_server(self, server_id: str):
        """Remove a server and rebuild the ring."""
        if server_id in self.servers:
            del self.servers[server_id]
            self._build_ring()

    # ── Statistics ───────────────────────────

    def load_distribution(self) -> dict[str, int]:
        return {sid: s.load for sid, s in self.servers.items()}

    def load_imbalance_ratio(self) -> float:
        """
        Imbalance Ratio = max_load / avg_load
        Ideal = 1.0 (perfectly balanced)
        """
        loads = [s.load for s in self.servers.values()]
        if not loads or sum(loads) == 0:
            return 0.0
        return max(loads) / (sum(loads) / len(loads))

    def reset_loads(self):
        for s in self.servers.values():
            s.load = 0

    def __repr__(self):
        return (f"ConsistentHashRing("
                f"servers={list(self.servers.keys())}, "
                f"vnodes={len(self.ring)}, "
                f"epsilon={self.epsilon})")


# ─────────────────────────────────────────────
# 5. EXPERIMENT RUNNER
# ─────────────────────────────────────────────

def experiment_normal_distribution(ring: ConsistentHashRing, n_keys: int = 10000):
    """Assign n_keys uniformly random keys and report load distribution."""
    ring.reset_loads()
    keys = [f"video:{random.randint(0, 10**9)}" for _ in range(n_keys)]
    for k in keys:
        ring.assign(k)
    return ring.load_distribution(), ring.load_imbalance_ratio()


def experiment_hotspot(ring: ConsistentHashRing,
                       n_normal: int = 9000,
                       n_hotspot: int = 1000):
    """
    Simulate a viral hotspot:
    - n_normal keys distributed uniformly
    - n_hotspot requests all for a SINGLE key (viral video)
    """
    ring.reset_loads()

    # Normal traffic
    for _ in range(n_normal):
        ring.assign(f"video:{random.randint(0, 10**9)}")

    # Hotspot: 1 viral video hammered with n_hotspot requests
    viral_key = "video:VIRAL_MEGA_HIT_2025"
    hotspot_assignments = defaultdict(int)
    for _ in range(n_hotspot):
        assigned = ring.assign(viral_key)
        hotspot_assignments[assigned] += 1

    return ring.load_distribution(), ring.load_imbalance_ratio(), dict(hotspot_assignments)


def experiment_server_failure(servers_config: list[tuple[str, int]],
                              n_keys: int = 5000,
                              removed_server: str = "S2"):
    """
    Measure rehash cost when a server is removed:
    - Assign n_keys to original ring, record assignments
    - Remove one server, re-assign all keys, count how many changed server
    """
    servers = [Server(sid, cap) for sid, cap in servers_config]
    ring = ConsistentHashRing(servers)

    keys = [f"video:{i}" for i in range(n_keys)]

    # Before
    before = {k: ring._primary_server(k) for k in keys}

    # Remove server
    ring.remove_server(removed_server)

    # After
    after = {k: ring._primary_server(k) for k in keys}

    changed = sum(1 for k in keys if before[k] != after[k])
    return changed, n_keys


# ─────────────────────────────────────────────
# 6. MAIN — RUN ALL EXPERIMENTS
# ─────────────────────────────────────────────

if __name__ == "__main__":
    random.seed(42)

    # Server cluster: heterogeneous capacities
    servers = [
        Server("S1", capacity=100),  # high-spec
        Server("S2", capacity=50),
        Server("S3", capacity=50),
        Server("S4", capacity=25),   # low-spec
    ]

    print("=" * 55)
    print("  Advanced Consistent Hashing Ring — Experiments")
    print("=" * 55)

    # -- Virtual node weights --
    weights = compute_virtual_nodes(servers)
    print("\n[1] Weighted Virtual Nodes")
    print(f"    Total V_total = {TOTAL_VIRTUAL_NODES}")
    c_total = sum(s.capacity for s in servers)
    for s in servers:
        print(f"    {s.id} (cap={s.capacity}TB): "
              f"W = floor({s.capacity}/{c_total} × {TOTAL_VIRTUAL_NODES}) = {weights[s.id]} vnodes")

    ring = ConsistentHashRing(servers, epsilon=0.25)

    # -- Experiment 1: Normal distribution --
    dist, imbalance = experiment_normal_distribution(ring, n_keys=10000)
    print("\n[2] Normal Load Distribution (10,000 keys)")
    for sid, load in sorted(dist.items()):
        bar = "█" * (load // 100)
        print(f"    {sid}: {load:5d} keys  {bar}")
    print(f"    Imbalance Ratio: {imbalance:.4f}  (ideal = 1.0)")

    # -- Experiment 2: Hotspot --
    dist2, imbalance2, hotspot_dist = experiment_hotspot(ring, n_normal=9000, n_hotspot=1000)
    print("\n[3] Hotspot Simulation (1,000 requests to 1 viral key)")
    print(f"    Viral key spread across servers (Bounded Loads effect):")
    for sid, cnt in sorted(hotspot_dist.items()):
        print(f"    {sid}: {cnt} hotspot requests absorbed")
    print(f"    Final Imbalance Ratio: {imbalance2:.4f}")

    # -- Experiment 3: Server failure --
    servers_config = [("S1", 100), ("S2", 50), ("S3", 50), ("S4", 25)]
    changed, total = experiment_server_failure(servers_config, n_keys=5000, removed_server="S2")
    pct = changed / total * 100
    expected_modular = total * (1 - 1/4) * 100  # worst case modular rehash
    print("\n[4] Server Failure Rehash Cost (remove S2 from 4-server ring)")
    print(f"    Keys affected:  {changed} / {total}  ({pct:.1f}%)")
    print(f"    Modular hashing would affect ~75% = {int(expected_modular/100)} keys")
    print(f"    Consistent hashing savings: ~{75 - pct:.1f}% fewer re-assignments")

    print("\n" + "=" * 55)
    print("  Done. See results above for paper data.")
    print("=" * 55)
