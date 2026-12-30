from unittest import TestCase

from recursinfer.level1.distributed.dp_router import (
    DualEMAPrefixTrie,
    RankLoadState,
    StickyDPPrefixRouter,
    build_dp_router,
    compare_dp_policies,
    generate_multi_tenant_workload,
    jains_fairness_index,
    recommend_dp_router_config,
    rolling_prefix_hashes,
    simulate_dp_routing,
    sweep_sticky_slack,
)


class DPRouterTests(TestCase):
    def test_rolling_prefix_hashes_respect_lookahead_and_divergence(self):
        base = list(range(1, 520))
        h1 = rolling_prefix_hashes(base, stride=128, lookahead=1)
        self.assertEqual([plen for _, plen in h1], [128, 256, 384, 512])

        # Diverging at token 300 keeps first two chunks identical and diverges at chunk 3.
        other = list(base)
        other[300] = 99999
        h2 = rolling_prefix_hashes(other, stride=128, lookahead=1)
        self.assertEqual(h1[0][0], h2[0][0])
        self.assertEqual(h1[1][0], h2[1][0])
        self.assertNotEqual(h1[2][0], h2[2][0])

    def test_dual_ema_trie_preserves_multi_rank_owners_and_ttl(self):
        trie = DualEMAPrefixTrie(stride=128, min_prefix=256, ttl_s=60.0)
        toks = list(range(1, 600))
        trie.record(toks, rank=0, now=10.0)
        trie.record(toks, rank=1, now=20.0)
        plen, owners, heat = trie.lookup(toks, now=25.0)
        self.assertEqual(plen, 512)
        self.assertEqual(set(owners.keys()), {0, 1})
        self.assertGreater(heat, 1.0)

        # After rank 0 expires (now=75 > 10+60) rank 1 stays warm.
        plen2, owners2, _ = trie.lookup(toks, now=75.0)
        self.assertEqual(plen2, 512)
        self.assertEqual(set(owners2.keys()), {1})

        # Explicit rank eviction clears remaining owner.
        self.assertGreater(trie.evict_rank(1), 0)
        self.assertEqual(trie.lookup(toks, now=76.0)[0], 0)

    def test_sticky_router_honors_affinity_load_slack_and_kv_spillover(self):
        router = StickyDPPrefixRouter(dp_size=2, load_slack=2.0, kv_spillover_ceiling=0.88)
        prefix = list(range(100, 700))
        d0 = router.route(prefix, [RankLoadState(0, 0, 0, 0.1), RankLoadState(1, 1, 0, 0.1)], now=0.0)
        self.assertEqual(d0.rank, 0)
        self.assertEqual(d0.reason, "cold_least_loaded")

        # Within load_slack=2.0 -> hits warm rank 0.
        d1 = router.route(prefix, [RankLoadState(0, 2, 0, 0.3), RankLoadState(1, 1, 0, 0.2)], now=1.0)
        self.assertEqual(d1.rank, 0)
        self.assertEqual(d1.reason, "prefix_hit")
        self.assertEqual(d1.matched_tokens, 512)

        # Exceeds load_slack -> spills to rank 1, while PRESERVING rank 0 as warm owner!
        d2 = router.route(prefix, [RankLoadState(0, 6, 0, 0.4), RankLoadState(1, 0, 0, 0.1)], now=2.0)
        self.assertEqual(d2.rank, 1)
        self.assertEqual(d2.reason, "spillover_load")
        _, owners, _ = router.trie.lookup(prefix, now=2.5)
        self.assertEqual(set(owners.keys()), {0, 1})

        # KV saturation on both warm ranks triggers spillover_kv.
        d3 = router.route(prefix, [RankLoadState(0, 1, 0, 0.92), RankLoadState(1, 0, 0, 0.90)], now=3.0)
        self.assertEqual(d3.reason, "spillover_kv")

    def test_multi_tenant_simulation_sticky_outperforms_round_robin(self):
        reqs = generate_multi_tenant_workload(
            num_tenants=10, turns_per_tenant=5, shared_prefix_tokens=1024,
            unique_tail_tokens=256, arrival_rate_rps=6.0, seed=42,
        )
        comp = compare_dp_policies(reqs, dp_size=4)
        by_pol = {row["policy"]: row for row in comp["summary"]}
        self.assertGreater(by_pol["prefix_sticky"]["token_hit_rate"], by_pol["round_robin"]["token_hit_rate"])
        self.assertLessEqual(by_pol["prefix_sticky"]["ttft_p95_ms"], by_pol["round_robin"]["ttft_p95_ms"])
        self.assertGreater(by_pol["prefix_sticky"]["jains_fairness"], 0.85)
        # Conservation invariant: sum(rank_counts) == total requests.
        sim = simulate_dp_routing(reqs, policy="power_of_two_prefix", dp_size=4)
        self.assertEqual(sum(sim["rank_counts"]), len(reqs))
        self.assertEqual(jains_fairness_index([10.0, 10.0, 10.0, 10.0]), 1.0)
        with self.assertRaises(ValueError):
            build_dp_router("unknown_policy")

    def test_aclgraph_decode_cap_spillover_and_dp2_tp1_les_slack_recommendation(self):
        # dp2-tp1-les recommends tight load_slack=1.0 and aclgraph_decode_cap=16.
        cfg = recommend_dp_router_config("dp2-tp1-les", les_slots=128, top_k_experts=8, dp_size=2)
        self.assertEqual(cfg["policy"], "prefix_sticky")
        self.assertEqual(cfg["load_slack"], 1.0)
        self.assertEqual(cfg["aclgraph_decode_cap"], 16)

        # Router spills off warm rank when warm rank hits aclgraph_decode_cap=16 while peer is below cap.
        router = StickyDPPrefixRouter(dp_size=2, load_slack=1.0, aclgraph_decode_cap=16)
        prefix = list(range(100, 700))
        router.route(prefix, [RankLoadState(0, 0, 0, 0.1), RankLoadState(1, 1, 0, 0.1)], now=0.0)
        d_cap = router.route(prefix, [RankLoadState(0, 16, 0, 0.4), RankLoadState(1, 15, 0, 0.4)], now=1.0)
        self.assertEqual(d_cap.rank, 1)
        self.assertEqual(d_cap.reason, "spillover_graph_cap")

        # Simulator with aclgraph_decode_cap=16 at c~32 boundary: Sticky(slack=1.0) eliminates
        # graph overflows and beats both RR and loose Sticky(slack=2.5) on throughput.
        reqs = generate_multi_tenant_workload(
            num_tenants=9, turns_per_tenant=12, shared_prefix_tokens=1536,
            unique_tail_tokens=192, output_tokens=64, arrival_rate_rps=6.0, seed=20261230,
        )
        rr = simulate_dp_routing(reqs, policy="round_robin", dp_size=2, aclgraph_decode_cap=16)
        st1 = simulate_dp_routing(
            reqs, policy="prefix_sticky", dp_size=2, aclgraph_decode_cap=16,
            router_kwargs=dict(load_slack=1.0),
        )
        st25 = simulate_dp_routing(
            reqs, policy="prefix_sticky", dp_size=2, aclgraph_decode_cap=16,
            router_kwargs=dict(load_slack=2.5),
        )
        self.assertGreater(st1["token_hit_rate"], rr["token_hit_rate"])
        self.assertLess(st1["mixed_batch_graph_breaks"], rr["mixed_batch_graph_breaks"])
        self.assertLess(st1["tpot_p50_ms"], rr["tpot_p50_ms"])
        self.assertLess(st1["ttft_p95_ms"], rr["ttft_p95_ms"])
        self.assertLessEqual(st1["graph_overflow_events"], rr["graph_overflow_events"])
        self.assertGreater(st1["estimated_tok_s"], rr["estimated_tok_s"])
        self.assertGreater(st1["estimated_tok_s"], st25["estimated_tok_s"])

        sw = sweep_sticky_slack(reqs, dp_size=2, slacks=(1.0, 2.5), aclgraph_decode_cap=16)
        self.assertEqual(sw["aclgraph_decode_cap"], 16)
        self.assertEqual(len(sw["rows"]), 2)
