"""Persistent L2-KV experience bank, RBF-UCB policy recommender, and incumbent adoption."""

from dataclasses import asdict
import json
from math import exp, sqrt
import os
from pathlib import Path

from ...records import check
from .policy_space import KVPolicy, score_kv_trial

_WM_INDEX = {"off": 0.0, "dynamic": 0.5, "full_guard": 1.0}


def encode_kv_policy(policy):
    """Encode a KVPolicy into a bounded [0, 1] feature vector for kernel similarity."""
    return [
        1.0 if policy.enable_prefix_mode else 0.0,
        1.0 if policy.enable_subblock_checkpoint else 0.0,
        min(1.0, policy.instant_min / 2048.0),
        min(1.0, policy.low_min / 2048.0),
        min(1.0, policy.low_hits / 8.0),
        min(1.0, policy.dp_route_slack / 2.0),
        _WM_INDEX[policy.watermark_mode],
        min(1.0, policy.chunk_budget / 8192.0),
        min(1.0, policy.expert_cache_slots / 256.0),
    ]


def _sq_dist(a, b):
    return sum((x - y) ** 2 for x, y in zip(a, b))


class KVExperienceBank:
    """Stores paired KV trials and recommends the next KVPolicy via RBF-weighted UCB."""

    def __init__(self, records=None, incumbent=None, length_scale=0.65, beta=0.25, risk_weight=0.35):
        check(length_scale > 0.0, "length_scale")
        self.records = list(records or [])
        self.incumbent = incumbent  # dict(policy=..., score=...)
        self.length_scale = float(length_scale)
        self.beta = float(beta)
        self.risk_weight = float(risk_weight)

    def add_trial(self, context_features, policy, candidate_metrics, baseline_metrics, max_accuracy_drop=0):
        """Score and append one paired KV trial; returns the stored record."""
        scored = score_kv_trial(candidate_metrics, baseline_metrics, max_accuracy_drop=max_accuracy_drop)
        rec = {
            "context": [float(v) for v in context_features],
            "policy": asdict(policy),
            "metrics": dict(candidate_metrics),
            "score": scored["score"],
            "passed": scored["passed"],
            "risk": 0.0 if scored["passed"] else 1.0,
        }
        self.records.append(rec)
        return rec

    def adopt_if_better(self, record):
        """Adopt `record` as incumbent only if it passed all gates and beats current incumbent."""
        if not record.get("passed", False):
            return False
        score = float(record.get("score", 0.0))
        if self.incumbent is None or score > float(self.incumbent.get("score", 0.0)):
            self.incumbent = {"policy": dict(record["policy"]), "score": score}
            return True
        return False

    def predict(self, context_features, policy):
        """Predict (mean_score, std_uncertainty, mean_risk) via RBF kernel regression."""
        if not self.records:
            return 1.0, 1.0, 0.0
        target = [float(v) for v in context_features] + encode_kv_policy(policy)
        inv_2l2 = 1.0 / (2.0 * self.length_scale * self.length_scale)
        weights = []
        scores = []
        risks = []
        for rec in self.records[-128:]:
            pol = KVPolicy(**rec["policy"])
            vec = rec["context"] + encode_kv_policy(pol)
            w = exp(-_sq_dist(target, vec) * inv_2l2)
            weights.append(w)
            scores.append(float(rec["score"]))
            risks.append(float(rec["risk"]))
        w_sum = sum(weights)
        if w_sum <= 1e-12:
            return 1.0, 1.0, 0.0
        mean_s = sum(w * s for w, s in zip(weights, scores)) / w_sum
        mean_r = sum(w * r for w, r in zip(weights, risks)) / w_sum
        var_s = sum(w * ((s - mean_s) ** 2) for w, s in zip(weights, scores)) / w_sum
        # Uncertainty grows when nearest neighbor weight is small (unexplored region).
        max_w = max(weights)
        std_s = sqrt(max(0.0, var_s)) + (1.0 - max_w)
        return round(mean_s, 4), round(std_s, 4), round(mean_r, 4)

    def recommend(self, context_features, candidates):
        """Rank candidate KVPolicies by UCB score: `pred + beta * std - risk_weight * risk`."""
        check(bool(candidates), "candidates")
        ranked = []
        for pol in candidates:
            mean_s, std_s, mean_r = self.predict(context_features, pol)
            ucb = round(mean_s + self.beta * std_s - self.risk_weight * mean_r, 4)
            ranked.append({"policy": pol, "ucb": ucb, "pred_score": mean_s, "std": std_s, "risk": mean_r})
        ranked.sort(key=lambda r: -r["ucb"])
        return ranked[0], ranked

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        payload = {"count": len(self.records), "incumbent": self.incumbent, "records": self.records}
        tmp.write_text(json.dumps(payload, indent=2) + chr(10), encoding="utf8")
        os.replace(tmp, path)

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf8"))
        return cls(records=data.get("records", []), incumbent=data.get("incumbent"))
