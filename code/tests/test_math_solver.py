import unittest

from tools.math_solver import allocate_budget, evaluate_test_feasibility, guardrail_passes


class MathSolverTests(unittest.TestCase):
    def test_guardrail_operators_and_unknown(self):
        self.assertTrue(guardrail_passes(8, "<=", 8))
        self.assertFalse(guardrail_passes(9, "<=", 8))
        self.assertIsNone(guardrail_passes(None, "<=", 8))

    def test_cost_objective_caps_and_unknown_candidates(self):
        result = allocate_budget([
            {"ad_variant_id": "ad_fast", "scope_id": "s1", "primary_value": 4, "guardrail": True, "eligible": True, "max_spend_usd": 25},
            {"ad_variant_id": "ad_slow", "scope_id": "s2", "primary_value": 8, "guardrail": True, "eligible": True, "max_spend_usd": 100},
            {"ad_variant_id": "ad_unknown", "scope_id": "s3", "primary_value": 1, "guardrail": None, "eligible": True, "max_spend_usd": 100},
        ], 60)
        self.assertEqual(result["allocations"][0]["ad_variant_id"], "ad_fast")
        self.assertEqual(result["allocations"][0]["allocation_usd"], 25)
        self.assertEqual(result["allocations"][1]["allocation_usd"], 35)
        self.assertEqual(result["unallocated_budget_usd"], 0)

    def test_net_value_skips_negative_and_respects_quantum(self):
        result = allocate_budget([
            {"ad_variant_id": "negative", "scope_id": "s1", "primary_value": -1, "guardrail": True, "eligible": True, "max_spend_usd": 20},
            {"ad_variant_id": "positive", "scope_id": "s2", "primary_value": 3, "guardrail": True, "eligible": True, "max_spend_usd": 7},
        ], 10, objective="net_value", quantum_usd=2)
        self.assertEqual(result["allocations"][0]["ad_variant_id"], "positive")
        self.assertEqual(result["allocations"][0]["allocation_usd"], 6)
        self.assertEqual(result["unallocated_budget_usd"], 4)

    def test_scope_cap_is_shared_across_ads(self):
        result = allocate_budget([
            {"ad_variant_id": "a", "scope_id": "same", "primary_value": 2, "guardrail": True, "eligible": True, "max_spend_usd": 30, "scope_cap_usd": 30},
            {"ad_variant_id": "b", "scope_id": "same", "primary_value": 3, "guardrail": True, "eligible": True, "max_spend_usd": 30, "scope_cap_usd": 30},
        ], 50)
        self.assertEqual(sum(x["allocation_usd"] for x in result["allocations"]), 30)
        self.assertEqual(result["unallocated_budget_usd"], 20)

    def test_explicit_test_prices(self):
        result = evaluate_test_feasibility("Spend $40 per arm and a $10 setup fee; allow 1 day delivery and 1 day reporting", 100, "2026-06-01", "2026-06-03")
        self.assertEqual(result["estimated_cost_usd"], 90)
        self.assertTrue(result["fits_budget"])
        self.assertTrue(result["fits_deadline"])


if __name__ == "__main__":
    unittest.main()
