import unittest

from tools.sqlite_toolkit import SQLiteToolkit


class SQLiteToolkitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.toolkit = SQLiteToolkit()

    def test_request_and_brief_retrieval(self):
        request = self.toolkit.get_request("case_01", self.toolkit.dataset_dir / "sample_marketing_requests.csv")
        self.assertEqual(request["campaign_id"], "campaign_03")
        brief = self.toolkit.get_brief(request["campaign_id"])
        self.assertIn("Starbucks", brief["text"])
        self.assertTrue(brief["path"].endswith("starbucks.md"))

    def test_case_bundle_has_real_sources_and_respects_cutoff(self):
        request = self.toolkit.get_request("case_01", self.toolkit.dataset_dir / "sample_marketing_requests.csv")
        bundle = self.toolkit.summarize_case("case_01", request)
        self.assertTrue(bundle["scopes"])
        self.assertTrue(bundle["deliveries"])
        self.assertTrue(all(d["delivery_date"] <= request["as_of"] for d in bundle["deliveries"]))
        self.assertTrue(all(d["ad"].get("ad_id") for d in bundle["deliveries"]))
        for delivery in bundle["deliveries"]:
            self.assertTrue(all(report["reported_on"] <= request["as_of"] for report in delivery["outcomes"]))
            self.assertTrue(all(report["reported_on"] <= request["as_of"] for report in delivery["secondary_reports"]))

    def test_unknown_case_is_rejected(self):
        with self.assertRaises(KeyError):
            self.toolkit.get_case_bundle("case_not_real")


if __name__ == "__main__":
    unittest.main()
