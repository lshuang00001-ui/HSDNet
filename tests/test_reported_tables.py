"""Check arithmetic and agreements between the original experimental tables."""

from pathlib import Path
from statistics import mean
from unittest import TestCase


RESULTS = Path(__file__).resolve().parents[1] / "results"
METRICS = ("precision", "recall", "map@0.5", "map@0.5:0.95")


def rows(filename, column):
    """Read rows by a distinguishing column, independent of headings and alignment."""
    header = []
    for line in (RESULTS / filename).read_text(encoding="utf-8").splitlines():
        if "|" not in line:
            header = []
            continue
        cells = [cell.strip(" *`").lower() for cell in line.strip().strip("|").split("|")]
        if not header:
            header = cells
        elif column in header and not all(cell.strip(":-") == "" for cell in cells):
            yield dict(zip(header, cells, strict=True))


class ReportedTablesTest(TestCase):
    def test_original_hsdnet_summary(self):
        # Article Tables 3 and 4 are the reference for the published measurements.
        reference = next(r for r in rows("main_results.md", "fps") if r["model"] == "hsdnet")
        self.assertEqual([reference[k] for k in ("layers", "params/m", "flops/g", "fps")],
                         ["235", "2.80", "10.5", "198"])
        summary = next(r for r in rows("../README.md", "gflops") if r["model"] == "hsdnet")
        self.assertEqual(summary["layers"], reference["layers"])
        self.assertEqual(summary["parameters"], reference["params/m"] + " m")
        self.assertEqual(summary["gflops"], reference["flops/g"])
        for key in METRICS:
            self.assertAlmostEqual(float(summary[key].rstrip("%")), 100 * float(reference[key]))
        deployment = {r["metric"]: r["result"] for r in rows("deployment_results.md", "metric")}
        self.assertEqual(deployment["single-model fps on windows platform"], reference["fps"])
        self.assertEqual(deployment["stable fps on linux edge device"], "28")

    def test_category_means_match_overall_map(self):
        overall = {r["model"]: float(r["map@0.5"]) for r in rows("main_results.md", "fps")}
        classes = ("insulator", "broken", "flashover", "hammer", "corrode", "nest")
        by_class = list(rows("main_results.md", "hammer"))
        self.assertEqual(len(by_class), 4)
        for row in by_class:
            model = row["model"].removesuffix(" baseline")
            with self.subTest(model=model):
                average = mean(float(row[c]) for c in classes)
                self.assertAlmostEqual(average / 100, overall[model], places=3)
        for category in classes:
            best = max(by_class, key=lambda row: float(row[category]))
            self.assertEqual(best["model"], "hsdnet", category)

    def test_cross_dataset_means(self):
        data = "cross_dataset_results.md"
        summary = {r["dataset"]: r for r in rows(data, "model") if r["model"] == "hsdnet"}
        samples = list(rows(data, "instances"))
        for dataset in ("mpid", "plad", "datasetninja"):
            group = [r for r in samples if r["dataset"].startswith(dataset)]
            classes = [r for r in group if r["evaluated class"] != "overall mean"]
            for metric in METRICS:
                with self.subTest(dataset=dataset, metric=metric):
                    average = mean(float(r[metric]) for r in classes)
                    self.assertAlmostEqual(average, float(summary[dataset][metric]), places=3)

    def test_default_split_matches_a3(self):
        variants = {r["number"]: r for r in rows("ablation_results.md", "number")}
        split = {float(r["alpha"]): r for r in rows("ablation_results.md", "alpha")}
        for metric in METRICS:
            with self.subTest(metric=metric):
                self.assertAlmostEqual(float(split[0.5][metric]) * 100, float(variants["a3"][metric]))
        self.assertEqual(max(split, key=lambda a: float(split[a]["map@0.5"])), 0.5)
        self.assertEqual(max(split, key=lambda a: float(split[a]["map@0.5:0.95"])), 0.6)

    def test_tcf_operating_points(self):
        data = "ablation_results.md"
        variants = {r["number"]: r for r in rows(data, "number")}
        benefit = {r["model"].split()[0]: r for r in rows(data, "overall recall")}
        sweep = {float(r["tau"]): r for r in rows(data, "tau")}
        for name in ("a3", "a4"):
            self.assertEqual(float(benefit[name]["overall recall"]), float(variants[name]["recall"]))
        for metric in ("broken ap", "flashover ap", "defect fps"):
            self.assertEqual(float(benefit["a4"][metric]), float(sweep[0.3][metric]))
        for metric in ("precision", "recall"):
            self.assertEqual(float(variants["a4"][metric]), float(sweep[0.3][metric]))
        fixed = list(rows(data, "tcf setting"))
        recalls = [float(r["overall recall (%)"]) for r in fixed]
        self.assertEqual(recalls, [84.6, 84.3, 83.8, 83.4, 82.6, 81.4])
