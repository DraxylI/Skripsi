import unittest

import numpy as np
import pandas as pd

from src.evaluation.hypothesis import accuracy_matrix, wilcoxon_vs_baseline, vif_detail, vif_summary


class WilcoxonVsBaselineTest(unittest.TestCase):
    def setUp(self):
        mods = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF", "GGG"]
        k0 = np.array([0.80, 0.78, 0.79, 0.81, 0.82, 0.77, 0.75])
        self.acc = pd.DataFrame({
            "K0": k0,
            "K1": k0 + np.array([0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07]),
            "K2": k0,
            "K3": np.append(k0[:6] - 0.01, np.nan),
        }, index=mods)

    def test_complete_case_dan_win_tie_loss(self):
        out = wilcoxon_vs_baseline(self.acc).set_index("pasangan")
        self.assertEqual(out.loc["K1 vs K0", "n_modul"], 7)
        self.assertEqual(out.loc["K3 vs K0", "n_modul"], 6)
        self.assertEqual((out.loc["K1 vs K0", "win"], out.loc["K1 vs K0", "tie"], out.loc["K1 vs K0", "loss"]), (7, 0, 0))
        self.assertEqual(out.loc["K2 vs K0", "tie"], 7)
        self.assertEqual(out.loc["K3 vs K0", "loss"], 6)

    def test_p_value_exact_dan_holm(self):
        acc = self.acc.drop(columns="K2")
        out = wilcoxon_vs_baseline(acc).set_index("pasangan")
        self.assertAlmostEqual(out.loc["K1 vs K0", "p_value_mentah"], round(2 / 128, 4))
        self.assertAlmostEqual(out.loc["K1 vs K0", "p_value_holm"], round(2 * 2 / 128, 4))
        self.assertEqual(out.loc["K1 vs K0", "keputusan"], "Tolak H0")

    def test_semua_tie_p_value_satu(self):
        out = wilcoxon_vs_baseline(self.acc).set_index("pasangan")
        self.assertEqual(out.loc["K2 vs K0", "p_value_mentah"], 1.0)
        self.assertEqual(out.loc["K2 vs K0", "keputusan"], "Gagal Tolak H0")

    def test_accuracy_matrix_dari_training_summary(self):
        res = {"AAA": {"configs": {"K0": {"mean_accuracy": 0.8}, "K3": {"mean_accuracy": 0.81}}},
               "GGG": {"configs": {"K0": {"mean_accuracy": 0.7}}}}
        acc = accuracy_matrix(res)
        self.assertTrue(np.isnan(acc.loc["GGG", "K3"]))


class VifTest(unittest.TestCase):
    def test_vif_tinggi_untuk_fitur_kolinear(self):
        rng = np.random.default_rng(0)
        a = rng.normal(size=200)
        df = pd.DataFrame({"A1": a, "B1": a + rng.normal(scale=0.05, size=200), "C1": rng.normal(size=200)})
        detail = vif_detail({"AAA": df}, {"AAA": {"K0": ["A1", "B1", "C1"], "K5": ["A1", "C1"]}})
        summary = vif_summary(detail).set_index("konfigurasi")
        self.assertEqual(summary.loc["K0", "jumlah_fitur_vif_gt_10"], 2)
        self.assertEqual(summary.loc["K5", "jumlah_fitur_vif_gt_10"], 0)
        self.assertLess(summary.loc["K5", "vif_maksimum"], 1.2)


if __name__ == "__main__":
    unittest.main()
