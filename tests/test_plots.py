import os
import tempfile
import unittest

import pandas as pd

from src.visualization.plots import PlotGenerator

KONSEP = {"K0": "Acuan", "K1": "Aktivitas VLE", "K2": "Aktivitas VLE", "K5": "Penyelesaian penilaian"}


def eval_df():
    rows = []
    for mod, configs in {"AAA": ["K0", "K1", "K5"], "GGG": ["K0", "K2"]}.items():
        for k in configs:
            rows.append({"code_module": mod, "konfigurasi": k, "konsep_diuji": KONSEP[k], "fitur_masukan": "A1+B1+C1",
                         "rata_akurasi": 0.8, "standard_error": 0.01, "baseline_zeror": 0.7})
    return pd.DataFrame(rows)


class TestAccuracyPlotPerModule(unittest.TestCase):
    def test_writes_one_file_per_module(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = PlotGenerator(figures_dir=tmp).plot_accuracy_per_configuration(eval_df())
            self.assertEqual(
                [os.path.basename(p) for p in paths],
                ["grafik_akurasi_per_konfigurasi_AAA.png", "grafik_akurasi_per_konfigurasi_GGG.png"],
            )
            self.assertTrue(all(os.path.getsize(p) > 0 for p in paths))


if __name__ == "__main__":
    unittest.main()
