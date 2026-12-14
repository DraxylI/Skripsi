from typing import Dict, List
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tools.tools import add_constant

ALPHA = 0.05
VIF_THRESHOLD = 10.0


def accuracy_matrix(training_results: Dict[str, dict]) -> pd.DataFrame:
    return pd.DataFrame({
        mod: {conf: cdata["mean_accuracy"] for conf, cdata in res["configs"].items()}
        for mod, res in training_results.items()
    }).T.sort_index()


def wilcoxon_vs_baseline(acc: pd.DataFrame, baseline: str = "K0", alpha: float = ALPHA) -> pd.DataFrame:
    records = []
    for conf in [c for c in acc.columns if c != baseline]:
        pair = acc[[baseline, conf]].dropna()
        diff = pair[conf] - pair[baseline]
        tie = np.isclose(diff, 0.0, rtol=0.0, atol=1e-12)
        if tie.all():
            stat, p_raw = 0.0, 1.0
        else:
            stat, p_raw = wilcoxon(pair[conf], pair[baseline], zero_method="wilcox", alternative="two-sided")
        records.append({
            "pasangan": f"{conf} vs {baseline}",
            "n_modul": len(pair),
            "modul": ",".join(pair.index),
            "rata_akurasi_acuan": round(pair[baseline].mean(), 4),
            "rata_akurasi_konfigurasi": round(pair[conf].mean(), 4),
            "rata_selisih": round(diff.mean(), 4),
            "win": int(((diff > 0) & ~tie).sum()),
            "tie": int(tie.sum()),
            "loss": int(((diff < 0) & ~tie).sum()),
            "statistik_w": float(stat),
            "p_value_mentah": float(p_raw),
        })
    out = pd.DataFrame(records)
    reject, p_holm, _, _ = multipletests(out["p_value_mentah"], alpha=alpha, method="holm")
    out["p_value_holm"] = p_holm
    out["keputusan"] = np.where(reject, "Tolak H0", "Gagal Tolak H0")
    out["p_value_mentah"] = out["p_value_mentah"].round(4)
    out["p_value_holm"] = out["p_value_holm"].round(4)
    return out


def vif_detail(module_datasets: Dict[str, pd.DataFrame], configurations: Dict[str, Dict[str, List[str]]]) -> pd.DataFrame:
    records = []
    for mod, mdf in module_datasets.items():
        for conf, feats in configurations[mod].items():
            X = add_constant(mdf[feats].astype(float), has_constant="add").values
            for j, feat in enumerate(feats, start=1):
                records.append({
                    "code_module": mod,
                    "konfigurasi": conf,
                    "fitur": feat,
                    "vif": round(float(variance_inflation_factor(X, j)), 4),
                })
    return pd.DataFrame(records)


def vif_summary(detail: pd.DataFrame, threshold: float = VIF_THRESHOLD) -> pd.DataFrame:
    g = detail.groupby("konfigurasi")
    return pd.DataFrame({
        "n_modul": g["code_module"].nunique(),
        "rata_vif": g["vif"].mean().round(4),
        "vif_maksimum": g["vif"].max().round(4),
        "fitur_vif_maksimum": g.apply(lambda d: f"{d.loc[d['vif'].idxmax(), 'fitur']} ({d.loc[d['vif'].idxmax(), 'code_module']})", include_groups=False),
        "jumlah_fitur_vif_gt_10": g["vif"].apply(lambda s: int((s > threshold).sum())),
    }).reset_index()
