import argparse
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, median_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold

TARGETS = [
    "Ux_head_norm (y/D)",
    "Theta_head (deg)",
    "Uz_head_total (m)",
    "Z_Mmax (m)",
]
SKEWED_TARGETS = {"Ux_head_norm (y/D)", "Theta_head (deg)", "Uz_head_total (m)"}
EXCLUDED_LEAK_OR_PENDING = [
    "FS_shaft (-)", "Q_shaft (kN)", "Q_shaft (MN)",
    "M_head_applied (kNm)", "M_head_section (kNm)", "M_max_section (kNm)",
] + [f"M_z0{i}L (kNm)" for i in range(1, 10)]


def signed_log1p(y: np.ndarray) -> np.ndarray:
    return np.sign(y) * np.log1p(np.abs(y))


def inv_signed_log1p(z: np.ndarray) -> np.ndarray:
    return np.sign(z) * np.expm1(np.abs(z))


def load_dataset(path: Path) -> pd.DataFrame:
    if path.suffix.lower() in {".xlsx", ".xls"}:
        xl = pd.ExcelFile(path)
        df = pd.read_excel(path, sheet_name=xl.sheet_names[0])
    else:
        df = pd.read_csv(path, sep=None, engine="python")
    df.columns = [str(c).strip() for c in df.columns]
    return df


def compute_alpha_beta(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    L_pile = out["L (m)"].astype(float).values[:, None]
    z_top = 0.0
    leff = np.zeros((len(out), 6), dtype=float)
    tau = np.zeros((len(out), 6), dtype=float)
    e50 = np.zeros((len(out), 6), dtype=float)

    sig_v0 = np.zeros(len(out), dtype=float)
    gamma_w = 10.0
    cur_z = z_top

    for k in range(1, 7):
        h_col = f"H_L{k} (m)"
        t_col = f"Type_L{k}"
        c_col = f"c_L{k} (kPa)"
        phi_col = f"phi_L{k} (deg)"
        e_col = f"E50_L{k} (kPa)"
        r_col = f"Rinter_L{k} (-)"
        gsat_col = f"gamma_sat_L{k} (kN/m3)"

        h = out[h_col].astype(float).values if h_col in out else np.zeros(len(out))
        gsat = out[gsat_col].astype(float).values if gsat_col in out else np.full(len(out), 19.5)
        g_eff = np.maximum(gsat - gamma_w, 5.0)

        next_z = cur_z - h
        eff_h = np.clip(np.minimum(cur_z, 0.0) - np.maximum(next_z, -out["L (m)"].astype(float).values), 0.0, None)
        leff[:, k - 1] = eff_h

        mid_sig = sig_v0 + 0.5 * eff_h * g_eff
        sig_v0 = sig_v0 + eff_h * g_eff

        is_clay = out[t_col].astype(str).str.strip().str.lower().eq("clay").values
        c_val = out[c_col].astype(float).values
        phi_rad = np.radians(out[phi_col].astype(float).values)
        r_val = out[r_col].astype(float).values

        tau_k = np.where(is_clay, r_val * c_val, r_val * mid_sig * np.tan(phi_rad))
        tau[:, k - 1] = np.maximum(tau_k, 0.0)
        e50[:, k - 1] = np.where(eff_h > 0, out[e_col].astype(float).values, 0.0)
        cur_z = next_z

    w_a = leff * tau
    sum_a = w_a.sum(axis=1, keepdims=True)
    alpha = np.where(sum_a > 0, w_a / sum_a, 0.0)

    w_b = leff * e50
    sum_b = w_b.sum(axis=1, keepdims=True)
    beta = np.where(sum_b > 0, w_b / sum_b, 0.0)

    for k in range(1, 7):
        out[f"alpha_{k}"] = alpha[:, k - 1]
        out[f"beta_{k}"] = beta[:, k - 1]
    return out


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df_ab = compute_alpha_beta(df)
    feat = pd.DataFrame(index=df_ab.index)

    for c in ["D (m)", "L (m)", "t (m)", "Fx_full (kN)", "Fz_full (kN)", "My_full (kN.m)"]:
        feat[c] = df_ab[c].astype(float)

    feat["L_over_D"] = feat["L (m)"] / feat["D (m)"].clip(lower=1e-6)
    feat["D_over_t"] = feat["D (m)"] / feat["t (m)"].clip(lower=1e-6)
    feat["Fx_over_D2"] = feat["Fx_full (kN)"] / (feat["D (m)"].clip(lower=1e-6) ** 2)
    feat["My_over_D3"] = feat["My_full (kN.m)"] / (feat["D (m)"].clip(lower=1e-6) ** 3)

    h_arr = np.column_stack([df_ab[f"H_L{k} (m)"].astype(float).values for k in range(1, 7)])
    w_arr = h_arr / np.where(h_arr.sum(axis=1, keepdims=True) == 0, 1.0, h_arr.sum(axis=1, keepdims=True))

    for k in range(1, 7):
        feat[f"is_clay_L{k}"] = df_ab[f"Type_L{k}"].astype(str).str.strip().str.lower().eq("clay").astype(float)
        feat[f"H_L{k}"] = df_ab[f"H_L{k} (m)"].astype(float)
        feat[f"c_L{k}"] = df_ab[f"c_L{k} (kPa)"].astype(float)
        feat[f"phi_L{k}"] = df_ab[f"phi_L{k} (deg)"].astype(float)
        feat[f"E50_L{k}"] = df_ab[f"E50_L{k} (kPa)"].astype(float)
        feat[f"Rinter_L{k}"] = df_ab[f"Rinter_L{k} (-)"].astype(float)
        feat[f"alpha_{k}"] = df_ab[f"alpha_{k}"].astype(float)
        feat[f"beta_{k}"] = df_ab[f"beta_{k}"].astype(float)

    for base in ["c", "phi", "E50", "Rinter"]:
        col_tpl = {"c": "c_L{k} (kPa)", "phi": "phi_L{k} (deg)", "E50": "E50_L{k} (kPa)", "Rinter": "Rinter_L{k} (-)"}[base]
        mat = np.column_stack([df_ab[col_tpl.format(k=k)].astype(float).values for k in range(1, 7)])
        feat[f"{base}_wmean"] = np.sum(w_arr * mat, axis=1)

    return feat.fillna(0.0)


def filter_clean_993(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    mask = (
        (df["Ux_head (m)"] > 0)
        & (df["Ux_head (m)"].abs() <= 1.0)
        & (df["Theta_head (deg)"].abs() <= 5.0)
        & (df["M_max_section (kNm)"] > 0)
        & (df["M_max_section (kNm)"].abs() <= 1e7)
    )
    return df[mask].copy().reset_index(drop=True), df[~mask].copy().reset_index(drop=True)


def make_model(target: str):
    if target == "Z_Mmax (m)":
        return HistGradientBoostingRegressor(max_iter=250, learning_rate=0.05, random_state=42)
    return ExtraTreesRegressor(n_estimators=150, random_state=42, n_jobs=-1)


def train_bundle(data_path: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_df = load_dataset(data_path)
    clean_df, flagged_df = filter_clean_993(raw_df)
    X = build_features(clean_df)

    bounds = {
        col: {"min": float(X[col].quantile(0.005)), "max": float(X[col].quantile(0.995))}
        for col in ["D (m)", "L (m)", "t (m)", "Fx_full (kN)", "Fz_full (kN)", "My_full (kN.m)", "L_over_D", "D_over_t"]
    }

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    metrics_rows = []
    models = {}
    medae_bands = {}

    for target in TARGETS:
        y = clean_df[target].astype(float).values
        use_log = target in SKEWED_TARGETS
        y_fit = signed_log1p(y) if use_log else y

        r2s, rmses, maes, medaes = [], [], [], []
        for tr, va in kf.split(X):
            m = make_model(target)
            m.fit(X.iloc[tr], y_fit[tr])
            pred_raw = m.predict(X.iloc[va])
            pred = inv_signed_log1p(pred_raw) if use_log else pred_raw
            r2s.append(r2_score(y[va], pred))
            rmses.append(root_mean_squared_error(y[va], pred))
            maes.append(mean_absolute_error(y[va], pred))
            medaes.append(median_absolute_error(y[va], pred))

        final_model = make_model(target)
        final_model.fit(X, y_fit)
        models[target] = {"model": final_model, "use_log": use_log}
        medae_bands[target] = float(np.mean(medaes))

        metrics_rows.append({
            "target": target,
            "transform": "signed_log1p" if use_log else "raw",
            "r2_mean": round(float(np.mean(r2s)), 4),
            "rmse_mean": round(float(np.mean(rmses)), 6),
            "mae_mean": round(float(np.mean(maes)), 6),
            "medae_mean": round(float(np.mean(medaes)), 6),
            "clean_rows": len(clean_df),
            "flagged_rows": len(flagged_df),
        })

    bundle = {
        "feature_columns": list(X.columns),
        "bounds": bounds,
        "models": models,
        "medae_bands": medae_bands,
        "excluded_columns": EXCLUDED_LEAK_OR_PENDING,
    }
    joblib.dump(bundle, out_dir / "monopile_v1_bundle.joblib")
    pd.DataFrame(metrics_rows).to_csv(out_dir / "cv_metrics_v1.csv", index=False)
    (out_dir / "bounds_v1.json").write_text(json.dumps(bounds, indent=2), encoding="utf-8")
    print(pd.DataFrame(metrics_rows).to_string(index=False))


def predict_case(bundle_path: Path, case_row: dict) -> dict:
    bundle = joblib.load(bundle_path)
    df_row = pd.DataFrame([case_row])
    X_row = build_features(df_row)[bundle["feature_columns"]]

    ood_warnings = []
    for col, lim in bundle["bounds"].items():
        val = float(X_row[col].iloc[0])
        if val < lim["min"] or val > lim["max"]:
            ood_warnings.append(f"{col}={val:.3g} (LHS P0.5–P99.5: [{lim['min']:.3g}, {lim['max']:.3g}])")

    preds = {}
    for target, spec in bundle["models"].items():
        raw_pred = float(spec["model"].predict(X_row)[0])
        val = inv_signed_log1p(np.array([raw_pred]))[0] if spec["use_log"] else raw_pred
        band = bundle["medae_bands"][target]
        preds[target] = {"value": round(float(val), 6), "medae_band": round(float(band), 6)}

    theta_deg = preds["Theta_head (deg)"]["value"]
    return {
        "predictions": preds,
        "sls_theta_le_0_50_deg": bool(abs(theta_deg) <= 0.50),
        "ood_warnings": ood_warnings,
        "caveat": "v2'de ham Output kalibrasyonu eklenene kadar moment ve FS_shaft/Q_shaft raporlanmamıştır.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("Sonuclar_alpha_beta_guncel.csv"))
    parser.add_argument("--out", type=Path, default=Path("artifacts_v1"))
    args = parser.parse_args()
    train_bundle(args.data, args.out)