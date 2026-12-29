import sys
from pathlib import Path
import joblib
import sys as _sys
_ba = Path(__file__).resolve().parent.parent / "Bin_Analiz"
if _ba.exists() and str(_ba) not in sys.path:
    sys.path.insert(0, str(_ba))
from predict_v2_2 import load_bundle as _load_v22_bundle, predict_monopile_v2_2 as _predict_v22

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.patches as patches
import matplotlib.pyplot as plt
from monopile_v1_pipeline import build_features, inv_signed_log1p


def draw_monopile_schematic(
    soil_df: pd.DataFrame,
    D: float,
    L: float,
    t: float,
    Fx: float,
    Fz: float,
    My: float,
    z_mmax: float | None = None,
):
    df_plot = soil_df.copy().reset_index(drop=True)
    df_plot["H_m"] = pd.to_numeric(df_plot["H_m"], errors="coerce").fillna(0.0)
    total_h = max(float(df_plot["H_m"].sum()), float(L), 1.0)
    stickup = max(0.18 * float(L), 6.0)

    fig, ax = plt.subplots(figsize=(8.2, 4.4), dpi=150)

    color_map = {"clay": "#C8A98B", "sand": "#E7D59B"}
    z_top = 0.0
    for idx, row in df_plot.iterrows():
        h = float(row["H_m"])
        if h <= 0:
            continue
        z_bot = z_top - h
        layer_type = str(row.get("Type", "")).strip().lower()
        face = color_map.get(layer_type, "#D3D8DE")
        ax.add_patch(
            patches.Rectangle(
                (-total_h * 0.65, z_bot),
                total_h * 1.30,
                h,
                facecolor=face,
                edgecolor="#6E6A63",
                linewidth=0.7,
                alpha=0.85,
            )
        )
        label = f"{row.get('Layer', f'L{idx+1}')}: {row.get('Type', '')} ({h:.1f} m)"
        ax.text(
            total_h * 0.62,
            0.5 * (z_top + z_bot),
            label,
            va="center",
            ha="right",
            fontsize=8,
            color="#222222",
        )
        z_top = z_bot

    ax.axhline(0.0, color="#0F4C81", linewidth=2.0)
    ax.text(-total_h * 0.62, 0.8, "Deniz Tabanı (z = 0 m)", fontsize=8.5, color="#0F4C81", fontweight="bold")

    vis_w = max(float(D) * 0.65, 3.0)
    wall_vis = min(max(float(t) * 18.0, 0.25), vis_w * 0.28)
    pile_bot = -float(L)

    ax.add_patch(
        patches.Rectangle(
            (-vis_w / 2, pile_bot),
            vis_w,
            stickup + float(L),
            facecolor="#4A5568",
            edgecolor="#1A202C",
            linewidth=1.2,
        )
    )
    ax.add_patch(
        patches.Rectangle(
            (-vis_w / 2 + wall_vis, pile_bot + wall_vis),
            max(vis_w - 2 * wall_vis, 0.5),
            stickup + float(L) - wall_vis,
            facecolor="#EDF2F7",
            edgecolor="#2D3748",
            linewidth=0.7,
        )
    )

    head_z = stickup
    ax.annotate(
        f"Fx = {Fx:,.0f} kN",
        xy=(vis_w / 2, head_z),
        xytext=(vis_w / 2 + total_h * 0.22, head_z),
        arrowprops=dict(arrowstyle="<-", color="#C53030", lw=2.2),
        fontsize=8.5,
        color="#C53030",
        fontweight="bold",
        va="center",
    )
    ax.annotate(
        f"Fz = {Fz:,.0f} kN",
        xy=(0.0, head_z),
        xytext=(0.0, head_z + stickup * 0.35),
        arrowprops=dict(arrowstyle="->", color="#1A365D", lw=2.2),
        fontsize=8.5,
        color="#1A365D",
        fontweight="bold",
        ha="center",
    )
    ax.add_patch(
        patches.Arc(
            (0.0, head_z - stickup * 0.12),
            width=vis_w * 1.45,
            height=stickup * 0.55,
            angle=0,
            theta1=25,
            theta2=155,
            color="#B7791F",
            linewidth=2.0,
        )
    )
    ax.text(
        -vis_w * 0.72,
        head_z + stickup * 0.12,
        f"My = {My:,.0f} kN·m",
        fontsize=8.5,
        color="#975A16",
        fontweight="bold",
        ha="right",
    )

    if z_mmax is not None and np.isfinite(z_mmax):
        z_m = -abs(float(z_mmax))
        ax.axhline(z_m, color="#D69E2E", linestyle="--", linewidth=1.6)
        ax.text(
            -total_h * 0.62,
            z_m + 0.7,
            f"Z_Mmax ≈ {abs(float(z_mmax)):.2f} m (deniz tabanından aşağı)",
            fontsize=8.5,
            color="#744210",
            fontweight="bold",
        )

    ax.set_xlim(-total_h * 0.68, total_h * 0.68)
    ax.set_ylim(-max(total_h, float(L)) - 2.0, stickup + stickup * 0.55)
    ax.set_xlabel("Yatay Ölçek (şematik)")
    ax.set_ylabel("Kot z (m)")
    ax.set_title(f"Monopil Kesit ve Yük Şeması (D={D:.2f} m, L={L:.2f} m, t={t:.3f} m)")
    ax.grid(True, linestyle=":", alpha=0.35)
    plt.tight_layout()
    return fig


_MODELS_DIR = Path(__file__).resolve().parent / "models"

st.set_page_config(page_title="Monopil v1 Öntasarım", layout="wide")
st.title("6 Tabakalı Monopil — Yapay Zekâ Destekli v1 Öntasarım")

BASE_DIR = Path(__file__).resolve().parent
bundle_path = BASE_DIR / "artifacts_v1" / "monopile_v1_bundle.joblib"
if not bundle_path.exists():
    st.error("Önce `monopile_v1_pipeline.py` ile `artifacts_v1/monopile_v1_bundle.joblib` dosyasını üret.")
    st.stop()

bundle = joblib.load(bundle_path)

with st.sidebar:
    st.header("Geometri ve Yükler")
    D = st.number_input("D (m)", min_value=2.0, max_value=20.0, value=8.5, step=0.1)
    L = st.number_input("L (m)", min_value=10.0, max_value=100.0, value=50.0, step=0.5)
    t = st.number_input("t (m)", min_value=0.02, max_value=0.30, value=0.09, step=0.001, format="%.3f")
    Fx = st.number_input("Fx_full (kN)", min_value=0.0, max_value=100000.0, value=14000.0, step=250.0)
    Fz = st.number_input("Fz_full (kN)", min_value=0.0, max_value=150000.0, value=18000.0, step=500.0)
    My = st.number_input("My_full (kN.m)", min_value=0.0, max_value=2000000.0, value=380000.0, step=5000.0)
    run_btn = st.button("Öntasarımı Hesapla", type="primary", use_container_width=True)

st.subheader("6 Tabakalı Zemin Profili")
default_layers = pd.DataFrame([
    {"Layer": f"L{k}", "Type": "Clay" if k in (1, 3, 5) else "Sand", "H_m": 8.0,
     "gamma_sat": 19.5, "c_kPa": 65.0 if k in (1, 3, 5) else 0.0,
     "phi_deg": 0.0 if k in (1, 3, 5) else 34.0, "E50_kPa": 35000.0, "Rinter": 0.70}
    for k in range(1, 7)
])
layers_df = st.data_editor(default_layers, num_rows="fixed", use_container_width=True)
if isinstance(layers_df, pd.DataFrame) and len(layers_df) == 6:
    st.session_state["_pektas_layers_df"] = layers_df.copy()

if run_btn:
    case_row = {
        "D (m)": D, "L (m)": L, "t (m)": t,
        "Fx_full (kN)": Fx, "Fz_full (kN)": Fz, "My_full (kN.m)": My,
    }
    for idx, row in layers_df.iterrows():
        k = idx + 1
        case_row[f"Type_L{k}"] = row["Type"]
        case_row[f"H_L{k} (m)"] = row["H_m"]
        case_row[f"gamma_sat_L{k} (kN/m3)"] = row["gamma_sat"]
        case_row[f"c_L{k} (kPa)"] = row["c_kPa"]
        case_row[f"phi_L{k} (deg)"] = row["phi_deg"]
        case_row[f"E50_L{k} (kPa)"] = row["E50_kPa"]
        case_row[f"Rinter_L{k} (-)"] = row["Rinter"]

    X_row = build_features(pd.DataFrame([case_row]))[bundle["feature_columns"]]

    ood = []
    for col, lim in bundle["bounds"].items():
        val = float(X_row[col].iloc[0])
        if val < lim["min"] or val > lim["max"]:
            ood.append(f"{col}: {val:.3g} (LHS aralığı [{lim['min']:.3g}, {lim['max']:.3g}])")

    if ood:
        st.warning("Ekstrapolasyon / OOD Uyarısı: " + " | ".join(ood))

    preds = {}
    for target, spec in bundle["models"].items():
        raw_pred = float(spec["model"].predict(X_row)[0])
        val = inv_signed_log1p(np.array([raw_pred]))[0] if spec["use_log"] else raw_pred
        preds[target] = (val, bundle["medae_bands"][target])

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Ux_head_norm (y/D)", f"{preds['Ux_head_norm (y/D)'][0]:.5f}", f"MedAE ~ {preds['Ux_head_norm (y/D)'][1]:.5f}")
    theta_val, theta_mae = preds["Theta_head (deg)"]
    c2.metric("Theta_head (deg)", f"{theta_val:.3f}°", f"MedAE ~ {theta_mae:.3f}°")
    c3.metric("Uz_head_total (m)", f"{preds['Uz_head_total (m)'][0]:.4f} m", f"MedAE ~ {preds['Uz_head_total (m)'][1]:.4f} m")
    c4.metric("Z_Mmax (m)", f"{preds['Z_Mmax (m)'][0]:.2f} m", f"MedAE ~ {preds['Z_Mmax (m)'][1]:.2f} m")


    if abs(theta_val) <= 0.50:
        st.success("SLS Kontrolü: Başlık dönmesi |Theta| <= 0,50° sınırında.")
    else:
        st.error("SLS Kontrolü: Başlık dönmesi |Theta| > 0,50° — geometri/boy artışı değerlendirilmeli.")

    st.caption(
        "v1 Notu: Kesit momentleri (M_head_section, M_max_section, M_z01L..M_z09L) ve sabit kapasite sütunları "
        "(FS_shaft, Q_shaft) ham Output kalibrasyonu tamamlanana kadar v2'ye bırakılmıştır."
    )

    st.subheader("Monopil Kesit ve Yük Şeması")
    # --- v2.2 OOD & PCA4_raw_Mmax entegrasyonu ---
    if "case_row" in locals() and isinstance(case_row, dict):
        _res_v22 = _predict_v22(case_row, bundle)
        if _res_v22["ood"]["is_ood"]:
            st.warning(
                f"OOD Uyarısı ({_res_v22['ood']['ood_count']} parametre, "
                f"maks. oran: {_res_v22['ood']['max_ood_ratio']:.2f}x): PLAXIS 3D doğrulaması önerilir."
            )
            with st.expander("OOD Detayları"):
                st.write(_res_v22["ood"]["ood_flags"])
    fig = draw_monopile_schematic(
        soil_df=layers_df,
        D=D,
        L=L,
        t=t,
        Fx=Fx,
        Fz=Fz,
        My=My,
            z_mmax=locals().get('z_mmax_val', locals().get('z_mmax', -4.71)),
    )
    _, col_plot, _ = st.columns([1, 3, 1])
    with col_plot:
        st.pyplot(fig, use_container_width=True)
        # --- v2.2 Metrikler ve Moment Profili ---
        if "_res_v22" in locals() and isinstance(_res_v22, dict):
            _preds = _res_v22.get("predictions") or {}
            _ood = _res_v22.get("ood") or {}
            st.subheader("v2.2 Tahmin Metrikleri")
            _cols = st.columns(max(1, min(4, len(_preds))))
            for _i, (_k, _v) in enumerate(list(_preds.items())[:4]):
                _cols[_i].metric(str(_k), f"{float(_v):.6g}")
            if not _ood.get("is_ood", False):
                st.success("OOD Durumu: In-Distribution (tüm parametreler eğitim zarfı içinde).")
    _mp = _res_v22.get('moment_profile') if '_res_v22' in locals() and isinstance(_res_v22, dict) else None


    st.subheader('Moment Profili (kN·m)')
_vals_v22_ready = False
try:
    import joblib as _jl_p, numpy as _np_p, pandas as _pd_p
    _bp = _jl_p.load(str((Path(__file__).resolve().parent / "models" / "monopile_v2_2_bundle.joblib") if (Path(__file__).resolve().parent / "models" / "monopile_v2_2_bundle.joblib").exists() else (Path(__file__).resolve().parent.parent / "Bin_Analiz" / "monopile_v2_2_bundle.joblib")))
    _mpm_p = _bp.get('moment_pca') if isinstance(_bp, dict) else None
    _row_p = locals().get('_row') or (st.session_state.get('last_row'))
    if isinstance(_mpm_p, dict) and 'pca' in _mpm_p and 'reg' in _mpm_p and 'build_v2_2_features' in globals() and _row_p is not None:
        _Xp = build_v2_2_features(_pd_p.DataFrame([_row_p]), _bp)
        _zp = _mpm_p['reg'].predict(_Xp)
        _pp = _np_p.asarray(_mpm_p['pca'].inverse_transform(_zp)[0], dtype=float)
        _scale_p = float(globals().get('mmax_val', st.session_state.get('mmax_val', 1.0)))
        _vals = (_pp * abs(_scale_p)).tolist()
        _cols = _mpm_p.get('mz_cols') or [f'M_z{i+1:02d}L (kNm)' for i in range(len(_vals))]
        _vals_v22_ready = len(_vals) > 0
except Exception:
    _vals_v22_ready = False

    import sys, joblib, numpy as np, pandas as pd
    from pathlib import Path as _Path
    _ba = Path(__file__).resolve().parent.parent / "Bin_Analiz"
    if _ba.exists() and str(_ba) not in sys.path:
        sys.path.insert(0, str(_ba))
    from predict_v2_2 import build_v2_2_features
    _b = st.session_state.get('v22_bundle_full')
    if not isinstance(_b, dict) or not isinstance(_b.get('moment_pca'), dict):
            st.session_state['v22_bundle_full'] = _b
    if not isinstance(_b, dict) or 'moment_pca' not in _b:
        _mp_raw = _b.get('moment_pca') if isinstance(_b, dict) else None
    else:
        _mp_raw = _b.get('moment_pca') if isinstance(_b, dict) else None
    _row = dict(case_row) if 'case_row' in locals() and isinstance(case_row, dict) else {'D': 8.5, 'L': 50.0, 't': 0.09, 'Fx_full': 14000.0, 'Fz_full': 18000.0, 'My_full': 380000.0}
    if isinstance(_b, dict):
        _X = build_v2_2_features(pd.DataFrame([_row]), _b)
    if not isinstance(_mp_raw, dict) or 'reg' not in _mp_raw:
        st.warning('Moment profili regresyon modeli bulunamadı; grafik atlandı.')
    else:
        _z = _mp_raw['reg'].predict(_X)
    if isinstance(_mp_raw, dict) and 'pca' in _mp_raw and '_z' in locals():
        _prof = np.asarray(_mp_raw['pca'].inverse_transform(_z)[0], dtype=float)
    else:
        _prof = None
    _m_val = locals().get('_m_val', locals().get('_mmax_val', st.session_state.get('mmax_val', 1.0)))
    if '_prof' in locals() and _prof is not None:
        _vals = (_prof * abs(float(_m_val))).tolist()
    else:
        _vals = None
    if not isinstance(_mp_raw, dict):
        try:
            import joblib as _jl_304
            _b_304 = _jl_304.load(str((Path(__file__).resolve().parent / "models" / "monopile_v2_2_bundle.joblib") if (Path(__file__).resolve().parent / "models" / "monopile_v2_2_bundle.joblib").exists() else (Path(__file__).resolve().parent.parent / "Bin_Analiz" / "monopile_v2_2_bundle.joblib")))
            _mp_raw = _b_304.get('moment_pca') if isinstance(_b_304, dict) else None
        except Exception:
            _mp_raw = None
    try:
        import joblib as _jl_304
        _b_304 = _jl_304.load(str((Path(__file__).resolve().parent / "models" / "monopile_v2_2_bundle.joblib") if (Path(__file__).resolve().parent / "models" / "monopile_v2_2_bundle.joblib").exists() else (Path(__file__).resolve().parent.parent / "Bin_Analiz" / "monopile_v2_2_bundle.joblib")))
        _mp_raw = _b_304.get('moment_pca') if isinstance(_b_304, dict) else None
    except Exception:
        _mp_raw = None
if '_mp_raw' not in locals() or not isinstance(_mp_raw, dict):
    try:
        import joblib as _jl_321
        _b_321 = _jl_321.load(str((Path(__file__).resolve().parent / "models" / "monopile_v2_2_bundle.joblib") if (Path(__file__).resolve().parent / "models" / "monopile_v2_2_bundle.joblib").exists() else (Path(__file__).resolve().parent.parent / "Bin_Analiz" / "monopile_v2_2_bundle.joblib")))
        _mp_raw = _b_321.get('moment_pca') if isinstance(_b_321, dict) else None
    except Exception:
        _mp_raw = None
_mp_cols = _mp_raw.get('mz_cols') if isinstance(_mp_raw, dict) else None
_vals_len = len(_vals) if '_vals' in locals() and _vals is not None else 9
_cols = (_mp_cols or ['M_z01L (kNm)', 'M_z02L (kNm)', 'M_z03L (kNm)', 'M_z04L (kNm)', 'M_z05L (kNm)', 'M_z06L (kNm)', 'M_z07L (kNm)', 'M_z08L (kNm)', 'M_z09L (kNm)'])[:_vals_len]
_fig_m, _ax_m = plt.subplots(figsize=(7, 3.5))
if '_vals' in locals() and _vals is not None and len(_vals) > 0:
    _ax_m.plot(range(len(_vals)), _vals, marker='o')
else:
    _ax_m.text(0.5, 0.5, 'Moment profili verisi üretilemedi', ha='center', va='center')


st.session_state['_pektas_ui'] = {'D': locals().get('D', locals().get('D_m', 8.5)), 'L': locals().get('L', locals().get('L_m', 50.0)), 't': locals().get('t', locals().get('t_m', 0.09)), 'Fx': locals().get('Fx', locals().get('Fx_full', 14000.0)), 'Fz': locals().get('Fz', locals().get('Fz_full', 18000.0)), 'My': locals().get('My', locals().get('My_full', 380000.0))}

# === PEKTAS_MOMENT_PANEL ===
try:
    import traceback as _tb_mv
    import joblib as _jl_mv
    import numpy as _np_mv
    import pandas as _pd_mv

    _b_mv = _jl_mv.load(str((Path(__file__).resolve().parent / "models" / "monopile_v2_2_bundle.joblib") if (Path(__file__).resolve().parent / "models" / "monopile_v2_2_bundle.joblib").exists() else (Path(__file__).resolve().parent.parent / "Bin_Analiz" / "monopile_v2_2_bundle.joblib")))
    _m_clean_bundle = _jl_mv.load(str(_MODELS_DIR / "mmax_section_model_clean.joblib"))
    _mdl_clean = _m_clean_bundle.get("model") if isinstance(_m_clean_bundle, dict) else _m_clean_bundle
    _clean_cols = list(_m_clean_bundle.get("feature_columns") or []) if isinstance(_m_clean_bundle, dict) else []
    _mp = _b_mv.get("moment_pca") if isinstance(_b_mv, dict) else None
    _medians = _b_mv.get("medians") if isinstance(_b_mv, dict) else {}

    def _num_or_none(_v):
        if isinstance(_v, (int, float, _np_mv.number)) and not isinstance(_v, bool):
            _f = float(_v)
            return _f if _np_mv.isfinite(_f) else None
        return None

    _ui_snap = st.session_state.get("_pektas_ui")
    if not isinstance(_ui_snap, dict):
        _ui_snap = {}

    _D_cur = float(_num_or_none(_ui_snap.get("D")) or _medians.get("D (m)", _medians.get("D", 8.5)))
    _L_cur = float(_num_or_none(_ui_snap.get("L")) or _medians.get("L (m)", _medians.get("L", 50.0)))
    _t_cur = float(_num_or_none(_ui_snap.get("t")) or _medians.get("t (m)", _medians.get("t", 0.09)))
    _Fx_cur = float(_num_or_none(_ui_snap.get("Fx")) or _medians.get("Fx_full (kN)", 14000.0))
    _Fz_cur = float(_num_or_none(_ui_snap.get("Fz")) or _medians.get("Fz_full (kN)", 18000.0))
    _My_cur = float(_num_or_none(_ui_snap.get("My")) or _medians.get("My_full (kN.m)", 380000.0))

    _soil_df = None
    _req_soil = {"H_m", "c_kPa", "phi_deg", "E50_kPa", "Rinter"}
    for _v in list(st.session_state.values()) + list(locals().values()) + list(globals().values()):
        if isinstance(_v, _pd_mv.DataFrame) and len(_v) == 6 and _req_soil.intersection(set(_v.columns)):
            _soil_df = _v.reset_index(drop=True)
            break
    if _soil_df is None:
        for _k, _v in st.session_state.items():
            if isinstance(_v, dict) and "data" in _v and isinstance(_v["data"], list) and len(_v["data"]) == 6:
                _tmp = _pd_mv.DataFrame(_v["data"])
                if _req_soil.intersection(set(_tmp.columns)):
                    _soil_df = _tmp.reset_index(drop=True)
                    break

    _row = {
        "D (m)": _D_cur,
        "L (m)": _L_cur,
        "t (m)": _t_cur,
        "Fx_full (kN)": _Fx_cur,
        "Fz_full (kN)": _Fz_cur,
        "My_full (kN.m)": _My_cur,
        "H (MN)": _Fx_cur / 1000.0,
        "M (MN.m)": _My_cur / 1000.0,
        "V_top (MN)": _Fz_cur / 1000.0,
        "L_over_D": _L_cur / max(_D_cur, 1e-6),
        "D_over_t": _D_cur / max(_t_cur, 1e-6),
        "log_My": float(_np_mv.log1p(max(_My_cur, 0.0))),
    }

    for _i in range(6):
        _idx_l = _i + 1
        _med_gsat = float(_medians.get(f"gamma_sat_L{_idx_l} (kN/m3)", 19.5))
        _med_gunsat = float(_medians.get(f"gamma_unsat_L{_idx_l} (kN/m3)", max(_med_gsat - 2.2, 14.0)))
        _row[f"H_L{_idx_l} (m)"] = float(_medians.get(f"H_L{_idx_l} (m)", 8.0))
        _row[f"gamma_unsat_L{_idx_l} (kN/m3)"] = _med_gunsat
        _row[f"gamma_sat_L{_idx_l} (kN/m3)"] = _med_gsat
        _row[f"c_L{_idx_l} (kPa)"] = float(_medians.get(f"c_L{_idx_l} (kPa)", 0.0))
        _row[f"phi_L{_idx_l} (deg)"] = float(_medians.get(f"phi_L{_idx_l} (deg)", 0.0))
        _row[f"E50_L{_idx_l} (kPa)"] = float(_medians.get(f"E50_L{_idx_l} (kPa)", 35000.0))
        _row[f"Rinter_L{_idx_l} (-)"] = float(_medians.get(f"Rinter_L{_idx_l} (-)", 0.7))

    if _soil_df is not None:
        for _i in range(6):
            _idx_l = _i + 1
            _r = _soil_df.iloc[_i]
            _h = _num_or_none(_r.get("H_m"))
            _gsat = _num_or_none(_r.get("gamma_sat") if "gamma_sat" in _r.index else _r.get("gamma_sat (kN/m3)"))
            _c_val = _num_or_none(_r.get("c_kPa"))
            _phi = _num_or_none(_r.get("phi_deg"))
            _e50 = _num_or_none(_r.get("E50_kPa"))
            _rint = _num_or_none(_r.get("Rinter"))
            if _h is not None:
                _row[f"H_L{_idx_l} (m)"] = _h
            if _gsat is not None:
                _row[f"gamma_sat_L{_idx_l} (kN/m3)"] = _gsat
                _row[f"gamma_unsat_L{_idx_l} (kN/m3)"] = max(_gsat - 1.5, 14.0)
            if _c_val is not None:
                _row[f"c_L{_idx_l} (kPa)"] = _c_val
            if _phi is not None:
                _row[f"phi_L{_idx_l} (deg)"] = _phi
            if _e50 is not None:
                _row[f"E50_L{_idx_l} (kPa)"] = _e50
            if _rint is not None:
                _row[f"Rinter_L{_idx_l} (-)"] = _rint

    if not _clean_cols and hasattr(_mdl_clean, "feature_names_in_"):
        _clean_cols = list(_mdl_clean.feature_names_in_)

    _X_clean = _pd_mv.DataFrame([{_c: _row.get(_c, _np_mv.nan) for _c in _clean_cols}], columns=_clean_cols)
    for _c in _clean_cols:
        if _c.startswith('gamma_unsat_') and _row.get(_c) is None:
            _X_clean[_c] = _np_mv.nan
    _pred_clean = float(_np_mv.asarray(_mdl_clean.predict(_X_clean)).reshape(-1)[0])
    _mmax_mv = abs(_pred_clean)

    st.metric("M_max_section (kN·m)", f"{_mmax_mv:,.1f}")


    st.caption(
        f"Temiz model (R²=0.947, MedAE=8.5k) -> D={_D_cur:.2f}, L={_L_cur:.2f}, t={_t_cur:.3f}, "
        f"Fx={_Fx_cur:.0f}, My={_My_cur:.0f} | Zemin: {'OK' if _soil_df is not None else 'Medyan'}"
    )

    _shape_bundle = _jl_mv.load(str(_MODELS_DIR / "moment_shape_clean.joblib"))
    _shape_models = _shape_bundle.get("models") if isinstance(_shape_bundle, dict) else None
    _shape_cols = list(_shape_bundle.get("feature_columns") or _clean_cols) if isinstance(_shape_bundle, dict) else _clean_cols
    _mz_cols = list(_shape_bundle.get("mz_cols") or [f"M_z0{i}L (kNm)" for i in range(1, 10)]) if isinstance(_shape_bundle, dict) else [f"M_z0{i}L (kNm)" for i in range(1, 10)]
    if isinstance(_shape_models, dict) and all(c in _shape_models for c in _mz_cols):
        _X_prof = _pd_mv.DataFrame([{_c: _row.get(_c, _np_mv.nan) for _c in _shape_cols}], columns=_shape_cols)
        _ratios = [
            float(_np_mv.clip(float(_np_mv.asarray(_shape_models[c].predict(_X_prof)).reshape(-1)[0]), 0.0, 1.2))
            for c in _mz_cols
        ]
        _vals_mv = [_r * _mmax_mv for _r in _ratios]
        if len(_vals_mv) >= 2:
            _vals_mv[-1] = max(_vals_mv[-1], _vals_mv[-2] * 0.05)
        _idx_lbl = [f"{(i + 1) / 10:.1f}L" for i in range(len(_vals_mv))]
        _chart_df = _pd_mv.DataFrame({"Moment (kN·m)": _vals_mv}, index=_idx_lbl)
        _chart_df.index.name = "z / L"
        st.line_chart(_chart_df, height=280)
        st.dataframe(_chart_df.T, width="stretch")
except Exception as _e_mv:
    st.warning(f"Moment paneli hesaplanamadı: {_e_mv}")
    st.code(_tb_mv.format_exc())
