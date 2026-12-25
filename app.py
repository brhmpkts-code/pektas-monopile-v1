from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.patches as patches
import matplotlib.pyplot as plt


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

    fig, ax = plt.subplots(figsize=(8.2, 6.4), dpi=150)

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

from monopile_v1_pipeline import build_features, inv_signed_log1p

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
    t = st.number_input("t (m)", min_value=0.02, max_value=0.30, value=0.09, step=0.005)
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
    z_mmax_val = preds["Z_Mmax (m)"][0] if "Z_Mmax (m)" in preds else None
    soil_for_plot = None
    for _cand in ("edited_df", "soil_df", "df_soil", "df_layers", "zemin_df"):
        if _cand in locals() and isinstance(locals()[_cand], pd.DataFrame):
            soil_for_plot = locals()[_cand]
            break
    if soil_for_plot is None:
        soil_for_plot = pd.DataFrame(
            {
                "Layer": [f"L{i+1}" for i in range(6)],
                "Type": ["clay"] * 6,
                "H_m": [float(L) / 6.0] * 6,
            }
        )
    fig = draw_monopile_schematic(
        soil_df=soil_for_plot,
        D=D,
        L=L,
        t=t,
        Fx=Fx,
        Fz=Fz,
        My=My,
        z_mmax=z_mmax_val,
    )
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)
    

    

	