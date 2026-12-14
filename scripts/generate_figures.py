"""Generate 5 publication-grade Gazi-themed figures from computed_data.json."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "build" / "computed_data.json"
ASSETS_DIR = PROJECT_ROOT / "assets"
ASSETS_DIR.mkdir(parents=True, exist_ok=True)

NAVY = "#1A3A6B"
BLUE = "#3A6E8C"
SKY = "#DCE8F2"
TINT = "#F7F7F7"
GOLD = "#9A6B16"
CRIMSON = "#A61C1C"
GREEN = "#1B6B46"
SLATE = "#333333"
LIGHT_GRAY = "#BFBFBF"


def setup_rc() -> None:
    plt.rcParams.update(
        {
            "font.family": "Times New Roman",
            "font.size": 9.2,
            "axes.edgecolor": "#000000",
            "axes.linewidth": 0.8,
            "axes.titlesize": 10.0,
            "axes.titleweight": "bold",
            "axes.titlecolor": "#000000",
            "axes.labelsize": 9.0,
            "axes.labelcolor": "#000000",
            "xtick.color": "#000000",
            "ytick.color": "#000000",
            "xtick.labelsize": 8.4,
            "ytick.labelsize": 8.4,
            "legend.fontsize": 7.9,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def make_fig2_geometry_similarity(data: dict, out_path: Path) -> None:
    """(a) Technical axial & radial cross-section; (b) Dimensionless r_m/t comparison."""
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.0, 4.45), dpi=350,
        gridspec_kw={"width_ratios": [1.32, 1.0], "wspace": 0.48, "left": 0.02, "right": 0.98, "top": 0.88, "bottom": 0.14},
    )

    # Panel (a): Technical schematic (axial + radial)
    ax1.set_xlim(0, 100)
    ax1.set_ylim(0, 56)
    ax1.axis("off")
    ax1.set_title("(a) Küçültülmüş PWR Yakıt Çubuğu Eksenel ve Radyal Şeması", loc="left", pad=8)

    # Axial diagram coordinates (x: 3..65, y_center: 31)
    yc = 31.0
    x0 = 3.0
    tot_w = 62.0  # represents 250 mm
    cap_w = tot_w * (10.0 / 250.0)
    act_w = tot_w * (196.0 / 250.0)
    plenum_w = tot_w - 2 * cap_w - act_w
    outer_h = 12.0
    clad_t = 1.15
    gap_t = 0.55
    pellet_h = outer_h - 2 * (clad_t + gap_t)

    # Coolant arrows (top & bottom)
    for x_arr in np.linspace(8, 60, 7):
        ax1.annotate("", xy=(x_arr, yc + outer_h / 2 + 0.4), xytext=(x_arr, yc + outer_h / 2 + 4.5),
                     arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.0))
        ax1.annotate("", xy=(x_arr, yc - outer_h / 2 - 0.4), xytext=(x_arr, yc - outer_h / 2 - 4.5),
                     arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.0))
    ax1.text(32.5, yc + outer_h / 2 + 5.1, "Soğutucu Akışkan (H₂O): 310 °C, 15,5 MPa, h = 30 kW/m²K",
             ha="center", va="bottom", fontsize=7.0, color=BLUE, fontweight="bold", zorder=6,
             bbox=dict(fc="white", ec="none", alpha=0.96, pad=1.2))

    # Cladding outer tube
    ax1.add_patch(patches.Rectangle((x0, yc - outer_h / 2), tot_w, outer_h, facecolor="#DCE6F2", edgecolor=NAVY, lw=1.2))
    # Interior helium cavity
    ax1.add_patch(patches.Rectangle((x0 + cap_w, yc - outer_h / 2 + clad_t), tot_w - 2 * cap_w, outer_h - 2 * clad_t,
                                    facecolor="#FFFBEB", edgecolor="#D97706", lw=0.6))
    # End caps
    ax1.add_patch(patches.Rectangle((x0, yc - outer_h / 2), cap_w, outer_h, facecolor="#64748B", edgecolor=NAVY, lw=1.0))
    ax1.add_patch(patches.Rectangle((x0 + tot_w - cap_w, yc - outer_h / 2), cap_w, outer_h, facecolor="#64748B", edgecolor=NAVY, lw=1.0))

    # 20 UO2 pellets
    px_start = x0 + cap_w
    pw = act_w / 20.0
    for i in range(20):
        ax1.add_patch(
            patches.Rectangle(
                (px_start + i * pw + 0.08, yc - pellet_h / 2),
                pw - 0.16,
                pellet_h,
                facecolor="#7F1D1D",
                edgecolor="#450A0A",
                lw=0.45,
            )
        )

    # Compression spring inside plenum
    sx0 = px_start + act_w + 0.4
    sx1 = x0 + tot_w - cap_w - 0.4
    xs_sp = np.linspace(sx0, sx1, 80)
    ys_sp = yc + (pellet_h * 0.38) * np.sin(np.linspace(0, 12 * np.pi, 80))
    ax1.plot(xs_sp, ys_sp, color="#334155", lw=1.1)

    # Dimension arrows below axial view
    y_d1 = 17.5
    ax1.annotate("", xy=(x0, y_d1), xytext=(x0 + tot_w, y_d1), arrowprops=dict(arrowstyle="<->", color=NAVY, lw=1.0))
    ax1.text(x0 + tot_w / 2, y_d1 - 2.3, "Toplam Zarf Uzunluğu: L = 250 mm (Serbest açıklık: 230 mm)",
             ha="center", va="top", fontsize=7.6, color=NAVY, fontweight="bold")

    y_d2 = 21.8
    ax1.annotate("", xy=(px_start, y_d2), xytext=(px_start + act_w, y_d2), arrowprops=dict(arrowstyle="<->", color="#7F1D1D", lw=0.9))
    ax1.text(px_start + act_w / 2, y_d2 - 2.0, "20 Adet Pahlı UO₂ Pelet = 196 mm", ha="center", va="top", fontsize=7.3, color="#7F1D1D")

    ax1.annotate("Alt Kapak\n(10 mm)", xy=(x0 + 0.6, yc + outer_h / 2), xytext=(x0 + 0.2, 50.8),
                 ha="center", fontsize=7.0, color=SLATE, arrowprops=dict(arrowstyle="->", color=SLATE, lw=0.7))
    ax1.annotate("Plenum & Baskı Yayı\n(34 mm, He: 2–10 MPa)", xy=(sx1 - 1.2, yc + outer_h / 2), xytext=(61.2, 50.8),
                 ha="center", fontsize=7.0, color=SLATE, arrowprops=dict(arrowstyle="->", color=SLATE, lw=0.7))

    # Radial cross-section on the right (center: 82.5, 31)
    rcx, rcy = 82.5, 31.0
    r_out = 9.2
    r_in = 7.6
    r_pel = 6.9
    ax1.add_patch(patches.Circle((rcx, rcy), r_out, facecolor="#CBD5E1", edgecolor=NAVY, lw=1.3))
    ax1.add_patch(patches.Circle((rcx, rcy), r_in, facecolor="#FEF3C7", edgecolor="#D97706", lw=0.7))
    ax1.add_patch(patches.Circle((rcx, rcy), r_pel, facecolor="#7F1D1D", edgecolor="#450A0A", lw=0.9))
    ax1.text(rcx, rcy, "UO₂\nØ9,81", ha="center", va="center", color="white", fontsize=7.2, fontweight="bold")
    ax1.text(rcx, rcy + r_out + 2.2, "Radyal Kesit\n(D_i = 9,96 mm sabit)", ha="center", va="bottom", fontsize=7.5, color=NAVY, fontweight="bold")
    ax1.text(rcx, rcy - r_out - 2.0, "t = 0,405–0,65 mm\nD_d = 10,77–11,26 mm\nδ_b = 0,075 mm sabit",
             ha="center", va="top", fontsize=6.9, color=SLATE)

    # Panel (b): Dimensionless r_m/t comparison
    sim = data["similarity"]
    labels = [s["label"].replace("Ticari PWR ", "PWR ") for s in sim][::-1]
    vals = [s["r_m_over_t"] for s in sim][::-1]
    colors = []
    for lbl in labels:
        if "0,405" in lbl:
            colors.append(CRIMSON)
        elif "Proje" in lbl:
            colors.append(NAVY if "0,57" in lbl else BLUE)
        else:
            colors.append(GOLD)

    y_pos = np.arange(len(labels))
    bars = ax2.barh(y_pos, vals, color=colors, height=0.62, edgecolor="#1E293B", linewidth=0.6)
    ax2.axvspan(6.0, 9.0, color=SKY, alpha=0.25, zorder=0, label="Ticari PWR / VVER Bandı (r_m/t ≈ 6–9)")
    t_min_lim = data["buckling"]["t_min_matpro_mm"]
    rm_t_lim = (4.980 + 0.5 * t_min_lim) / t_min_lim
    lim_lbl = f"n_b = 1,5 Burkulma Sınırı (r_m/t = {rm_t_lim:.2f})".replace(".", ",")
    ax2.axvline(rm_t_lim, color=CRIMSON, linestyle="--", lw=1.1, zorder=1, label=lim_lbl)

    for bar, v in zip(bars, vals):
        ax2.text(v + 0.22, bar.get_y() + bar.get_height() / 2, f"{v:.2f}".replace(".", ","),
                 va="center", ha="left", fontsize=8.0, fontweight="bold", color="#1E293B", zorder=6,
                 bbox=dict(fc="white", ec="none", alpha=0.92, pad=0.6))

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels, fontsize=7.6)
    ax2.set_xlim(0, 15.2)
    ax2.set_ylim(-1.45, len(labels) - 0.35)
    ax2.set_xlabel("Boyutsuz İncelik Oranı, r_m / t  (-)")
    ax2.set_title("(b) Ticari Reaktörlerle Boyutsuz Benzerlik (r_m / t)", loc="left", pad=8)
    ax2.grid(axis="x", linestyle=":", alpha=0.55)
    ax2.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.95, fontsize=7.1)

    fig.savefig(out_path, dpi=350, facecolor="white")
    plt.close(fig)


def make_fig3_thermal_fink(data: dict, out_path: Path) -> None:
    """(a) Radial T(r) at 20 kW/m; (b) Centerline T_0(q') crossover + hot gap."""
    th = data["thermal_20kwm"]
    geom = data["geometry"]
    rp_mm = geom["D_p_mm"] / 2.0
    ri_mm = geom["D_i_mm"] / 2.0
    ro_mm = geom["D_o_mm"] / 2.0

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.0, 4.35), dpi=350,
        gridspec_kw={"wspace": 0.26, "left": 0.07, "right": 0.93, "top": 0.88, "bottom": 0.14},
    )

    # Panel (a)
    r_pel = np.array(th["radial_profile"]["r_pellet_mm"])
    t_c = np.array(th["radial_profile"]["T_const_5000"])
    t_f5 = np.array(th["radial_profile"]["T_fink_5000"])
    t_f36 = np.array(th["radial_profile"]["T_fink_3600"])

    ax1.plot(r_pel, t_c, color=CRIMSON, lw=1.9, linestyle="--", label="Sabit k_p = 3 W/m·K (h_b = 5000)")
    ax1.plot(r_pel, t_f5, color=NAVY, lw=2.2, label="Fink (2000) %95 TD (h_b = 5000)")
    ax1.plot(r_pel, t_f36, color=BLUE, lw=1.8, linestyle="-.", label="Fink (2000) %95 TD (h_b = 3600)")

    # Cladding & coolant tail
    c5 = th["const_kp3_hb5000"]
    f36 = th["fink_hb3600"]
    ax1.plot([rp_mm, ri_mm], [c5["T_ps"], c5["T_zi"]], color=GOLD, lw=1.8, linestyle=":")
    ax1.plot([rp_mm, ri_mm], [f36["T_ps"], f36["T_zi"]], color=GOLD, lw=1.8, linestyle=":")
    ax1.plot([ri_mm, ro_mm], [c5["T_zi"], c5["T_zd"]], color=GREEN, lw=2.3, label="Zarf Cidarı (17,8 °C fark)")
    ax1.plot([ro_mm, ro_mm + 0.55], [c5["T_zd"], 310.0], color=SKY, lw=2.2)

    ax1.axvspan(rp_mm, ri_mm, color="#FEF3C7", alpha=0.55)
    ax1.axvspan(ri_mm, ro_mm, color="#DBEAFE", alpha=0.55)
    ax1.annotate(f"1006,8 °C", xy=(0.0, c5["T_0"]), xytext=(0.75, 1028),
                 fontsize=7.8, fontweight="bold", color=CRIMSON,
                 arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=0.8))
    ax1.annotate(f"919,0 °C", xy=(0.0, f5_0 := th["fink_hb5000"]["T_0"]), xytext=(0.85, 845),
                 fontsize=7.8, fontweight="bold", color=NAVY,
                 arrowprops=dict(arrowstyle="->", color=NAVY, lw=0.8))
    ax1.text(rp_mm + 0.03, 660, "He", fontsize=7.5, color="#92400E", fontweight="bold", ha="center")

    ax1.set_xlim(-0.15, ro_mm + 0.65)
    ax1.set_ylim(280, 1110)
    ax1.set_xlabel("Radyal Konum, r (mm)")
    ax1.set_ylabel("Sıcaklık, T (°C)")
    ax1.set_title("(a) Radyal Sıcaklık Profili (q' = 20 kW/m)", loc="left", pad=8)
    ax1.grid(True, linestyle=":", alpha=0.55)
    ax1.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.95, fontsize=7.5)

    # Panel (b): q' sweep + hot gap secondary axis
    sw = th["qp_sweep"]
    q_arr = np.array(sw["qp_kWm"])
    ax2.plot(q_arr, sw["T0_const_5000"], color=CRIMSON, lw=1.9, linestyle="--", label="T₀ — Sabit k_p = 3 (h_b=5000)")
    ax2.plot(q_arr, sw["T0_fink_5000"], color=NAVY, lw=2.2, label="T₀ — Fink (2000) (h_b=5000)")
    ax2.plot(q_arr, sw["T0_fink_3600"], color=BLUE, lw=1.8, linestyle="-.", label="T₀ — Fink (2000) (h_b=3600)")

    # Mark exact crossover points
    qc5 = th["q_cross_5000_kWm"]
    qc36 = th["q_cross_3600_kWm"]
    t_cross_5 = np.interp(qc5, q_arr, sw["T0_fink_5000"])
    t_cross_36 = np.interp(qc36, q_arr, sw["T0_fink_3600"])
    ax2.scatter([qc5, qc36], [t_cross_5, t_cross_36], color=[NAVY, BLUE], zorder=5, s=36)
    ax2.annotate(f"Çaprazlama\n{qc5:.2f} kW/m".replace(".", ","), xy=(qc5, t_cross_5), xytext=(22.5, 1610),
                 fontsize=7.3, color=NAVY, fontweight="bold", arrowprops=dict(arrowstyle="->", color=NAVY, lw=0.8))
    ax2.annotate(f"1897,2 °C\n(+193,6 °C)", xy=(40.0, th["fink_40_hb5000"]["T_0"]), xytext=(31.0, 1980),
                 fontsize=7.3, color=NAVY, fontweight="bold", arrowprops=dict(arrowstyle="->", color=NAVY, lw=0.8))

    ax2_r = ax2.twinx()
    ax2_r.plot(q_arr, sw["hot_gap_5000_mm"], color=GREEN, lw=1.6, linestyle=":", label="Sıcak Boşluk δ (h_b=5000)")
    ax2_r.plot(q_arr, sw["hot_gap_3600_mm"], color=GOLD, lw=1.5, linestyle=":", label="Sıcak Boşluk δ (h_b=3600)")
    ax2_r.axhline(0.0, color=SLATE, lw=0.7, linestyle="-")
    ax2_r.set_ylabel("Sıcak Pelet-Zarf Boşluğu, δ_sıcak (mm)", color=GREEN)
    ax2_r.tick_params(axis="y", colors=GREEN)
    ax2_r.set_ylim(-0.005, 0.085)

    ax2.set_xlim(10, 40.5)
    ax2.set_ylim(450, 2250)
    ax2.set_xlabel("Doğrusal Isı Üretimi, q' (kW/m)")
    ax2.set_ylabel("Pelet Merkez Sıcaklığı, T₀ (°C)")
    ax2.set_title("(b) Isıl Güç Taraması: Fink Geçişi ve Boşluk Kontrolü", loc="left", pad=8)
    ax2.grid(True, linestyle=":", alpha=0.55)

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, facecolor="white", framealpha=0.93, fontsize=7.0)

    fig.savefig(out_path, dpi=350, facecolor="white")
    plt.close(fig)


def make_fig4_buckling_stress(data: dict, out_path: Path) -> None:
    """(a) Buckling pressure p_kr(t) with MATPRO vs 80 GPa; (b) BOL circumferential stress."""
    bck = data["buckling"]
    crv = bck["curve"]
    t_arr = np.array(crv["t_mm"])

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.0, 4.35), dpi=350,
        gridspec_kw={"wspace": 0.24, "left": 0.07, "right": 0.97, "top": 0.88, "bottom": 0.14},
    )

    # Panel (a): Buckling pressure
    ax1.axhspan(0, 13.5, color=CRIMSON, alpha=0.10, label="Çökme Risk Bölgesi (λ < 1,0)")
    if "pkr_80_MPa" in crv:
        ax1.plot(t_arr, crv["pkr_80_MPa"], color=NAVY, lw=2.2, label="p_kr (Ön Hesap: E = 80 GPa)")
    ax1.plot(t_arr, crv["pkr_matpro_MPa"], color=BLUE, lw=2.0, linestyle="--", label="p_kr (MATPRO 623 K: E = 74,7 GPa)")
    ax1.axhline(13.5, color=CRIMSON, lw=1.4, linestyle="--", label="Net Dış Basınç BOL (13,5 MPa)")
    ax1.axhline(20.25, color=GOLD, lw=1.3, linestyle=":", label="Güvenlik Sınırı (n_b = 1,5 → 20,25 MPa)")

    # Key markers
    ax1.axvline(0.405, color=CRIMSON, lw=1.0, linestyle="-.")
    ax1.scatter([0.405, 0.502, 0.570], [10.32, 20.25, 30.20], color=[CRIMSON, GOLD, GREEN], zorder=5, s=36)
    ax1.annotate("t₀ = 0,405 mm\nλ = 0,76 (MATPRO)\nÇÖKME RİSKİ", xy=(0.405, 10.32), xytext=(0.422, 4.2),
                 fontsize=7.3, fontweight="bold", color=CRIMSON, arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=0.8))
    ax1.annotate("t_min = 0,502 mm\n(n_b = 1,5)", xy=(0.502, 20.25), xytext=(0.425, 29.0),
                 fontsize=7.3, fontweight="bold", color="#92400E", arrowprops=dict(arrowstyle="->", color=GOLD, lw=0.9))
    ax1.annotate("Önerilen t = 0,57 mm\np_kr = 30,2 MPa (λ = 2,24)", xy=(0.570, 30.20), xytext=(0.560, 14.5),
                 fontsize=7.2, fontweight="bold", color=GREEN,
                 bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="none", alpha=0.92),
                 arrowprops=dict(arrowstyle="->", color=GREEN, lw=0.9))

    ax1.set_xlim(0.35, 0.70)
    ax1.set_ylim(0, 65)
    ax1.set_xlabel("Zarf Cidar Kalınlığı, t (mm)  [D_d = 10,77 mm sabit]")
    ax1.set_ylabel("Kritik Dış Burkulma Basıncı, p_kr (MPa)")
    ax1.set_title("(a) Cidar Kalınlığına Bağlı Elastik Burkulma Kararlılığı", loc="left", pad=8)
    ax1.grid(True, linestyle=":", alpha=0.55)
    ax1.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.94, fontsize=7.2)

    # Panel (b): BOL Hoop Stress Comparison
    ax2.plot(t_arr, crv["bol_thin_MPa"], color=BLUE, lw=1.8, linestyle="--", label="İnce Cidar Formülü |σ_θ|")
    ax2.plot(t_arr, crv["bol_lame_MPa"], color=NAVY, lw=2.0, label="Kesin Lamé İç Yüzey |σ_θ(r_i)|")
    ax2.plot(t_arr, crv["bol_coupled_MPa"], color=CRIMSON, lw=2.2, label="Bağlaşık (Lamé + Isıl |σ_θ|)")

    ax2.axhspan(200, 260, color=GREEN, alpha=0.10, label="Zry-4 350 °C Akma Sınırı Alt Bandı (≥ 200 MPa)")
    ax2.axhline(200, color=GREEN, lw=1.2, linestyle="--")

    # Annotate t0=0.405 and t=0.57 dynamically from computed curve
    c_0405 = float(np.interp(0.405, t_arr, crv["bol_coupled_MPa"]))
    c_057 = float(np.interp(0.570, t_arr, crv["bol_coupled_MPa"]))
    ax2.scatter([0.405, 0.570], [c_0405, c_057], color=CRIMSON, zorder=5, s=34)
    ax2.annotate(f"{c_0405:.1f} MPa\n(t = 0,405 mm)".replace(".", ","), xy=(0.405, c_0405), xytext=(0.435, 212),
                 fontsize=7.3, fontweight="bold", color=CRIMSON, arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=0.8))
    ax2.annotate(f"{c_057:.1f} MPa\n(t = 0,57 mm)".replace(".", ","), xy=(0.570, c_057), xytext=(0.575, 168),
                 fontsize=7.3, fontweight="bold", color=NAVY, arrowprops=dict(arrowstyle="->", color=NAVY, lw=0.8))

    ax2.set_xlim(0.35, 0.70)
    ax2.set_ylim(95, 250)
    ax2.set_xlabel("Zarf Cidar Kalınlığı, t (mm)")
    ax2.set_ylabel("BOL İç Yüzey Çevresel Basma Gerilmesi, |σ_θ| (MPa)")
    ax2.set_title("(b) BOL Çevresel Gerilme: İnce Cidar vs Lamé + Isıl", loc="left", pad=8)
    ax2.grid(True, linestyle=":", alpha=0.55)
    ax2.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.94, fontsize=7.2)

    fig.savefig(out_path, dpi=350, facecolor="white")
    plt.close(fig)


def make_fig5_atf_loca(data: dict, out_path: Path) -> None:
    """(a) 5-Material M_T vs M_b map; (b) 1204 C Cathcart-Pawel RG 1.157 time to 17% ECR."""
    mats = data["materials_comparison"]
    loca = data["loca_oxidation"]["table"]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.0, 4.45), dpi=350,
        gridspec_kw={"wspace": 0.25, "left": 0.07, "right": 0.97, "top": 0.88, "bottom": 0.14},
    )

    # Panel (a): M_T vs M_b scatter (skip duplicate PDF2 Zry-4 & thin FeCrAl shares same MT,Mb)
    plot_items = [
        ("Zircaloy-4 (MATPRO)", 42.5, 86.5, NAVY, "o", (26, -18)),
        ("Zr-Nb (ZIRLO/M5 tipi)", 43.9, 88.1, BLUE, "s", (28, 8)),
        ("Cr-Kaplı Zry-4", 44.1, 91.9, GREEN, "^", (-14, 28)),
        ("FeCrAl (C35M)", 200.3, 194.7, GOLD, "D", (-48, -24)),
        ("SiC/SiC (Işınlanmamış)", 69.3, 236.8, "#0F766E", "P", (8, -16)),
        ("SiC/SiC (Işınlanmış)", 311.7, 236.8, CRIMSON, "X", (-68, -24)),
    ]

    ax1.axvspan(0, 80, ymin=0.25, ymax=1.0, color=SKY, alpha=0.14)
    ax1.text(12, 248, "İdeal Bölge:\nDüşük M_T, Yüksek M_b", fontsize=7.3, color=NAVY, fontweight="bold")

    for name, mt, mb, col, mk, offset in plot_items:
        ax1.scatter(mt, mb, color=col, marker=mk, s=78, edgecolor="#1E293B", linewidth=0.7, zorder=5)
        ax1.annotate(f"{name}\n({mt:.1f}, {mb:.1f})".replace(".", ","),
                     xy=(mt, mb), xytext=offset, textcoords="offset points",
                     fontsize=7.1, fontweight="bold", color=col,
                     arrowprops=dict(arrowstyle="-", color=SLATE, lw=0.6))

    # Arrow showing SiC/SiC irradiation degradation
    ax1.annotate("", xy=(302, 236.8), xytext=(79, 236.8),
                 arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=1.6, linestyle="--"))
    ax1.text(190, 241.5, "Nötron Işınlanması (k: 18 → 4 W/m·K)", ha="center", fontsize=7.1, color=CRIMSON, fontweight="bold")

    ax1.set_xlim(0, 345)
    ax1.set_ylim(55, 265)
    ax1.set_xlabel("Isıl Gerilme Duyarlılığı, M_T = Eα / [k_z(1−ν)]  (kPa·m/W)")
    ax1.set_ylabel("Burkulma Rijitliği, M_b = E / (1−ν²)  (GPa)")
    ax1.set_title("(a) 5 Zarf Malzemesinin Çift Eksenli Performans Haritası (350 °C)", loc="left", pad=8)
    ax1.grid(True, linestyle=":", alpha=0.55)

    # Panel (b): LOCA time to 17% ECR
    t_labels = [f"{row['t_mm']:.3f} mm".replace(".", ",").rstrip("0").rstrip(",") if row["t_mm"] != 0.405 else "0,405 mm"
                for row in loca]
    t_labels = ["0,405 mm\n(Başlangıç)", "0,500 mm\n(Min. Güvenli)", "0,570 mm\n(Önerilen)", "0,650 mm\n(Üst Sınır)"]
    x = np.arange(len(loca))
    w = 0.36
    rg1 = [row["tau_rg1_min"] for row in loca]
    rg2 = [row["tau_rg2_min"] for row in loca]

    b1 = ax2.bar(x - w / 2, rg1, width=w, color=NAVY, edgecolor="#1E293B", lw=0.6, label="Tek Taraflı Oksitlenme (Patlama Öncesi)")
    b2 = ax2.bar(x + w / 2, rg2, width=w, color=CRIMSON, edgecolor="#1E293B", lw=0.6, label="Çift Taraflı Oksitlenme (Patlama Sonrası)")

    for bar, v in zip(b1, rg1):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.45, f"{v:.1f} dk".replace(".", ","),
                 ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=NAVY)
    for bar, v in zip(b2, rg2):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.45, f"{v:.1f} dk".replace(".", ","),
                 ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=CRIMSON)

    ax2.annotate("Cidar kalınlaşınca\nLOCA marjı ~2× artar", xy=(2 - w / 2, rg1[2] + 1.8), xytext=(0.25, 22.0),
                 fontsize=7.4, fontweight="bold", color=GREEN,
                 arrowprops=dict(arrowstyle="->", color=GREEN, lw=1.0))

    ax2.set_xticks(x)
    ax2.set_xticklabels(t_labels, fontsize=7.8)
    ax2.set_ylim(0, 28.5)
    ax2.set_ylabel("%17 ECR Sınırına Ulaşma Süresi (dakika)")
    ax2.set_title("(b) 1204 °C LOCA Oksitlenme Marjı (Cathcart-Pawel & RG 1.157)", loc="left", pad=8)
    ax2.grid(axis="y", linestyle=":", alpha=0.55)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.94, fontsize=7.3)

    fig.savefig(out_path, dpi=350, facecolor="white")
    plt.close(fig)


def make_fig6_gantt_plan(out_path: Path) -> None:
    """3-Month (12-Week) two-researcher Gantt chart with monthly advisor milestones."""
    fig, ax = plt.subplots(
        figsize=(11.0, 4.45), dpi=350,
        gridspec_kw={"left": 0.29, "right": 0.98, "top": 0.71, "bottom": 0.14},
    )

    # (label, start_week, duration_weeks, owner_role)
    tasks = [
        ("İP1: Literatür & Malzeme Veri Tabanı", 1, 2, "Ortak"),
        ("İP2: Parametrik 3B CAD Modeli", 2, 2, "Emir"),
        ("İP3: Analitik Hesap & Mesh Doğrulama", 3, 2, "Eyüphan"),
        ("İP4: Termal & Fink Duyarlılık Analizleri", 4, 2, "Emir"),
        ("İP5: Termo-Mekanik & Burkulma (BOL/EOL)", 6, 2, "Eyüphan"),
        ("İP6: Cidar Optimizasyonu & 5 Malzeme ATF", 8, 2, "Ortak"),
        ("İP7: LOCA Kazası & Oksitlenme Analizi", 10, 1, "Ortak"),
        ("İP8: 2209-A Sonuç Raporu & Bildiri", 9, 4, "Ortak"),
    ]
    owner_colors = {
        "Emir": NAVY,
        "Eyüphan": BLUE,
        "Ortak": GOLD,
    }

    y_pos = np.arange(len(tasks))[::-1]
    for yp, (lbl, st, dur, owner) in zip(y_pos, tasks):
        ax.barh(yp, dur, left=st - 1, height=0.58, color=owner_colors[owner], edgecolor="#000000", lw=0.7)
        end_w = st + dur - 1
        bar_lbl = f"H{st}" if dur == 1 else f"H{st}–H{end_w}"
        ax.text(st - 1 + dur / 2, yp, bar_lbl, ha="center", va="center",
                color="white", fontsize=7.8, fontweight="bold")

    # Monthly separators and advisor review diamonds (Weeks 4, 8, 12)
    for m_idx, w in enumerate([4, 8, 12], start=1):
        ax.axvline(w, color=SLATE, linestyle="--", lw=0.85, alpha=0.7)
        ax.text(w - 2, len(tasks) - 0.22, f"{m_idx}. Ay", ha="center", va="bottom", fontsize=8.6, fontweight="bold", color="#000000")
        ax.scatter(w, -0.78, marker="D", s=50, color=CRIMSON, edgecolor="#000000", lw=0.6, clip_on=False, zorder=6)

    ax.set_yticks(y_pos)
    ax.set_yticklabels([t[0] for t in tasks], fontsize=8.4, fontweight="bold", color="#000000")
    ax.set_xlim(0, 12)
    ax.set_ylim(-0.95, len(tasks) - 0.35)
    ax.set_xticks(range(0, 13, 1))
    ax.set_xticklabels([f"H{i}" if i > 0 else "0" for i in range(0, 13, 1)], fontsize=8.2)
    ax.set_xlabel("Proje Süresi — Toplam 3 Ay / 12 Hafta (Kırmızı Karolar: Danışman Ara Değerlendirme Toplantıları)")
    ax.grid(axis="x", linestyle=":", alpha=0.45)

    fig.text(0.02, 0.94, "TÜBİTAK 2209-A 3 Aylık İş-Zaman Çizelgesi ve Ekip Görev Dağılımı",
             fontsize=10.8, fontweight="bold", color="#000000")

    legend_handles = [
        patches.Patch(facecolor=NAVY, edgecolor="#000000", label="Emir Cemal KESEK (CAD & Termal)"),
        patches.Patch(facecolor=BLUE, edgecolor="#000000", label="Eyüphan KILIÇASLAN (Analitik, Yapısal & Burkulma)"),
        patches.Patch(facecolor=GOLD, edgecolor="#000000", label="Ortak Çalışma (Literatür, ATF, LOCA & Raporlama)"),
        plt.Line2D([0], [0], marker="D", color="w", markerfacecolor=CRIMSON, markeredgecolor="#000000", markersize=7, label="Danışman Onay / Ara Değerlendirme"),
    ]
    fig.legend(handles=legend_handles, loc="upper left", bbox_to_anchor=(0.02, 0.90),
               ncol=2, frameon=True, facecolor="#FFFFFF", edgecolor="#444444", fontsize=7.8)

    fig.savefig(out_path, dpi=350, facecolor="white")
    plt.close(fig)


def main() -> None:
    setup_rc()
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    make_fig2_geometry_similarity(data, ASSETS_DIR / "fig2_geometry_similarity.png")
    make_fig3_thermal_fink(data, ASSETS_DIR / "fig3_thermal_fink.png")
    make_fig4_buckling_stress(data, ASSETS_DIR / "fig4_buckling_stress.png")
    make_fig5_atf_loca(data, ASSETS_DIR / "fig5_atf_loca.png")
    make_fig6_gantt_plan(ASSETS_DIR / "fig6_gantt_plan.png")
    print("Successfully generated fig2..fig6 at 350 DPI.")


if __name__ == "__main__":
    main()
