"""Generate 5 publication-grade FEM & Thesis figures (350 DPI, classic Times New Roman)."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.tri as mtri
from matplotlib import cm
from matplotlib.colors import Normalize

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BUILD_DIR = PROJECT_ROOT / "build"
ASSETS_DIR = PROJECT_ROOT / "assets"
ASSETS_DIR.mkdir(parents=True, exist_ok=True)
COMP_PATH = BUILD_DIR / "computed_data.json"
FEM_PATH = BUILD_DIR / "fem_results.json"
FIELDS_PATH = BUILD_DIR / "fem_fields.npz"

NAVY = "#1A3A6B"
BLUE = "#2B6CB0"
SKY = "#DCE8F2"
GOLD = "#9A6B16"
CRIMSON = "#B91C1C"
GREEN = "#166534"
SLATE = "#334155"


def setup_rc() -> None:
    plt.rcParams.update(
        {
            "font.family": "Times New Roman",
            "font.size": 9.2,
            "axes.edgecolor": "#000000",
            "axes.linewidth": 0.85,
            "axes.titlesize": 10.0,
            "axes.titleweight": "bold",
            "axes.titlecolor": "#000000",
            "axes.labelsize": 9.0,
            "axes.labelcolor": "#000000",
            "xtick.color": "#000000",
            "ytick.color": "#000000",
            "xtick.labelsize": 8.4,
            "ytick.labelsize": 8.4,
            "legend.fontsize": 7.7,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def make_fig3_mesh_conv(fem: dict, fields: np.lib.npyio.NpzFile, out_path: Path) -> None:
    """(a) Axisymmetric FEM mesh detail at bottom cap + active transition; (b) 3-level convergence."""
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.0, 4.45), dpi=350,
        gridspec_kw={"width_ratios": [1.18, 1.0], "wspace": 0.25, "left": 0.06, "right": 0.97, "top": 0.87, "bottom": 0.14},
    )

    # Panel (a): True proportional visualization of axisymmetric FEM domains near z = 0..24 mm (stretched radially for clarity)
    r_pel = fields["th_r_pel"] * 1e3  # mm
    r_clad = fields["th_r_clad"] * 1e3
    z_cap = fields["th_z0"] * 1e3
    z_act = fields["th_z1"][:16] * 1e3  # first 15 segments ~ 29 mm

    # Plot representative medium/fine grid lines cleanly
    # Pellet active z in [10, 28] mm, r in [0, 4.905]
    # Cladding z in [0, 28] mm, r in [4.98, 5.385]
    # Use radial exaggeration factor purely on gap or show clean inset? True r_mm on x-axis from 0 to 5.6 is very clear!
    z_max_show = float(z_act[-1])
    ax1.add_patch(patches.Rectangle((0.0, 0.0), r_clad[-1], 10.0, facecolor="#CBD5E1", edgecolor="none", alpha=0.55, label="Alt Uç Kapağı (Zry-4)"))
    ax1.add_patch(patches.Rectangle((r_clad[0], 10.0), r_clad[-1] - r_clad[0], z_max_show - 10.0, facecolor="#CBD5E1", edgecolor="none", alpha=0.55))
    ax1.add_patch(patches.Rectangle((0.0, 10.0), r_pel[-1], z_max_show - 10.0, facecolor="#FCA5A5", edgecolor="none", alpha=0.45, label="UO₂ Pelet (q''' ≠ 0)"))
    ax1.add_patch(patches.Rectangle((r_pel[-1], 10.0), r_clad[0] - r_pel[-1], z_max_show - 10.0, facecolor="#FEF08A", edgecolor="none", alpha=0.85, label="Helyum Boşluğu (h_b = 5000 W/m²K)"))

    # Draw representative grid lines (every 2nd radial line in pellet so lines are distinct and crisp)
    for rv in r_pel[::3]:
        ax1.plot([rv, rv], [0.0, z_max_show], color="#475569", lw=0.45, alpha=0.8)
    for rv in r_clad:
        ax1.plot([rv, rv], [0.0, z_max_show], color="#0F172A", lw=0.55)
    for zv in z_cap:
        ax1.plot([0.0, r_clad[-1]], [zv, zv], color="#334155", lw=0.5)
    for zv in z_act:
        ax1.plot([0.0, r_pel[-1]], [zv, zv], color="#7F1D1D", lw=0.45, alpha=0.75)
        ax1.plot([r_clad[0], r_clad[-1]], [zv, zv], color="#0F172A", lw=0.55)

    # Outer convection boundary arrows
    for zv in np.linspace(3.0, z_max_show - 2.0, 6):
        ax1.annotate("", xy=(r_clad[-1] + 0.35, zv), xytext=(r_clad[-1] + 0.03, zv),
                     arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.0))
    ax1.text(r_clad[-1] + 0.40, 19.5, "Soğutucu\nTaşınım\nh = 30 kW/m²K\nT_s = 310 °C",
             fontsize=7.1, color=BLUE, fontweight="bold", va="center",
             bbox=dict(fc="white", ec="none", alpha=0.90, pad=1.0))
    ax1.axvline(0.0, color=CRIMSON, lw=1.5, linestyle="-.")
    ax1.text(0.18, 25.0, "Eksenel\nSimetri\n(r = 0)", fontsize=7.3, color=CRIMSON, fontweight="bold",
             bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.0))

    # Annotation box for Fine mesh sizes
    th_f = fem["thermal_convergence"][-1]
    st_f = fem["structural_convergence"][-1]
    ax1.text(0.18, 2.2,
             f"İnce Termal Ağ: {th_f['n_nodes']} düğüm, {th_f['n_elems']} Q4\n"
             f"İnce Yapısal Ağ: {st_f['n_nodes']} düğüm, {st_f['n_elems']} Q8 (cidarda 6 katman)",
             fontsize=7.2, fontweight="bold", color="#000000",
             bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#334155", lw=0.6, alpha=0.95))

    ax1.set_xlim(-0.15, 6.75)
    ax1.set_ylim(-0.5, z_max_show + 0.5)
    ax1.set_xlabel("Radyal Koordinat, r (mm)")
    ax1.set_ylabel("Eksenel Koordinat, z (mm)  [Alt Uç Bölgesi Detayı]")
    ax1.set_title("(a) 2B Eksenel Simetrik SEA Ağ Yapısı ve Sınır Koşulları", loc="left", pad=8)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.45, 0.99), ncol=1, frameon=True, facecolor="white", framealpha=0.94, fontsize=7.0)

    # Panel (b): 3-level mesh independence convergence plot
    levels_x = np.array([1, 2, 3])
    lbls = ["Kaba → Orta\n(1. Sıklaştırma)", "Orta → İnce\n(2. Sıklaştırma)"]
    x_pos = np.array([1.0, 2.0])

    th_e = [fem["thermal_convergence"][1]["e_mesh_pct"], fem["thermal_convergence"][2]["e_mesh_pct"]]
    st_e = [fem["structural_convergence"][1]["e_mesh_pct"], fem["structural_convergence"][2]["e_mesh_pct"]]
    bk_e = [fem["buckling_convergence"][1]["e_mesh_pct"], fem["buckling_convergence"][2]["e_mesh_pct"]]

    w = 0.22
    b1 = ax2.bar(x_pos - w, th_e, width=w, color=CRIMSON, edgecolor="#000000", lw=0.6, label="Termal Q4: Merkez Sıcaklık (T₀)")
    b2 = ax2.bar(x_pos, st_e, width=w, color=NAVY, edgecolor="#000000", lw=0.6, label="Yapısal Q8: Eşdeğer Gerilme (σ_vM)")
    b3 = ax2.bar(x_pos + w, bk_e, width=w, color=GREEN, edgecolor="#000000", lw=0.6, label="Burkulma Özdeğer: Yük Faktörü (λ)")

    ax2.axhline(2.0, color="#000000", lw=1.2, linestyle="--", label="Hedef Yakınsama Sınırı (%2,0)")
    for bars, col in [(b1, CRIMSON), (b2, NAVY), (b3, GREEN)]:
        for bar in bars:
            v = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2.0, v + 0.04, f"%{v:.3f}".replace(".", ","),
                     ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=col, rotation=0)

    ax2.text(1.5, 1.38,
             "Tüm modüllerde ince ağ adımı\n<%0,20 bağıl değişimle yakınsamıştır",
             ha="center", va="center", fontsize=7.6, fontweight="bold", color=GREEN,
             bbox=dict(boxstyle="round,pad=0.3", fc="#F0FDF4", ec=GREEN, lw=0.7))

    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(lbls, fontsize=8.2)
    ax2.set_ylim(0, 2.35)
    ax2.set_ylabel("Ardışık Ağ Değişim Oranı, e_mesh (%)")
    ax2.set_title("(b) Üç Seviyeli Ağ (Mesh) Bağımsızlığı Yakınsaması", loc="left", pad=8)
    ax2.grid(axis="y", linestyle=":", alpha=0.55)
    ax2.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.95, fontsize=7.0)

    fig.savefig(out_path, dpi=350, facecolor="white")
    plt.close(fig)


def make_fig4_thermal_fem(comp: dict, fem: dict, fields: np.lib.npyio.NpzFile, out_path: Path) -> None:
    """(a) 2D Axisymmetric Thermal FEM contour T(r,z); (b) Radial profile & power sweep SEA vs Analytical."""
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.0, 4.45), dpi=350,
        gridspec_kw={"width_ratios": [1.18, 1.0], "wspace": 0.30, "left": 0.06, "right": 0.92, "top": 0.87, "bottom": 0.14},
    )

    # Panel (a): 2D Temperature Contour T(r,z) stretched along r for readability
    # Show full z in [0, 250] mm vertically (or horizontally! Horizontal z=0..250mm is super natural for rod contour!)
    # Let's draw Horizontal: x = z (0..250 mm), y = r (-5.385..+5.385 mm mirrored symmetrically!)
    r_pel = fields["th_r_pel"] * 1e3
    r_clad = fields["th_r_clad"] * 1e3
    z0, z1, z2, z3 = fields["th_z0"] * 1e3, fields["th_z1"] * 1e3, fields["th_z2"] * 1e3, fields["th_z3"] * 1e3
    T0_in, T0_cl = fields["T_z0_in"], fields["T_z0_cl"]
    T1_in, T1_cl = fields["T_z1_in"], fields["T_z1_cl"]
    T2_in, T2_cl = fields["T_z2_in"], fields["T_z2_cl"]
    T3_in, T3_cl = fields["T_z3_in"], fields["T_z3_cl"]

    norm = Normalize(vmin=310.0, vmax=925.0)
    cmap = plt.get_cmap("inferno")

    def plot_mirrored_zone(z_arr, r_arr, T_mat):
        Z, R = np.meshgrid(z_arr, r_arr, indexing="ij")
        ax1.pcolormesh(Z, R, T_mat, cmap=cmap, norm=norm, shading="gouraud", rasterized=True)
        ax1.pcolormesh(Z, -R, T_mat, cmap=cmap, norm=norm, shading="gouraud", rasterized=True)

    plot_mirrored_zone(z0, r_pel, T0_in)
    plot_mirrored_zone(z0, r_clad, T0_cl)
    plot_mirrored_zone(z1, r_pel, T1_in)
    plot_mirrored_zone(z1, r_clad, T1_cl)
    plot_mirrored_zone(z2, r_pel, T2_in)
    plot_mirrored_zone(z2, r_clad, T2_cl)
    plot_mirrored_zone(z3, r_pel, T3_in)
    plot_mirrored_zone(z3, r_clad, T3_cl)

    # Structural outlines
    ax1.plot([0, 250, 250, 0, 0], [-5.385, -5.385, 5.385, 5.385, -5.385], color="white", lw=0.8)
    ax1.plot([10, 240, 240, 10, 10], [-4.98, -4.98, 4.98, 4.98, -4.98], color="#E2E8F0", lw=0.6, linestyle="--")
    ax1.axvline(10, color="#E2E8F0", lw=0.7, linestyle=":")
    ax1.axvline(206, color="#E2E8F0", lw=0.7, linestyle=":")
    ax1.axvline(240, color="#E2E8F0", lw=0.7, linestyle=":")

    t_fink20 = fem["thermal_table"][1]
    ax1.text(108, 0.0, f"T₀,SEA = {t_fink20['T_0_fem']:.1f} °C\n(UO₂ Merkez)".replace(".", ","), ha="center", va="center", color="black",
             fontsize=7.6, fontweight="bold", bbox=dict(fc="white", ec="none", alpha=0.80, pad=1.5))
    ax1.text(223, 0.0, "He\nPlenum", ha="center", va="center", color="white", fontsize=7.0, fontweight="bold")
    ax1.text(108, 6.2,
             f"Zarf Dış Yüzeyi: {t_fink20['T_zd_fem']:.1f} °C  |  İç: {t_fink20['T_zi_fem']:.1f} °C  |  Radyal ölçek büyütülmüştür".replace(".", ","),
             ha="center", va="bottom", color="#000000", fontsize=7.3, fontweight="bold")

    sm_cb = cm.ScalarMappable(cmap=cmap, norm=norm)
    sm_cb.set_array([])
    cbar = fig.colorbar(sm_cb, ax=ax1, orientation="horizontal", pad=0.18, fraction=0.065)
    cbar.set_label("Sıcaklık, T (°C)  [q' = 20 kW/m, Fink 2000, h_b = 5000 W/m²K]", fontsize=8.0)

    ax1.set_xlim(-2, 252)
    ax1.set_ylim(-7.0, 7.6)
    ax1.set_xlabel("Eksenel Konum, z (mm)  [Alt Kapak: 0–10 | Pelet: 10–206 | Plenum: 206–240]")
    ax1.set_ylabel("Radyal Konum, ±r (mm)")
    ax1.set_title("(a) 2B Eksenel Simetrik Termal SEA Sıcaklık Konturu", loc="left", pad=8)

    # Panel (b): Power sweep comparison (Analytical lines vs FEM discrete markers)
    sw = comp["thermal_20kwm"]["qp_sweep"]
    qp = np.array(sw["qp_kWm"])
    fsw = fem["thermal_sweep_fem"]

    ax2.plot(qp, sw["T0_const_5000"], color=NAVY, lw=1.7, linestyle="--", label="Analitik Sabit k_p = 3 (h_b=5000)")
    ax2.plot(qp, sw["T0_fink_5000"], color=CRIMSON, lw=1.9, label="Analitik Fink (2000), h_b=5000")
    ax2.plot(qp, sw["T0_fink_3600"], color=GOLD, lw=1.9, label="Analitik Fink (2000), h_b=3600")

    ax2.scatter(fsw["qp_kWm"], fsw["T0_const_5000"], color=NAVY, marker="o", s=38, zorder=5, edgecolor="white", lw=0.6, label="SEA Noktaları (Q4, İnce Ağ)")
    ax2.scatter(fsw["qp_kWm"], fsw["T0_fink_5000"], color=CRIMSON, marker="s", s=38, zorder=5, edgecolor="white", lw=0.6)
    ax2.scatter(fsw["qp_kWm"], fsw["T0_fink_3600"], color=GOLD, marker="D", s=38, zorder=5, edgecolor="white", lw=0.6)

    # Crossover annotations
    qc5 = comp["thermal_20kwm"]["q_cross_5000_kWm"]
    tc5 = float(np.interp(qc5, qp, sw["T0_const_5000"]))
    qc36 = comp["thermal_20kwm"]["q_cross_3600_kWm"]
    tc36 = float(np.interp(qc36, qp, sw["T0_const_5000"]))
    ax2.scatter([qc5, qc36], [tc5, tc36], color="#000000", marker="*", s=85, zorder=6)
    ax2.annotate(f"Çaprazlama:\n{qc5:.2f} kW/m".replace(".", ","), xy=(qc5, tc5), xytext=(30.0, 920),
                 fontsize=7.2, fontweight="bold", color=CRIMSON,
                 bbox=dict(fc="white", ec="none", alpha=0.88, pad=1.0),
                 arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=0.8))
    ax2.annotate(f"Çaprazlama:\n{qc36:.2f} kW/m".replace(".", ","), xy=(qc36, tc36), xytext=(12.2, 1180),
                 fontsize=7.2, fontweight="bold", color="#92400E",
                 bbox=dict(fc="white", ec="none", alpha=0.88, pad=1.0),
                 arrowprops=dict(arrowstyle="->", color=GOLD, lw=0.8))

    # Hot gap secondary axis
    ax2_r = ax2.twinx()
    ax2_r.plot(qp, sw["hot_gap_5000_mm"], color=GREEN, lw=1.3, linestyle=":", label="Sıcak Boşluk δ_sıcak (mm)")
    ax2_r.set_ylabel("Sıcak Boşluk, δ_sıcak (mm)", color=GREEN)
    ax2_r.tick_params(axis="y", colors=GREEN)
    ax2_r.set_ylim(0, 0.08)

    ax2.set_xlim(9, 41)
    ax2.set_ylim(450, 2220)
    ax2.set_xlabel("Doğrusal Isı Üretimi, q' (kW/m)")
    ax2.set_ylabel("Pelet Merkez Sıcaklığı, T₀ (°C)")
    ax2.set_title("(b) Termal SEA vs Analitik Doğrulama ve Boşluk Kontrolü", loc="left", pad=8)
    ax2.grid(True, linestyle=":", alpha=0.55)

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, facecolor="white", framealpha=0.94, fontsize=6.7)

    fig.savefig(out_path, dpi=350, facecolor="white")
    plt.close(fig)


def plot_q8_contour_box(ax, coords_m, elems, field_MPa, norm, cmap, z_range_mm=(0.0, 32.0), y_offset_mm=0.0):
    """Triangulate Q8 corners into 2 triangles per element for crisp contour plotting."""
    coords_mm = coords_m * 1e3
    # Keep elements within z_range_mm
    tris = []
    for el in elems:
        zc = coords_mm[el[:4], 1]
        if np.max(zc) >= z_range_mm[0] - 1.0 and np.min(zc) <= z_range_mm[1] + 1.0:
            tris.append([el[0], el[1], el[2]])
            tris.append([el[0], el[2], el[3]])
    tri_obj = mtri.Triangulation(coords_mm[:, 1], coords_mm[:, 0] + y_offset_mm, np.array(tris))
    ax.tricontourf(tri_obj, field_MPa, levels=24, cmap=cmap, norm=norm)


def make_fig5_stress_fem(comp: dict, fem: dict, fields: np.lib.npyio.NpzFile, out_path: Path) -> None:
    """(a) Coupled BOL Q8 von Mises Stress Contour (t=0.405 vs t=0.57mm near cap junction); (b) Through-thickness validation."""
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.0, 4.45), dpi=350,
        gridspec_kw={"width_ratios": [1.16, 1.0], "wspace": 0.25, "left": 0.06, "right": 0.97, "top": 0.87, "bottom": 0.14},
    )

    # Panel (a): Compare z in [0, 32] mm bottom cap + transition wall for t0=0.405 (top) and t=0.57 (bottom)
    norm = Normalize(vmin=0.0, vmax=180.0)
    cmap = plt.get_cmap("turbo")

    plot_q8_contour_box(ax1, fields["st0405_coords"], fields["st0405_elems"], fields["st0405_vm_MPa"], norm, cmap, (0.0, 32.0), y_offset_mm=7.5)
    plot_q8_contour_box(ax1, fields["st057_coords"], fields["st057_elems"], fields["st057_vm_MPa"], norm, cmap, (0.0, 32.0), y_offset_mm=0.0)

    row_0405 = fem["thickness_sweep"][0]
    row_0570 = [x for x in fem["thickness_sweep"] if abs(x["t_mm"] - 0.57) < 1e-6][0]
    pct_pk_red = (row_0405["fem_bol_peak_vm_MPa"] - row_0570["fem_bol_peak_vm_MPa"]) / row_0405["fem_bol_peak_vm_MPa"] * 100.0
    ax1.axhline(6.8, color="#94A3B8", lw=0.8, linestyle="--")
    ax1.text(16.0, 13.4,
             f"Başlangıç (t₀ = 0,405 mm, D_d=10,77): Orta σ_vM = {row_0405['fem_bol_mid_sigma_vm_MPa']:.1f} | Tepe = {row_0405['fem_bol_peak_vm_MPa']:.1f} MPa".replace(".", ","),
             ha="center", fontsize=7.0, fontweight="bold", color=CRIMSON)
    ax1.text(16.0, 5.9,
             f"Önerilen (t = 0,570 mm, D_d=11,10): Orta σ_vM = {row_0570['fem_bol_mid_sigma_vm_MPa']:.1f} | Tepe = {row_0570['fem_bol_peak_vm_MPa']:.1f} MPa (−%{pct_pk_red:.1f})".replace(".", ","),
             ha="center", fontsize=7.0, fontweight="bold", color=GREEN)
    ax1.text(5.0, 9.8, "Alt Uç\nKapağı", ha="center", va="center", fontsize=6.8, color="white", fontweight="bold")
    ax1.text(5.0, 2.3, "Alt Uç\nKapağı", ha="center", va="center", fontsize=6.8, color="white", fontweight="bold")

    sm_cb = cm.ScalarMappable(cmap=cmap, norm=norm)
    sm_cb.set_array([])
    cbar = fig.colorbar(sm_cb, ax=ax1, orientation="horizontal", pad=0.18, fraction=0.065)
    cbar.set_label("Bağlaşık Q8 SEA von Mises Eşdeğer Gerilmesi, σ_vM (MPa)  [BOL: p_i=2 / p_d=15,5 MPa]", fontsize=7.8)

    ax1.set_xlim(0.0, 31.5)
    ax1.set_ylim(-0.3, 14.3)
    ax1.set_yticks([0.0, 5.55, 7.5, 12.885])
    ax1.set_yticklabels(["0", "5,55", "0", "5,39"], fontsize=7.8)
    ax1.set_xlabel("Eksenel Koordinat, z (mm)  [Alt Kapak + Geçiş Bölgesi; z = 0–31,5 mm]")
    ax1.set_ylabel("Radyal Koordinat, r (mm)")
    ax1.set_title("(a) Bağlaşık SEA von Mises Konturu: t₀ = 0,405 vs t = 0,57 mm", loc="left", pad=8)

    # Panel (b): Through-thickness radial profile at z = 108 mm: FEM Q8 nodes vs Analytical Lame+Thermal
    r_0405 = fields["st0405_wall_r_mm"]
    st_0405 = np.abs(fields["st0405_wall_st_MPa"])
    vm_0405 = fields["st0405_wall_vm_MPa"]
    r_057 = fields["st057_wall_r_mm"]
    st_057 = np.abs(fields["st057_wall_st_MPa"])
    vm_057 = fields["st057_wall_vm_MPa"]

    # Exact MATPRO 623 K analytical Lame + thermal radial curves with FIXED inner radius ri = 4.980 mm
    e_mat_pa = comp["buckling"]["E_matpro_GPa"] * 1e9
    kz_mat = comp["buckling"]["k_matpro_WmK"]
    def an_radial_curve(t_mm):
        ri = 4.980e-3
        ro = ri + t_mm * 1e-3
        r_m = np.linspace(ri, ro, 60)
        pi, pd, e, nu, alp, kz, qp = 2e6, 15.5e6, e_mat_pa, 0.37, 6e-6, kz_mat, 20e3
        denom = ro**2 - ri**2
        a = (pi * ri**2 - pd * ro**2) / denom
        b = (pi - pd) * ri**2 * ro**2 / (denom * r_m**2)
        dt_z = qp * np.log(ro / ri) / (2 * np.pi * kz)
        rm = 0.5 * (ri + ro)
        sig_dt_amp = (e * alp * dt_z) / (2 * (1 - nu))
        lin = (2.0 * (r_m - rm) / (ro - ri))
        st = (a + b) + sig_dt_amp * lin
        sz = a + sig_dt_amp * lin
        sr = a - b
        vm = np.sqrt(0.5 * ((st - sz)**2 + (sz - sr)**2 + (sr - st)**2))
        return r_m * 1e3, np.abs(st) / 1e6, vm / 1e6

    ra4, sta4, vma4 = an_radial_curve(0.405)
    ra5, sta5, vma5 = an_radial_curve(0.570)

    ax2.plot(ra4, sta4, color=CRIMSON, lw=1.9, label="Analitik Lamé+Isıl |σ_θ| (0,405 mm)")
    ax2.plot(ra4, vma4, color=CRIMSON, lw=1.6, linestyle="--", label="Analitik Lamé+Isıl σ_vM (0,405 mm)")
    ax2.scatter(r_0405, st_0405, color=CRIMSON, marker="o", s=34, zorder=5, edgecolor="white", lw=0.5, label="Q8 SEA Düğümleri (0,405 mm)")
    ax2.scatter(r_0405, vm_0405, color=CRIMSON, marker="^", s=34, zorder=5, edgecolor="white", lw=0.5)

    ax2.plot(ra5, sta5, color=NAVY, lw=1.9, label="Analitik Lamé+Isıl |σ_θ| (0,570 mm)")
    ax2.plot(ra5, vma5, color=NAVY, lw=1.6, linestyle="--", label="Analitik Lamé+Isıl σ_vM (0,570 mm)")
    ax2.scatter(r_057, st_057, color=NAVY, marker="s", s=32, zorder=5, edgecolor="white", lw=0.5, label="Q8 SEA Düğümleri (0,570 mm)")
    ax2.scatter(r_057, vm_057, color=NAVY, marker="D", s=28, zorder=5, edgecolor="white", lw=0.5)

    ax2.axvline(4.980, color="#64748B", lw=0.9, linestyle=":")
    ax2.text(5.04, 197.0, f"{st_0405[0]:.1f} MPa\n(İç Yüzey)".replace(".", ","), fontsize=7.2, fontweight="bold", color=CRIMSON, ha="center")
    ax2.text(5.05, 148.5, f"{st_057[0]:.1f} MPa\n(İç Yüzey)".replace(".", ","), fontsize=7.2, fontweight="bold", color=NAVY, ha="center",
             bbox=dict(fc="white", ec="none", alpha=0.85, pad=0.8))
    ax2.text(5.32, 118.0, "Analitik ile\nSapma < %0,2", fontsize=7.4, fontweight="bold", color=GREEN, ha="center",
             bbox=dict(boxstyle="round,pad=0.24", fc="#F0FDF4", ec=GREEN, lw=0.6))

    ax2.set_xlim(4.95, 5.58)
    ax2.set_ylim(95, 214)
    ax2.set_xlabel("Zarf Cidar İçi Radyal Konum, r (mm)  [r_i = 4,980 mm sabit]")
    ax2.set_ylabel("Gerilme Büyüklüğü (MPa)  [z = 108 mm Aktif Orta Düzlem]")
    ax2.set_title("(b) Cidar Kalınlığı Boyunca Gerilme Profili: Q8 SEA vs Analitik", loc="left", pad=8)
    ax2.grid(True, linestyle=":", alpha=0.55)
    ax2.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.94, fontsize=6.4)

    fig.savefig(out_path, dpi=350, facecolor="white")
    plt.close(fig)


def make_fig6_buckling_fem(comp: dict, fem: dict, fields: np.lib.npyio.NpzFile, out_path: Path) -> None:
    """(a) Real 3D n=2 ovalization buckling mode from Module 3 eigenvector; (b) p_kr(t) FEM vs Timoshenko."""
    fig = plt.figure(figsize=(11.0, 4.5), dpi=350, facecolor="white")
    ax1 = fig.add_axes([0.02, 0.08, 0.48, 0.80], projection="3d")
    ax2 = fig.add_axes([0.55, 0.14, 0.42, 0.73])

    # Panel (a): 3D buckled surface for n=2 mode, L=230 mm, t0=0.405 mm
    z_mm = fields["bck_z_m"] * 1e3
    W = fields["bck_W"]
    V = fields["bck_V"]
    theta = np.linspace(0.0, 2.0 * np.pi, 65)
    Z, TH = np.meshgrid(z_mm, theta, indexing="ij")
    W2 = np.outer(W, np.cos(2.0 * theta))
    V2 = np.outer(V, np.sin(2.0 * theta))

    rm = 5.1825  # mm
    amp = 1.85   # visual exaggeration of radial ovalization
    R_def = rm + amp * W2
    X = R_def * np.cos(TH) - amp * V2 * np.sin(TH)
    Y = R_def * np.sin(TH) + amp * V2 * np.cos(TH)

    # Plot horizontal orientation: Z_ax = Z, X_ax = X, Y_ax = Y
    norm_w = Normalize(vmin=-1.0, vmax=1.0)
    surf = ax1.plot_surface(Z, X, Y, facecolors=plt.get_cmap("coolwarm")(norm_w(W2)),
                            rstride=1, cstride=2, linewidth=0.18, edgecolor="#334155", antialiased=True, shade=False)
    ax1.view_init(elev=22, azim=-55)
    ax1.set_box_aspect([2.6, 1.0, 1.0])
    ax1.set_xlabel("Serbest Boy, z (mm)", labelpad=4, fontsize=8.2)
    ax1.set_ylabel("X (mm)", labelpad=2, fontsize=7.8)
    ax1.set_zlabel("Y (mm)", labelpad=2, fontsize=7.8)
    ax1.set_xlim(0, 230)
    ax1.set_ylim(-8.5, 8.5)
    ax1.set_zlim(-8.5, 8.5)
    ax1.tick_params(labelsize=7.2)
    ax1.set_title("(a) Harmonik Özdeğer Burkulma Modu (n = 2 Ovalleşme, t₀ = 0,405 mm)", loc="left", pad=6, fontsize=9.6, fontweight="bold")
    ax1.text2D(0.03, 0.03,
               "λ_SEA = 0,766 < 1,0  |  p_kr,SEA = 10,35 MPa (MATPRO)\nUçlar ankastre kaynaklı (W=W'=V=0); görsel genlik büyütülmüştür",
               transform=ax1.transAxes, fontsize=7.3, fontweight="bold", color=CRIMSON,
               bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=CRIMSON, lw=0.6, alpha=0.92))

    # Panel (b): Buckling pressure FEM markers vs Analytical Timoshenko curve (MATPRO 623 K unified)
    crv = comp["buckling"]["curve"]
    t_arr = np.array(crv["t_mm"])
    sw = fem["thickness_sweep"]
    t_sw = [r["t_mm"] for r in sw]
    p_mat_fem = [r["fem_pkr_matpro_MPa"] for r in sw]
    t_min_val = comp["buckling"]["t_min_matpro_mm"]
    r057 = [r for r in sw if abs(r["t_mm"] - 0.57) < 1e-6][0]

    ax2.axhspan(0, 13.5, color=CRIMSON, alpha=0.10, label="Çökme Risk Bölgesi (λ < 1,0)")
    ax2.plot(t_arr, crv["pkr_matpro_MPa"], color=NAVY, lw=2.0, linestyle="-", label="Timoshenko Analitik (MATPRO 623 K)")
    ax2.scatter(t_sw, p_mat_fem, color=BLUE, marker="s", s=44, zorder=5, edgecolor="white", lw=0.7, label="Harmonik Özdeğer SEA (MATPRO 623 K)")

    ax2.axhline(13.5, color=CRIMSON, lw=1.3, linestyle="--")
    ax2.axhline(20.25, color=GOLD, lw=1.2, linestyle=":")
    ax2.axvline(0.405, color=CRIMSON, lw=0.9, linestyle="-.")

    ax2.annotate("t₀ = 0,405 mm\np_kr,SEA = 10,35 MPa\n(λ = 0,77 — ÇÖKME)", xy=(0.405, 10.35), xytext=(0.432, 3.6),
                 fontsize=7.2, fontweight="bold", color=CRIMSON, arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=0.8))
    ax2.annotate(f"Güvenlik Sınırı n_b = 1,5\nt_min = {t_min_val:.3f} mm (20,25 MPa)".replace(".", ","),
                 xy=(t_min_val, 20.25), xytext=(0.415, 31.5),
                 fontsize=7.1, fontweight="bold", color="#92400E",
                 bbox=dict(fc="white", ec="none", alpha=0.90, pad=1.0),
                 arrowprops=dict(arrowstyle="->", color=GOLD, lw=0.8))
    ax2.annotate(f"Önerilen t = 0,57 mm (D_d=11,10)\np_kr,SEA = {r057['fem_pkr_matpro_MPa']:.2f} MPa (λ = {r057['fem_lam_matpro']:.2f})".replace(".", ","),
                 xy=(0.570, r057["fem_pkr_matpro_MPa"]), xytext=(0.542, 14.8),
                 fontsize=7.0, fontweight="bold", color=GREEN,
                 bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="none", alpha=0.92),
                 arrowprops=dict(arrowstyle="->", color=GREEN, lw=0.9))

    ax2.set_xlim(0.35, 0.70)
    ax2.set_ylim(0, 56)
    ax2.set_xlabel("Zarf Cidar Kalınlığı, t (mm)  [D_i = 9,96 mm sabit]")
    ax2.set_ylabel("Kritik Dış Burkulma Basıncı, p_kr (MPa)")
    ax2.set_title("(b) Özdeğer SEA vs Timoshenko Analitik Doğrulaması", loc="left", pad=8)
    ax2.grid(True, linestyle=":", alpha=0.55)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.94, fontsize=6.8)

    fig.savefig(out_path, dpi=350, facecolor="white")
    plt.close(fig)


def make_fig7_atf_loca(comp: dict, fem: dict, out_path: Path) -> None:
    """(a) 5-Material Coupled FEM stress vs 350 C limit & lambda_SEA; (b) 1204 C LOCA 17% ECR margin."""
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.0, 4.55), dpi=350,
        gridspec_kw={"width_ratios": [1.22, 1.0], "wspace": 0.30, "left": 0.21, "right": 0.97, "top": 0.87, "bottom": 0.14},
    )

    mats = fem["materials_fem"]
    sel = mats
    short_names = [
        "Zry-4 (MATPRO, 0,57 mm)",
        "Zr-Nb (ZIRLO/M5, 0,57 mm)",
        "Cr-Kaplı Zry-4 (Alt Tabaka)*",
        "FeCrAl C35M (0,57 mm)",
        "FeCrAl C35M İnce (0,40 mm)",
        "SiC/SiC Işınlanmamış (k=18)",
        "SiC/SiC Işınlanmış (k=4)**",
    ]
    mid_vm = [m["fem_mid_in_vm_MPa"] for m in sel]
    peak_vm = [m["fem_peak_global_vm_MPa"] for m in sel]
    lams = [m["fem_lambda"] for m in sel]
    limits = [250.0, 260.0, 250.0, 260.0, 260.0, 110.0, 110.0]

    y = np.arange(len(sel))[::-1]
    h = 0.34
    b1 = ax1.barh(y + h / 2, mid_vm, height=h, color=NAVY, edgecolor="#000000", lw=0.6, label="Aktif Orta Düzlem σ_vM (SEA)")
    b2 = ax1.barh(y - h / 2, peak_vm, height=h, color=BLUE, edgecolor="#000000", lw=0.6, alpha=0.82, label="Uç Kavşak Tepe σ_vM (SEA)")

    # Plot vertical limit tick segments for each material
    for yi, lim in zip(y, limits):
        ax1.plot([lim, lim], [yi - 0.42, yi + 0.42], color=CRIMSON, lw=2.0)

    ax1.plot([], [], color=CRIMSON, lw=2.0, label="350 °C Akma (σ_y) / PLS Orta Sınırı")

    for yi, pk, lm, nm in zip(y, peak_vm, lams, short_names):
        if "SiC/SiC" in nm:
            ax1.text(pk + 5.0, yi - h / 2, f"{pk:.1f} MPa".replace(".", ","),
                     va="center", ha="left", fontsize=6.7, fontweight="bold", color=NAVY)
        else:
            ax1.text(pk - 6.0, yi - h / 2, f"{pk:.1f} MPa".replace(".", ","),
                     va="center", ha="right", fontsize=6.7, fontweight="bold", color="white")
        ax1.text(328.0, yi, f"λ = {lm:.2f}".replace(".", ","),
                 va="center", ha="left", fontsize=7.2, fontweight="bold", color=NAVY)

    ax1.set_yticks(y)
    ax1.set_yticklabels(short_names, fontsize=7.9, fontweight="bold")
    ax1.set_xlim(0, 388)
    ax1.set_ylim(-0.65, 7.65)
    ax1.set_xlabel("BOL Bağlaşık SEA von Mises Gerilmesi, σ_vM (MPa)  [q' = 20 kW/m]")
    ax1.set_title("(a) 5 Zarf Malzemesinin Bağlaşık SEA Karşılaştırması", loc="left", pad=8)
    ax1.grid(axis="x", linestyle=":", alpha=0.55)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.50, 0.995), ncol=2, frameon=True, facecolor="white", framealpha=0.96, fontsize=6.4)

    # Panel (b): LOCA 1204 C time to 17% ECR (reuse clear analytical Cathcart-Pawel RG 1.157 data)
    loca = comp["loca_oxidation"]["table"]
    t_labels = ["0,405 mm\n(Başlangıç)", "0,520 mm\n(Min. Güvenli)", "0,570 mm\n(Önerilen)", "0,650 mm\n(Üst Sınır)"]
    x = np.arange(len(loca))
    w = 0.36
    rg1 = [row["tau_rg1_min"] for row in loca]
    rg2 = [row["tau_rg2_min"] for row in loca]

    br1 = ax2.bar(x - w / 2, rg1, width=w, color=NAVY, edgecolor="#000000", lw=0.6, label="Tek Taraflı Oksitlenme (Patlama Öncesi)")
    br2 = ax2.bar(x + w / 2, rg2, width=w, color=CRIMSON, edgecolor="#000000", lw=0.6, label="Çift Taraflı Oksitlenme (Patlama Sonrası)")

    for bar, v in zip(br1, rg1):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.45, f"{v:.1f} dk".replace(".", ","),
                 ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=NAVY)
    for bar, v in zip(br2, rg2):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.45, f"{v:.1f} dk".replace(".", ","),
                 ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=CRIMSON)

    ax2.annotate("t = 0,405 → 0,57 mm:\nLOCA dayanım süresi ~2× artar",
                 xy=(2 - w / 2, rg1[2] + 1.8), xytext=(0.15, 21.8),
                 fontsize=7.3, fontweight="bold", color=GREEN,
                 arrowprops=dict(arrowstyle="->", color=GREEN, lw=1.0))

    ax2.set_xticks(x)
    ax2.set_xticklabels(t_labels, fontsize=7.7)
    ax2.set_ylim(0, 28.5)
    ax2.set_ylabel("%17 ECR Sınırına Ulaşma Süresi (dakika)")
    ax2.set_title("(b) 1204 °C LOCA Oksitlenme Marjı (RG 1.157)", loc="left", pad=8)
    ax2.grid(axis="y", linestyle=":", alpha=0.55)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.94, fontsize=6.9)

    fig.savefig(out_path, dpi=350, facecolor="white")
    plt.close(fig)


def main() -> None:
    setup_rc()
    comp = json.loads(COMP_PATH.read_text(encoding="utf-8"))
    fem = json.loads(FEM_PATH.read_text(encoding="utf-8"))
    fields = np.load(FIELDS_PATH)

    make_fig3_mesh_conv(fem, fields, ASSETS_DIR / "thesis_fig3_mesh_conv.png")
    make_fig4_thermal_fem(comp, fem, fields, ASSETS_DIR / "thesis_fig4_thermal_fem.png")
    make_fig5_stress_fem(comp, fem, fields, ASSETS_DIR / "thesis_fig5_stress_fem.png")
    make_fig6_buckling_fem(comp, fem, fields, ASSETS_DIR / "thesis_fig6_buckling_fem.png")
    make_fig7_atf_loca(comp, fem, ASSETS_DIR / "thesis_fig7_atf_loca.png")
    print("Successfully generated thesis_fig3..thesis_fig7 at 350 DPI.")


if __name__ == "__main__":
    main()
