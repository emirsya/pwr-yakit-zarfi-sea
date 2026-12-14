"""Master analytical verification and data export for the TÜBİTAK 2209-A proposal."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq


PROJECT_ROOT = Path(__file__).resolve().parent.parent
BUILD_DIR = PROJECT_ROOT / "build"
BUILD_DIR.mkdir(parents=True, exist_ok=True)


def k_uo2_fink(temp_c: float) -> float:
    """Fink (2000) thermal conductivity (W/m·K) for 95% TD UO2."""
    theta = (temp_c + 273.15) / 1000.0
    phonon = 100.0 / (7.5408 + 17.692 * theta + 3.6142 * theta**2)
    electronic = (6400.0 / (theta**2.5)) * np.exp(-16.35 / theta)
    return float(phonon + electronic)


def compute_radial_temps_const_kp(
    qp: float,
    ro: float,
    ri: float,
    rb: float,
    t_coolant: float,
    h_coolant: float,
    kz: float,
    hb: float,
    kp: float,
) -> dict[str, float]:
    """Compute series thermal-resistance radial temperatures for constant kp."""
    t_zd = t_coolant + qp / (2.0 * np.pi * ro * h_coolant)
    t_zi = t_zd + qp * np.log(ro / ri) / (2.0 * np.pi * kz)
    t_ps = t_zi + qp / (2.0 * np.pi * rb * hb)
    t_0 = t_ps + qp / (4.0 * np.pi * kp)
    return {
        "T_s": t_coolant,
        "T_zd": t_zd,
        "T_zi": t_zi,
        "dT_z": t_zi - t_zd,
        "T_ps": t_ps,
        "T_0": t_0,
    }


def compute_t0_fink(
    qp: float,
    ro: float,
    ri: float,
    rb: float,
    t_coolant: float,
    h_coolant: float,
    kz: float,
    hb: float,
) -> dict[str, float]:
    """Solve exact Kirchhoff integral for UO2 centerline temperature using Fink (2000)."""
    t_zd = t_coolant + qp / (2.0 * np.pi * ro * h_coolant)
    t_zi = t_zd + qp * np.log(ro / ri) / (2.0 * np.pi * kz)
    t_ps = t_zi + qp / (2.0 * np.pi * rb * hb)
    target = qp / (4.0 * np.pi)
    t_0 = brentq(lambda t_val: quad(k_uo2_fink, t_ps, t_val)[0] - target, t_ps + 1e-6, 3200.0)
    return {
        "T_zd": float(t_zd),
        "T_zi": float(t_zi),
        "dT_z": float(t_zi - t_zd),
        "T_ps": float(t_ps),
        "T_0": float(t_0),
        "kp_ps": k_uo2_fink(t_ps),
        "kp_0": k_uo2_fink(t_0),
    }


def fink_radial_profile(
    r_vals: np.ndarray,
    rp: float,
    t_0: float,
    qp: float,
) -> np.ndarray:
    """Compute exact radial temperature profile inside UO2 pellet with Fink k_p(T)."""
    target_0 = quad(k_uo2_fink, 20.0, t_0)[0]
    temps = np.empty_like(r_vals)
    for idx, r in enumerate(r_vals):
        delta_k_int = (qp / (4.0 * np.pi)) * (r / rp) ** 2
        if delta_k_int == 0.0:
            temps[idx] = t_0
        else:
            temps[idx] = brentq(
                lambda tv: (target_0 - quad(k_uo2_fink, 20.0, tv)[0]) - delta_k_int,
                100.0,
                t_0,
            )
    return temps


def lame_closed_end_stresses(
    p_i: float, p_d: float, r_i: float, r_o: float, r: float
) -> dict[str, float]:
    """Exact Lamé closed-end cylinder stresses at radius r (Pa)."""
    denom = r_o**2 - r_i**2
    a = (p_i * r_i**2 - p_d * r_o**2) / denom
    b = ((p_i - p_d) * r_i**2 * r_o**2) / (denom * r**2)
    sigma_theta = a + b
    sigma_r = a - b
    sigma_z = a
    sigma_vm = np.sqrt(
        0.5
        * (
            (sigma_theta - sigma_z) ** 2
            + (sigma_z - sigma_r) ** 2
            + (sigma_r - sigma_theta) ** 2
        )
    )
    return {
        "sigma_theta": float(sigma_theta),
        "sigma_r": float(sigma_r),
        "sigma_z": float(sigma_z),
        "sigma_vm": float(sigma_vm),
    }


def thin_wall_stresses(
    p_i: float, p_d: float, r_m: float, t: float
) -> dict[str, float]:
    """Thin-wall closed-end cylinder stresses (Pa)."""
    dp = p_i - p_d
    sigma_theta = dp * r_m / t
    sigma_z = dp * r_m / (2.0 * t)
    sigma_r = -0.5 * (p_i + p_d)
    sigma_vm = np.sqrt(
        0.5
        * (
            (sigma_theta - sigma_z) ** 2
            + (sigma_z - sigma_r) ** 2
            + (sigma_r - sigma_theta) ** 2
        )
    )
    return {
        "sigma_theta": float(sigma_theta),
        "sigma_r": float(sigma_r),
        "sigma_z": float(sigma_z),
        "sigma_vm": float(sigma_vm),
    }


def compute_hot_gap_mm(
    qp: float,
    hb: float,
    ro: float,
    ri: float,
    rp: float,
    rb: float,
    t_coolant: float,
    h_coolant: float,
    kz: float,
    p_i: float,
    p_d: float,
    e_clad: float,
    nu_clad: float,
    alpha_p: float = 10.0e-6,
    alpha_z: float = 6.0e-6,
    t_ref: float = 20.0,
) -> dict[str, float]:
    """Compute hot radial gap (mm) using Fink pellet profile + thermal/elastic clad displacement."""
    fink_res = compute_t0_fink(qp, ro, ri, rb, t_coolant, h_coolant, kz, hb)
    t_ps = fink_res["T_ps"]
    t_0 = fink_res["T_0"]
    # Volume-averaged pellet temperature: (2/rp^2) * int_0^rp T(r) r dr
    r_grid = np.linspace(0.0, rp, 41)
    t_grid = fink_radial_profile(r_grid, rp, t_0, qp)
    t_p_avg = float(2.0 / (rp**2) * np.trapezoid(t_grid * r_grid, r_grid))
    t_z_avg = 0.5 * (fink_res["T_zd"] + fink_res["T_zi"])

    dr_p_th = alpha_p * (t_p_avg - t_ref) * rp
    dr_z_th = alpha_z * (t_z_avg - t_ref) * ri

    t = ro - ri
    rm = 0.5 * (ro + ri)
    tw = thin_wall_stresses(p_i, p_d, rm, t)
    dr_z_el = (ri / e_clad) * (tw["sigma_theta"] - nu_clad * (tw["sigma_r"] + tw["sigma_z"]))

    cold_gap = ri - rp
    hot_gap = cold_gap + dr_z_th + dr_z_el - dr_p_th
    return {
        "T_p_avg_C": t_p_avg,
        "T_z_avg_C": t_z_avg,
        "T_ps_C": t_ps,
        "T_0_C": t_0,
        "dr_p_th_mm": float(dr_p_th * 1e3),
        "dr_z_th_mm": float(dr_z_th * 1e3),
        "dr_z_el_mm": float(dr_z_el * 1e3),
        "hot_gap_mm": float(hot_gap * 1e3),
    }


def main() -> None:
    for sub in ["scripts", "assets", "build", "build/preview_pages"]:
        (PROJECT_ROOT / sub).mkdir(parents=True, exist_ok=True)

    # Core geometric constants
    length_mm = 250.0
    end_cap_mm = 10.0
    clear_length_mm = length_mm - 2.0 * end_cap_mm  # 230 mm
    d_o = 10.77e-3
    r_o = d_o / 2.0
    t_0 = 0.405e-3
    r_i = r_o - t_0
    d_i = 2.0 * r_i
    r_m = 0.5 * (r_o + r_i)
    d_p = 9.81e-3
    r_p = d_p / 2.0
    l_p = 9.8e-3
    n_pellets = 20
    active_length_mm = n_pellets * l_p * 1e3  # 196 mm
    plenum_length_mm = clear_length_mm - active_length_mm  # 34 mm
    cold_gap = r_i - r_p  # 0.075 mm
    r_b = 0.5 * (r_p + r_i)

    assert abs(cold_gap * 1e3 - 0.075) < 1e-6
    assert abs(d_i * 1e3 - 9.96) < 1e-6

    geometry = {
        "length_mm": length_mm,
        "end_cap_mm": end_cap_mm,
        "clear_length_mm": clear_length_mm,
        "D_o_mm": d_o * 1e3,
        "D_i_mm": d_i * 1e3,
        "t_0_mm": t_0 * 1e3,
        "r_m_over_t0": r_m / t_0,
        "L_over_D_o": length_mm / (d_o * 1e3),
        "L_clear_over_D_o": clear_length_mm / (d_o * 1e3),
        "D_p_mm": d_p * 1e3,
        "L_p_mm": l_p * 1e3,
        "n_pellets": n_pellets,
        "active_length_mm": active_length_mm,
        "plenum_length_mm": plenum_length_mm,
        "cold_gap_mm": cold_gap * 1e3,
        "L_kr_0405_mm": 1.11 * (d_o * 1e3) * np.sqrt((d_o * 1e3) / 0.405),
    }

    # Similarity table (fixed D_i = 9.96 mm, D_d = D_i + 2*t for project configurations)
    similarity_cases = [
        ("Proje Başlangıç (t = 0,405 mm)", 9.96 + 2.0 * 0.405, 0.405),
        ("Proje Minimum Güvenli (t = 0,52 mm)", 9.96 + 2.0 * 0.520, 0.520),
        ("Proje Önerilen (t = 0,57 mm)", 9.96 + 2.0 * 0.570, 0.570),
        ("Proje Üst Sınır (t = 0,65 mm)", 9.96 + 2.0 * 0.650, 0.650),
        ("Ticari PWR (17×17 Westinghouse)", 9.50, 0.570),
        ("Ticari PWR (15×15 Westinghouse)", 10.72, 0.617),
        ("Akkuyu NGS (VVER-1200, E110)", 9.10, 0.690),
    ]
    similarity = []
    for label, d_mm, t_mm in similarity_cases:
        rm_mm = (d_mm - t_mm) / 2.0
        similarity.append(
            {
                "label": label,
                "D_o_mm": round(d_mm, 2),
                "t_mm": t_mm,
                "r_m_over_t": round(rm_mm / t_mm, 2),
                "D_o_over_t": round(d_mm / t_mm, 2),
            }
        )

    # Unified MATPRO 623 K (350 C) properties for Zircaloy-4 thermal & structural baseline
    qp_nom = 20e3
    t_coolant = 310.0
    h_coolant = 30e3
    kz_matpro = 16.75
    hb_nom = 5000.0
    kp_const = 3.0
    e_matpro = (108.8 - 0.05475 * 623.15) * 1e9  # 74.6825 GPa at 350 C
    nu_zry = 0.37
    alpha_zry = 6.0e-6

    q_vol = qp_nom / (np.pi * r_p**2)
    q_pellet = qp_nom * l_p
    q_total = q_pellet * n_pellets
    q_flux_d = qp_nom / (2.0 * np.pi * r_o)

    const_20 = compute_radial_temps_const_kp(
        qp_nom, r_o, r_i, r_b, t_coolant, h_coolant, kz_matpro, hb_nom, kp_const
    )
    fink_20_5000 = compute_t0_fink(
        qp_nom, r_o, r_i, r_b, t_coolant, h_coolant, kz_matpro, 5000.0
    )
    fink_20_3600 = compute_t0_fink(
        qp_nom, r_o, r_i, r_b, t_coolant, h_coolant, kz_matpro, 3600.0
    )
    fink_40_5000 = compute_t0_fink(
        40e3, r_o, r_i, r_b, t_coolant, h_coolant, kz_matpro, 5000.0
    )
    const_40_5000 = compute_radial_temps_const_kp(
        40e3, r_o, r_i, r_b, t_coolant, h_coolant, kz_matpro, 5000.0, kp_const
    )
    fink_40_3600 = compute_t0_fink(
        40e3, r_o, r_i, r_b, t_coolant, h_coolant, kz_matpro, 3600.0
    )

    # Exact crossover points
    def crossover_qp(hb_val: float) -> float:
        return float(
            brentq(
                lambda q: compute_t0_fink(
                    q, r_o, r_i, r_b, t_coolant, h_coolant, kz_matpro, hb_val
                )["T_0"]
                - compute_radial_temps_const_kp(
                    q, r_o, r_i, r_b, t_coolant, h_coolant, kz_matpro, hb_val, kp_const
                )["T_0"],
                10e3,
                40e3,
            )
        )

    q_cross_5000 = crossover_qp(5000.0)
    q_cross_3600 = crossover_qp(3600.0)

    # Radial profile at 20 kW/m for plotting
    r_pellet_mm = np.linspace(0.0, r_p * 1e3, 60)
    t_pellet_const = const_20["T_0"] - (q_vol * (r_pellet_mm * 1e-3) ** 2) / (4.0 * kp_const)
    t_pellet_fink_5000 = fink_radial_profile(r_pellet_mm * 1e-3, r_p, fink_20_5000["T_0"], qp_nom)
    t_pellet_fink_3600 = fink_radial_profile(r_pellet_mm * 1e-3, r_p, fink_20_3600["T_0"], qp_nom)

    # Sweep q' from 10 to 40 kW/m
    qp_sweep_kwm = np.linspace(10.0, 40.0, 31)
    sweep_const_5000 = []
    sweep_fink_5000 = []
    sweep_fink_3600 = []
    sweep_gap_5000 = []
    sweep_gap_3600 = []

    for qk in qp_sweep_kwm:
        q_val = float(qk) * 1e3
        sweep_const_5000.append(
            compute_radial_temps_const_kp(
                q_val, r_o, r_i, r_b, t_coolant, h_coolant, kz_matpro, 5000.0, kp_const
            )["T_0"]
        )
        g5000 = compute_hot_gap_mm(
            q_val, 5000.0, r_o, r_i, r_p, r_b, t_coolant, h_coolant, kz_matpro, 2e6, 15.5e6, e_matpro, nu_zry
        )
        g3600 = compute_hot_gap_mm(
            q_val, 3600.0, r_o, r_i, r_p, r_b, t_coolant, h_coolant, kz_matpro, 2e6, 15.5e6, e_matpro, nu_zry
        )
        sweep_fink_5000.append(g5000["T_0_C"])
        sweep_fink_3600.append(g3600["T_0_C"])
        sweep_gap_5000.append(g5000["hot_gap_mm"])
        sweep_gap_3600.append(g3600["hot_gap_mm"])

    gap_close_5000 = float(
        brentq(
            lambda q: compute_hot_gap_mm(
                q, 5000.0, r_o, r_i, r_p, r_b, t_coolant, h_coolant, kz_matpro, 2e6, 15.5e6, e_matpro, nu_zry
            )["hot_gap_mm"],
            35e3,
            60e3,
        )
    )
    gap_close_3600 = float(
        brentq(
            lambda q: compute_hot_gap_mm(
                q, 3600.0, r_o, r_i, r_p, r_b, t_coolant, h_coolant, kz_matpro, 2e6, 15.5e6, e_matpro, nu_zry
            )["hot_gap_mm"],
            35e3,
            60e3,
        )
    )

    # Stress superposition at t0 = 0.405 mm (Unified MATPRO 623 K)
    dt_z = fink_20_5000["dT_z"]
    sig_th_dt = -(e_matpro * alpha_zry * dt_z) / (2.0 * (1.0 - nu_zry))  # inner surface compression (Pa)

    load_cases_pa = [
        ("BOL (Ömür Başı)", 2.0e6, 15.5e6, True),
        ("EOL (Ömür Sonu)", 10.0e6, 15.5e6, True),
        ("LOCA (700–800 °C)", 8.0e6, 0.3e6, False),
    ]
    stress_comparison = []
    for name, pi, pd, include_th in load_cases_pa:
        tw = thin_wall_stresses(pi, pd, r_m, t_0)
        lm = lame_closed_end_stresses(pi, pd, r_i, r_o, r_i)
        if include_th:
            st_tot = lm["sigma_theta"] + sig_th_dt
            sz_tot = lm["sigma_z"] + sig_th_dt
            sr_tot = lm["sigma_r"]
            vm_tot = float(
                np.sqrt(
                    0.5
                    * (
                        (st_tot - sz_tot) ** 2
                        + (sz_tot - sr_tot) ** 2
                        + (sr_tot - st_tot) ** 2
                    )
                )
            )
        else:
            st_tot = lm["sigma_theta"]
            sz_tot = lm["sigma_z"]
            sr_tot = lm["sigma_r"]
            vm_tot = lm["sigma_vm"]
        stress_comparison.append(
            {
                "case": name,
                "p_i_MPa": pi / 1e6,
                "p_d_MPa": pd / 1e6,
                "thin_sigma_theta_MPa": tw["sigma_theta"] / 1e6,
                "thin_sigma_vm_MPa": tw["sigma_vm"] / 1e6,
                "lame_in_sigma_theta_MPa": lm["sigma_theta"] / 1e6,
                "lame_in_sigma_z_MPa": lm["sigma_z"] / 1e6,
                "lame_in_sigma_vm_MPa": lm["sigma_vm"] / 1e6,
                "coupled_in_sigma_theta_MPa": st_tot / 1e6,
                "coupled_in_sigma_vm_MPa": vm_tot / 1e6,
            }
        )

    # 15 MPa closed-end internal pressure benchmark using MATPRO 293.15 K (20 C): E = 1.088e11 - 5.475e7 * T[K]
    e_rt = 1.088e11 - 5.475e7 * 293.15  # 92.7500375 GPa
    lm_pdf1 = lame_closed_end_stresses(15.0e6, 0.0, r_i, r_o, r_i)
    dr_i_pdf1 = (r_i / e_rt) * (lm_pdf1["sigma_theta"] - nu_zry * (lm_pdf1["sigma_r"] + lm_pdf1["sigma_z"]))
    eps_z_pdf1 = lm_pdf1["sigma_z"] * (1.0 - 2.0 * nu_zry) / e_rt
    dz_pdf1 = eps_z_pdf1 * (length_mm * 1e-3)
    sigma_cantilever_root = (4.0 * e_rt * r_o * 0.6124e-3) / ((length_mm * 1e-3) ** 2)

    pdf1_verification = {
        "e_rt_GPa": round(e_rt / 1e9, 2),
        "lame_in_sigma_theta_MPa": lm_pdf1["sigma_theta"] / 1e6,
        "lame_in_sigma_z_MPa": lm_pdf1["sigma_z"] / 1e6,
        "lame_in_sigma_vm_MPa": lm_pdf1["sigma_vm"] / 1e6,
        "dr_i_mm": dr_i_pdf1 * 1e3,
        "dz_mm": dz_pdf1 * 1e3,
        "cantilever_root_stress_MPa": sigma_cantilever_root / 1e6,
    }
    assert abs(pdf1_verification["dz_mm"] - 0.06211) < 0.001

    # Buckling table + curve (FIXED INNER RADIUS r_i = 4.980 mm; r_o(t) = r_i + t, D_o(t) = 9.96 + 2t)
    t_points_mm = [0.405, 0.450, 0.520, 0.570, 0.650]
    buckling_table = []
    for t_mm in t_points_mm:
        t_m = t_mm * 1e-3
        ro_m = r_i + t_m
        rm_m = 0.5 * (r_i + ro_m)
        pkr_mat = (e_matpro / (4.0 * (1.0 - nu_zry**2))) * (t_m / rm_m) ** 3 / 1e6
        tw_bol = thin_wall_stresses(2.0e6, 15.5e6, rm_m, t_m)
        lm_bol = lame_closed_end_stresses(2.0e6, 15.5e6, r_i, ro_m, r_i)
        dt_z_t = qp_nom * np.log(ro_m / r_i) / (2.0 * np.pi * kz_matpro)
        sig_th_t = -(e_matpro * alpha_zry * dt_z_t) / (2.0 * (1.0 - nu_zry))
        buckling_table.append(
            {
                "t_mm": t_mm,
                "D_o_mm": round(2.0 * ro_m * 1e3, 2),
                "pkr_matpro_MPa": pkr_mat,
                "lam_matpro": pkr_mat / 13.5,
                "bol_thin_sigma_theta_MPa": abs(tw_bol["sigma_theta"]) / 1e6,
                "bol_lame_in_sigma_theta_MPa": abs(lm_bol["sigma_theta"]) / 1e6,
                "bol_coupled_in_sigma_theta_MPa": abs(lm_bol["sigma_theta"] + sig_th_t) / 1e6,
            }
        )

    def calc_tmin(e_val: float, nu_val: float, nb: float = 1.5, pnet: float = 13.5e6) -> float:
        tm = 0.45e-3
        for _ in range(25):
            rm_it = r_i + tm / 2.0
            tm = rm_it * (4.0 * (1.0 - nu_val**2) * nb * pnet / e_val) ** (1.0 / 3.0)
        return float(tm * 1e3)

    t_min_matpro = calc_tmin(e_matpro, nu_zry)

    t_curve_mm = np.linspace(0.35, 0.70, 71)
    buckling_curve = {
        "t_mm": [float(x) for x in t_curve_mm],
        "pkr_matpro_MPa": [],
        "bol_thin_MPa": [],
        "bol_lame_MPa": [],
        "bol_coupled_MPa": [],
    }
    for t_mm in t_curve_mm:
        t_m = float(t_mm) * 1e-3
        ro_m = r_i + t_m
        rm_m = 0.5 * (r_i + ro_m)
        buckling_curve["pkr_matpro_MPa"].append(
            float((e_matpro / (4.0 * (1.0 - nu_zry**2))) * (t_m / rm_m) ** 3 / 1e6)
        )
        tw_b = thin_wall_stresses(2.0e6, 15.5e6, rm_m, t_m)
        lm_b = lame_closed_end_stresses(2.0e6, 15.5e6, r_i, ro_m, r_i)
        dt_z_b = qp_nom * np.log(ro_m / r_i) / (2.0 * np.pi * kz_matpro)
        sig_th_b = -(e_matpro * alpha_zry * dt_z_b) / (2.0 * (1.0 - nu_zry))
        buckling_curve["bol_thin_MPa"].append(abs(tw_b["sigma_theta"]) / 1e6)
        buckling_curve["bol_lame_MPa"].append(abs(lm_b["sigma_theta"]) / 1e6)
        buckling_curve["bol_coupled_MPa"].append(abs(lm_b["sigma_theta"] + sig_th_b) / 1e6)

    # 5-material comparison at 350 C (623 K) — UNIFIED, 7 rows, FIXED r_i = 4.980 mm
    materials_spec = [
        ("Zircaloy-4 (MATPRO, 623 K)", e_matpro / 1e9, 0.370, 6.0e-6, 16.75, 0.570, "200–300 MPa (σ_y)"),
        ("Zr-Nb Alaşımı (ZIRLO/M5 tipi)", 76.0, 0.370, 6.0e-6, 16.50, 0.570, "200–310 MPa (σ_y)"),
        ("Cr-Kaplı Zry-4 (15 µm Cr eşd.)", 79.6, 0.366, 6.0e-6, 17.10, 0.570, "200–300 MPa (σ_y)"),
        ("FeCrAl (C35M, standart cidar)", 178.8, 0.286, 12.0e-6, 15.00, 0.570, "~260 MPa (σ_y)"),
        ("FeCrAl (C35M, ince cidar)", 178.8, 0.286, 12.0e-6, 15.00, 0.400, "~260 MPa (σ_y)"),
        ("SiC/SiC (ışınlanmamış)", 230.0, 0.170, 4.5e-6, 18.00, 0.570, "70–150 MPa (PLS)"),
        ("SiC/SiC (ışınlanmış)", 230.0, 0.170, 4.5e-6, 4.00, 0.570, "70–150 MPa (PLS)"),
    ]
    materials_comparison = []
    for label, e_gpa, nu_v, alpha_v, kz_v, t_mm, limit_str in materials_spec:
        e_pa = e_gpa * 1e9
        t_m = t_mm * 1e-3
        ro_m = r_i + t_m
        rm_m = 0.5 * (r_i + ro_m)
        m_t = (e_pa * alpha_v) / (kz_v * (1.0 - nu_v)) / 1e3  # kPa·m/W
        m_b = e_pa / (1.0 - nu_v**2) / 1e9  # GPa
        dt_z_m = qp_nom * np.log(ro_m / r_i) / (2.0 * np.pi * kz_v)
        sig_dt_m = (e_pa * alpha_v * dt_z_m) / (2.0 * (1.0 - nu_v)) / 1e6
        pkr_m = (e_pa / (4.0 * (1.0 - nu_v**2))) * (t_m / rm_m) ** 3 / 1e6
        lam_m = pkr_m / 13.5
        t_min_m = calc_tmin(e_pa, nu_v)
        materials_comparison.append(
            {
                "label": label,
                "D_o_mm": round(2.0 * ro_m * 1e3, 2),
                "E_GPa": round(e_gpa, 2),
                "nu": nu_v,
                "alpha_1e6": round(alpha_v * 1e6, 2),
                "k_WmK": kz_v,
                "t_mm": t_mm,
                "M_T_kPamW": round(m_t, 1),
                "M_b_GPa": round(m_b, 1),
                "dT_z_C": round(dt_z_m, 1),
                "sig_dT_MPa": round(sig_dt_m, 1),
                "pkr_MPa": round(pkr_m, 2),
                "lambda": round(lam_m, 2),
                "t_min_mm": round(t_min_m, 3),
                "limit_350C": limit_str,
            }
        )

    # LOCA Cathcart-Pawel & NRC RG 1.157 at 1204 C (1477.15 K)
    r_cal = 1.987
    t_loca_k = 1204.0 + 273.15
    kp_ox = 0.02252 * np.exp(-35890.0 / (r_cal * t_loca_k))
    kp_wg = 0.3622 * np.exp(-39940.0 / (r_cal * t_loca_k))
    loca_table = []
    for t_mm in [0.405, 0.520, 0.570, 0.650]:
        t_cm = t_mm / 10.0
        tau_ox1_s = ((0.17 * 1.56 * t_cm) ** 2) / kp_ox
        tau_rg1_s = ((0.17 * t_cm / 0.4346) ** 2) / kp_wg
        tau_rg2_s = tau_rg1_s / 4.0
        ecr_300_1s = 0.4346 * np.sqrt(kp_wg * 300.0) / t_cm * 100.0
        ecr_300_2s = 2.0 * ecr_300_1s
        loca_table.append(
            {
                "t_mm": t_mm,
                "tau_ox1_s": round(tau_ox1_s, 0),
                "tau_rg1_s": round(tau_rg1_s, 0),
                "tau_rg1_min": round(tau_rg1_s / 60.0, 1),
                "tau_rg2_s": round(tau_rg2_s, 0),
                "tau_rg2_min": round(tau_rg2_s / 60.0, 1),
                "ecr_300s_1s_pct": round(ecr_300_1s, 1),
                "ecr_300s_2s_pct": round(ecr_300_2s, 1),
            }
        )

    payload = {
        "geometry": geometry,
        "similarity": similarity,
        "thermal_20kwm": {
            "q_vol_Wm3": q_vol,
            "Q_pellet_W": q_pellet,
            "Q_total_kW": q_total / 1e3,
            "q_flux_d_MWm2": q_flux_d / 1e6,
            "const_kp3_hb5000": const_20,
            "fink_hb5000": fink_20_5000,
            "fink_hb3600": fink_20_3600,
            "fink_40_hb5000": fink_40_5000,
            "const_40_hb5000": const_40_5000,
            "fink_40_hb3600": fink_40_3600,
            "q_cross_5000_kWm": q_cross_5000 / 1e3,
            "q_cross_3600_kWm": q_cross_3600 / 1e3,
            "gap_close_5000_kWm": gap_close_5000 / 1e3,
            "gap_close_3600_kWm": gap_close_3600 / 1e3,
            "radial_profile": {
                "r_pellet_mm": [float(x) for x in r_pellet_mm],
                "T_const_5000": [float(x) for x in t_pellet_const],
                "T_fink_5000": [float(x) for x in t_pellet_fink_5000],
                "T_fink_3600": [float(x) for x in t_pellet_fink_3600],
            },
            "qp_sweep": {
                "qp_kWm": [float(x) for x in qp_sweep_kwm],
                "T0_const_5000": sweep_const_5000,
                "T0_fink_5000": sweep_fink_5000,
                "T0_fink_3600": sweep_fink_3600,
                "hot_gap_5000_mm": sweep_gap_5000,
                "hot_gap_3600_mm": sweep_gap_3600,
            },
        },
        "stress_comparison": stress_comparison,
        "sig_th_dT_MPa": sig_th_dt / 1e6,
        "pdf1_verification": pdf1_verification,
        "buckling": {
            "E_matpro_GPa": e_matpro / 1e9,
            "k_matpro_WmK": kz_matpro,
            "t_min_matpro_mm": t_min_matpro,
            "table": buckling_table,
            "curve": buckling_curve,
        },
        "materials_comparison": materials_comparison,
        "loca_oxidation": {
            "T_C": 1204.0,
            "Kp_ox_cm2_s": kp_ox,
            "Kp_wg_g2_cm4_s": kp_wg,
            "table": loca_table,
        },
    }

    out_path = BUILD_DIR / "computed_data.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote verified data to {out_path}")
    print(f"Crossover hb=5000: {q_cross_5000/1e3:.2f} kW/m | hb=3600: {q_cross_3600/1e3:.2f} kW/m")
    print(f"Gap close hb=5000: {gap_close_5000/1e3:.2f} kW/m | hb=3600: {gap_close_3600/1e3:.2f} kW/m")
    print(f"t_min(MATPRO, fixed D_i=9.96mm) = {t_min_matpro:.3f} mm")


if __name__ == "__main__":
    main()
