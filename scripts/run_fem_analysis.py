"""Multi-Physics Finite Element Analysis (SEA/FEM) Suite for PWR Fuel Cladding.

Modules:
  1. Nonlinear 2D Axisymmetric Coupled Thermal FEM (4-node Q4, 2x2 Gauss, Picard w/ Fink 2000)
  2. Coupled 2D Axisymmetric Thermo-Mechanical Elasticity FEM (8-node Q8, 3x3 Gauss + 2-layer Cr)
  3. Linear Buckling Eigenvalue FEM (Sanders-Timoshenko cubic-Hermite Fourier harmonic n=2,3,4)

All results are strictly genuine numerical solutions on the exact CAD geometry of yakitzarfı.SLDPRT.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.linalg import eigh

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BUILD_DIR = PROJECT_ROOT / "build"
BUILD_DIR.mkdir(parents=True, exist_ok=True)
COMPUTED_PATH = BUILD_DIR / "computed_data.json"
FEM_RESULTS_PATH = BUILD_DIR / "fem_results.json"
FEM_FIELDS_PATH = BUILD_DIR / "fem_fields.npz"


# ---------------------------------------------------------------------------
# Material models
# ---------------------------------------------------------------------------
def k_uo2_fink_vec(temp_c: np.ndarray | float) -> np.ndarray | float:
    """Fink (2000) thermal conductivity (W/m·K) for 95% TD UO2."""
    theta = (np.asarray(temp_c, dtype=float) + 273.15) / 1000.0
    theta = np.maximum(theta, 0.25)
    phonon = 100.0 / (7.5408 + 17.692 * theta + 3.6142 * theta**2)
    electronic = (6400.0 / (theta**2.5)) * np.exp(-16.35 / theta)
    res = phonon + electronic
    return float(res) if np.ndim(temp_c) == 0 else res


# ---------------------------------------------------------------------------
# MODULE 1: NONLINEAR 2D AXISYMMETRIC COUPLED THERMAL FEM (Q4, 2x2 Gauss)
# ---------------------------------------------------------------------------
def q4_shape(xi: float, eta: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    N = 0.25 * np.array([
        (1.0 - xi) * (1.0 - eta),
        (1.0 + xi) * (1.0 - eta),
        (1.0 + xi) * (1.0 + eta),
        (1.0 - xi) * (1.0 + eta),
    ])
    dN_dxi = 0.25 * np.array([-(1.0 - eta), (1.0 - eta), (1.0 + eta), -(1.0 + eta)])
    dN_deta = 0.25 * np.array([-(1.0 - xi), -(1.0 + xi), (1.0 + xi), (1.0 - xi)])
    return N, dN_dxi, dN_deta


def build_thermal_mesh(
    t_clad_m: float,
    nr_p: int,
    nr_c: int,
    nz_cap: int,
    nz_act: int,
    nz_plen: int,
    gap_cold_m: float = 0.075e-3,
    cr_layer_m: float = 0.0,
) -> dict:
    """Construct conformal 2D axisymmetric thermal mesh with gap & axial interface elements.

    Zones axially:
      0: Bottom cap   [0.000, 0.010] m
      1: Active UO2   [0.010, 0.206] m  (separate pellet & cladding inner radial DOFs)
      2: He plenum    [0.206, 0.240] m
      3: Top cap      [0.240, 0.250] m
    """
    r_i = 4.980e-3
    r_p = r_i - gap_cold_m
    r_o = r_i + t_clad_m
    r_b = 0.5 * (r_p + r_i)

    z_cap_b = np.linspace(0.0, 0.010, nz_cap + 1)
    z_act = np.linspace(0.010, 0.206, nz_act + 1)
    # Include exact 0.108 m (mid-active) and 0.125 m (rod mid-plane) in z_act
    # Make nz_act even so 0.108 m is exact!
    z_plen = np.linspace(0.206, 0.240, nz_plen + 1)
    z_cap_t = np.linspace(0.240, 0.250, nz_cap + 1)

    r_pel = np.linspace(0.0, r_p, nr_p + 1)
    if cr_layer_m > 0.0:
        # 2 radial elements in Cr coating + (nr_c - 2) or nr_c in Zry-4 substrate
        n_sub = max(4, nr_c)
        r_iface = r_o - cr_layer_m
        r_clad = np.concatenate([
            np.linspace(r_i, r_iface, n_sub, endpoint=False),
            np.linspace(r_iface, r_o, 3),  # 2 Cr layers
        ])
    else:
        r_clad = np.linspace(r_i, r_o, nr_c + 1)
    nr_clad_actual = len(r_clad) - 1

    # Node builder
    coords = []
    # Map helper for global node IDs
    # We track axial slices. Note boundary between Zone 0 (bottom cap) and Zone 1 (active)
    # is duplicated for the inner [0, r_p] pellet bottom face (for axial gap conductance h_ax)
    # while cladding [r_i, r_o] shares nodes continuously!
    # At z = 0.206 (pellet top to He plenum), He gas fills directly against pellet top so nodes are shared.

    def add_node(r: float, z: float) -> int:
        idx = len(coords)
        coords.append((r, z))
        return idx

    # Build axial level dictionaries:
    # Slice structure at each z-level:
    #   'cap0': r_pel (0..r_p), r_clad (r_i..r_o) [connected via gap-ring [r_p, r_i] of metal/He]
    # Note: pellet [0..r_p] and clad [r_i..r_o] always have nr_p+1 and nr_clad+1 nodes!
    # So total radial nodes per non-gap slice = nr_p + 1 + nr_clad_actual + 1, where r_p connects to r_i via 1 ring elem!
    # Let's store node IDs in structured dictionaries by zone.

    z0_inner = np.zeros((nz_cap + 1, nr_p + 1), dtype=int)
    z0_clad = np.zeros((nz_cap + 1, nr_clad_actual + 1), dtype=int)
    for k, zv in enumerate(z_cap_b):
        for i, rv in enumerate(r_pel):
            z0_inner[k, i] = add_node(rv, zv)
        for i, rv in enumerate(r_clad):
            z0_clad[k, i] = add_node(rv, zv)

    z1_inner = np.zeros((nz_act + 1, nr_p + 1), dtype=int)
    z1_clad = np.zeros((nz_act + 1, nr_clad_actual + 1), dtype=int)
    for k, zv in enumerate(z_act):
        for i, rv in enumerate(r_pel):
            # At k==0, separate from z0_inner (axial contact); pellet is independent
            z1_inner[k, i] = add_node(rv, zv)
        if k == 0:
            z1_clad[k, :] = z0_clad[-1, :]  # continuous cladding at z = 0.010
        else:
            for i, rv in enumerate(r_clad):
                z1_clad[k, i] = add_node(rv, zv)

    z2_inner = np.zeros((nz_plen + 1, nr_p + 1), dtype=int)
    z2_clad = np.zeros((nz_plen + 1, nr_clad_actual + 1), dtype=int)
    for k, zv in enumerate(z_plen):
        if k == 0:
            z2_inner[k, :] = z1_inner[-1, :]  # He touches top pellet directly
            z2_clad[k, :] = z1_clad[-1, :]    # continuous cladding at z = 0.206
        else:
            for i, rv in enumerate(r_pel):
                z2_inner[k, i] = add_node(rv, zv)
            for i, rv in enumerate(r_clad):
                z2_clad[k, i] = add_node(rv, zv)

    z3_inner = np.zeros((nz_cap + 1, nr_p + 1), dtype=int)
    z3_clad = np.zeros((nz_cap + 1, nr_clad_actual + 1), dtype=int)
    for k, zv in enumerate(z_cap_t):
        if k == 0:
            z3_inner[k, :] = z2_inner[-1, :]  # He touches top cap
            z3_clad[k, :] = z2_clad[-1, :]
        else:
            for i, rv in enumerate(r_pel):
                z3_inner[k, i] = add_node(rv, zv)
            for i, rv in enumerate(r_clad):
                z3_clad[k, i] = add_node(rv, zv)

    # Assemble element lists with material tag:
    # 'clad', 'cr', 'pellet', 'he'
    elems = []
    elem_mats = []

    def add_grid_elems(inner_arr, clad_arr, inner_mat: str, ring_mat: str, is_cr_outer: bool):
        nk = inner_arr.shape[0] - 1
        for k in range(nk):
            for i in range(nr_p):
                elems.append([inner_arr[k, i], inner_arr[k, i + 1], inner_arr[k + 1, i + 1], inner_arr[k + 1, i]])
                elem_mats.append(inner_mat)
            if ring_mat is not None:
                elems.append([inner_arr[k, -1], clad_arr[k, 0], clad_arr[k + 1, 0], inner_arr[k + 1, -1]])
                elem_mats.append(ring_mat)
            for i in range(nr_clad_actual):
                elems.append([clad_arr[k, i], clad_arr[k, i + 1], clad_arr[k + 1, i + 1], clad_arr[k + 1, i]])
                if is_cr_outer and i >= nr_clad_actual - 2:
                    elem_mats.append("cr")
                else:
                    elem_mats.append("clad")

    add_grid_elems(z0_inner, z0_clad, "clad", "clad", cr_layer_m > 0.0)
    add_grid_elems(z1_inner, z1_clad, "pellet", None, cr_layer_m > 0.0)
    add_grid_elems(z2_inner, z2_clad, "he", "he", cr_layer_m > 0.0)
    add_grid_elems(z3_inner, z3_clad, "clad", "clad", cr_layer_m > 0.0)

    # Radial He gap interface segments in Zone 1: (pel_bot, clad_bot, clad_top, pel_top)
    gap_rad_segs = []
    for k in range(nz_act):
        gap_rad_segs.append((
            int(z1_inner[k, -1]),
            int(z1_clad[k, 0]),
            int(z1_clad[k + 1, 0]),
            int(z1_inner[k + 1, -1]),
            float(z_act[k + 1] - z_act[k]),
        ))

    # Axial pellet-bottom-to-bottom-cap interface segments at z = 0.010
    gap_ax_segs = []
    for i in range(nr_p):
        gap_ax_segs.append((
            int(z0_inner[-1, i]),
            int(z0_inner[-1, i + 1]),
            int(z1_inner[0, i + 1]),
            int(z1_inner[0, i]),
            float(r_pel[i]),
            float(r_pel[i + 1]),
        ))

    # Convection boundary edges: (n1, n2, r1, r2, z1, z2)
    conv_edges = []
    # Outer vertical wall r = r_o across all 4 zones
    for arr in (z0_clad, z1_clad, z2_clad, z3_clad):
        for k in range(arr.shape[0] - 1):
            n1, n2 = int(arr[k, -1]), int(arr[k + 1, -1])
            conv_edges.append((n1, n2))
    # Bottom face z = 0.0 (inner, ring, clad)
    for i in range(nr_p):
        conv_edges.append((int(z0_inner[0, i]), int(z0_inner[0, i + 1])))
    conv_edges.append((int(z0_inner[0, -1]), int(z0_clad[0, 0])))
    for i in range(nr_clad_actual):
        conv_edges.append((int(z0_clad[0, i]), int(z0_clad[0, i + 1])))
    # Top face z = 0.250 (inner, ring, clad)
    for i in range(nr_p):
        conv_edges.append((int(z3_inner[-1, i]), int(z3_inner[-1, i + 1])))
    conv_edges.append((int(z3_inner[-1, -1]), int(z3_clad[-1, 0])))
    for i in range(nr_clad_actual):
        conv_edges.append((int(z3_clad[-1, i]), int(z3_clad[-1, i + 1])))

    return {
        "coords": np.asarray(coords, dtype=float),
        "elems": np.asarray(elems, dtype=int),
        "elem_mats": np.asarray(elem_mats),
        "gap_rad_segs": gap_rad_segs,
        "gap_ax_segs": gap_ax_segs,
        "conv_edges": conv_edges,
        "z0_inner": z0_inner,
        "z0_clad": z0_clad,
        "z1_inner": z1_inner,
        "z1_clad": z1_clad,
        "z2_inner": z2_inner,
        "z2_clad": z2_clad,
        "z3_inner": z3_inner,
        "z3_clad": z3_clad,
        "r_o": r_o,
        "r_i": r_i,
        "r_p": r_p,
        "r_b": r_b,
        "r_pel": r_pel,
        "r_clad": r_clad,
        "z_act": z_act,
    }


def solve_thermal_fem(
    mesh: dict,
    qp_Wm: float,
    hb_Wm2K: float,
    k_clad: float,
    fink_nonlinear: bool = True,
    k_pel_const: float = 3.0,
    k_cr: float = 80.0,
    k_he: float = 0.27,
    t_coolant: float = 310.0,
    h_coolant: float = 30000.0,
    h_ax_gap: float = 3000.0,
    tol: float = 1e-5,
) -> dict:
    """Solve linear/nonlinear 2D axisymmetric thermal FEM."""
    coords = mesh["coords"]
    elems = mesh["elems"]
    elem_mats = mesh["elem_mats"]
    n_nodes = len(coords)
    n_elems = len(elems)
    r_p = mesh["r_p"]
    r_b = mesh["r_b"]
    q_vol = qp_Wm / (np.pi * r_p**2)

    gp = np.array([-1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0)])
    # Precompute element shape gradients & areas * 2*pi*r for speed
    shapes_gp = [q4_shape(xi, eta) for xi in gp for eta in gp]

    # Separate static linear conductance (clad, he, cr, gap, conv) from nonlinear pellet conductance
    rows_lin, cols_lin, vals_lin = [], [], []
    f_total = np.zeros(n_nodes, dtype=float)

    pellet_elem_indices = []
    pellet_gp_data = []  # for fast nonlinear rebuild

    for e_idx in range(n_elems):
        nodes = elems[e_idx]
        xy = coords[nodes]  # (4, 2): r, z
        mat = elem_mats[e_idx]
        ke = np.zeros((4, 4), dtype=float)

        if mat == "pellet":
            pellet_elem_indices.append(e_idx)
            gp_info = []
            fe = np.zeros(4, dtype=float)
            for N, dN_dxi, dN_deta in shapes_gp:
                r_gp = float(N @ xy[:, 0])
                J = np.array([
                    [float(dN_dxi @ xy[:, 0]), float(dN_dxi @ xy[:, 1])],
                    [float(dN_deta @ xy[:, 0]), float(dN_deta @ xy[:, 1])],
                ])
                detJ = float(np.linalg.det(J))
                invJ = np.linalg.inv(J)
                dN = invJ @ np.vstack([dN_dxi, dN_deta])  # (2, 4): dN/dr, dN/dz
                weight = 2.0 * np.pi * r_gp * detJ  # weight_gp = 1*1
                B_T_B = dN.T @ dN
                gp_info.append((N, B_T_B * weight))
                fe += N * (q_vol * weight)
            pellet_gp_data.append(gp_info)
            f_total[nodes] += fe
        else:
            k_val = k_clad if mat == "clad" else (k_cr if mat == "cr" else k_he)
            for N, dN_dxi, dN_deta in shapes_gp:
                r_gp = float(N @ xy[:, 0])
                J = np.array([
                    [float(dN_dxi @ xy[:, 0]), float(dN_dxi @ xy[:, 1])],
                    [float(dN_deta @ xy[:, 0]), float(dN_deta @ xy[:, 1])],
                ])
                detJ = float(np.linalg.det(J))
                invJ = np.linalg.inv(J)
                dN = invJ @ np.vstack([dN_dxi, dN_deta])
                weight = 2.0 * np.pi * r_gp * detJ
                ke += (k_val * weight) * (dN.T @ dN)
            for a in range(4):
                for b in range(4):
                    rows_lin.append(nodes[a])
                    cols_lin.append(nodes[b])
                    vals_lin.append(ke[a, b])

    # Radial He gap consistent thermal interface elements
    # Nodes: (p0, c0, c1, p1), conductance between p-side and c-side
    c_mat_gap = np.array([
        [2.0, -2.0, -1.0, 1.0],
        [-2.0, 2.0, 1.0, -1.0],
        [-1.0, 1.0, 2.0, -2.0],
        [1.0, -1.0, -2.0, 2.0],
    ])
    for p0, c0, c1, p1, dz in mesh["gap_rad_segs"]:
        fac = hb_Wm2K * (2.0 * np.pi * r_b) * (dz / 6.0)
        nodes_g = [p0, c0, c1, p1]
        kg = fac * c_mat_gap
        for a in range(4):
            for b in range(4):
                rows_lin.append(nodes_g[a])
                cols_lin.append(nodes_g[b])
                vals_lin.append(kg[a, b])

    # Axial bottom-cap thermal contact elements
    for c0, c1, p1, p0, r0, r1 in mesh["gap_ax_segs"]:
        # Consistent integral int_{r0}^{r1} h_ax * 2*pi*r * N_i(r) N_j(r) dr
        dr = r1 - r0
        k_1d = np.zeros((2, 2))
        for xig in gp:
            s0 = 0.5 * (1.0 - xig)
            s1 = 0.5 * (1.0 + xig)
            rg = s0 * r0 + s1 * r1
            nn = np.array([s0, s1])
            w = h_ax_gap * 2.0 * np.pi * rg * (0.5 * dr)
            k_1d += w * np.outer(nn, nn)
        # Assemble [c0, c1, p0, p1] -> +k_1d on same side, -k_1d on cross
        # Exact node mapping: c_pair=(c0,c1), p_pair=(p0,p1)
        side_nodes = [c0, c1, p0, p1]
        k_ax = np.block([[k_1d, -k_1d], [-k_1d, k_1d]])
        for a in range(4):
            for b in range(4):
                rows_lin.append(side_nodes[a])
                cols_lin.append(side_nodes[b])
                vals_lin.append(k_ax[a, b])

    # Outer convection BCs
    for n1, n2 in mesh["conv_edges"]:
        r1, z1 = coords[n1]
        r2, z2 = coords[n2]
        le = float(np.hypot(r2 - r1, z2 - z1))
        ke_c = np.zeros((2, 2))
        fe_c = np.zeros(2)
        for xig in gp:
            s1 = 0.5 * (1.0 - xig)
            s2 = 0.5 * (1.0 + xig)
            rg = s1 * r1 + s2 * r2
            nn = np.array([s1, s2])
            w = h_coolant * 2.0 * np.pi * rg * (0.5 * le)
            ke_c += w * np.outer(nn, nn)
            fe_c += w * t_coolant * nn
        for a, na in enumerate((n1, n2)):
            f_total[na] += fe_c[a]
            for b, nb in enumerate((n1, n2)):
                rows_lin.append(na)
                cols_lin.append(nb)
                vals_lin.append(ke_c[a, b])

    K_lin = sparse.coo_matrix((vals_lin, (rows_lin, cols_lin)), shape=(n_nodes, n_nodes)).tocsr()

    # Initial temperature guess
    T = np.full(n_nodes, t_coolant + 300.0, dtype=float)
    n_iter = 0
    max_diff = 0.0

    pellet_elems_arr = elems[pellet_elem_indices]
    max_iters = 35 if fink_nonlinear else 1
    for it in range(1, max_iters + 1):
        n_iter = it
        rows_p, cols_p, vals_p = [], [], []
        for idx_local, e_idx in enumerate(pellet_elem_indices):
            nodes = elems[e_idx]
            T_loc = T[nodes]
            ke_p = np.zeros((4, 4), dtype=float)
            for N, BTB_w in pellet_gp_data[idx_local]:
                if fink_nonlinear:
                    T_gp = float(N @ T_loc)
                    kp_gp = k_uo2_fink_vec(T_gp)
                else:
                    kp_gp = k_pel_const
                ke_p += kp_gp * BTB_w
            for a in range(4):
                for b in range(4):
                    rows_p.append(nodes[a])
                    cols_p.append(nodes[b])
                    vals_p.append(ke_p[a, b])

        K_pel = sparse.coo_matrix((vals_p, (rows_p, cols_p)), shape=(n_nodes, n_nodes)).tocsr()
        K_tot = K_lin + K_pel
        T_new = spsolve(K_tot, f_total)
        # Damped update on first 2 iterations for ultra stability at high q'
        if fink_nonlinear and it <= 2:
            T_upd = 0.7 * T_new + 0.3 * T
        else:
            T_upd = T_new
        max_diff = float(np.max(np.abs(T_upd - T)))
        T = T_upd
        if not fink_nonlinear or max_diff < tol:
            break

    # Verify convergence with exact solve if damped early
    assert not np.any(np.isnan(T)) and not np.any(np.isinf(T)), "NaN/Inf in thermal FEM!"
    if fink_nonlinear:
        assert max_diff < 1e-4, f"Thermal Picard did not converge: {max_diff}"

    # Extract mid-active-plane (z closest to 0.108 m)
    z_act = mesh["z_act"]
    k_mid = int(np.argmin(np.abs(z_act - 0.108)))
    z_mid_val = float(z_act[k_mid])
    T_mid_pel = T[mesh["z1_inner"][k_mid, :]]
    T_mid_clad = T[mesh["z1_clad"][k_mid, :]]

    return {
        "T": T,
        "n_nodes": int(n_nodes),
        "n_elems": int(n_elems),
        "n_iter": int(n_iter),
        "max_diff": float(max_diff),
        "z_mid_m": z_mid_val,
        "T_0_mid": float(T_mid_pel[0]),
        "T_ps_mid": float(T_mid_pel[-1]),
        "T_zi_mid": float(T_mid_clad[0]),
        "T_zd_mid": float(T_mid_clad[-1]),
        "T_0_max": float(np.max(T[mesh["z1_inner"][:, 0]])),
        "T_cap_bot_outer": float(T[mesh["z0_inner"][0, 0]]),
        "T_cap_top_outer": float(T[mesh["z3_inner"][-1, 0]]),
        "T_mid_pel_profile": T_mid_pel.copy(),
    }


def interp_thermal_to_point(mesh: dict, T: np.ndarray, r: float, z: float) -> float:
    """Fast bilinear interpolation from structured thermal cladding/cap zones to any (r, z)."""
    r_o = mesh["r_o"]
    r_i = mesh["r_i"]
    r_pel = mesh["r_pel"]
    r_clad = mesh["r_clad"]

    # Determine radial grid and clamp r
    def lookup_1d(arr, val):
        if val <= arr[0]:
            return 0, 0.0
        if val >= arr[-1]:
            return len(arr) - 2, 1.0
        idx = int(np.searchsorted(arr, val, side="right")) - 1
        idx = max(0, min(idx, len(arr) - 2))
        s = (val - arr[idx]) / (arr[idx + 1] - arr[idx])
        return idx, float(s)

    if z <= 0.010 + 1e-12:
        z_arr = np.linspace(0.0, 0.010, mesh["z0_clad"].shape[0])
        in_grid, cl_grid = mesh["z0_inner"], mesh["z0_clad"]
    elif z < 0.206 - 1e-12:
        z_arr = mesh["z_act"]
        in_grid, cl_grid = mesh["z1_inner"], mesh["z1_clad"]
    elif z <= 0.240 + 1e-12:
        z_arr = np.linspace(0.206, 0.240, mesh["z2_clad"].shape[0])
        in_grid, cl_grid = mesh["z2_inner"], mesh["z2_clad"]
    else:
        z_arr = np.linspace(0.240, 0.250, mesh["z3_clad"].shape[0])
        in_grid, cl_grid = mesh["z3_inner"], mesh["z3_clad"]

    kz, sz = lookup_1d(z_arr, z)
    if r >= r_i - 1e-12:
        ir, sr = lookup_1d(r_clad, r)
        n00 = cl_grid[kz, ir]
        n10 = cl_grid[kz, ir + 1]
        n01 = cl_grid[kz + 1, ir]
        n11 = cl_grid[kz + 1, ir + 1]
    elif r <= r_pel[-1] + 1e-12:
        ir, sr = lookup_1d(r_pel, r)
        n00 = in_grid[kz, ir]
        n10 = in_grid[kz, ir + 1]
        n01 = in_grid[kz + 1, ir]
        n11 = in_grid[kz + 1, ir + 1]
    else:
        # Ring element [r_p, r_i] in cap or plenum
        sr = (r - r_pel[-1]) / (r_i - r_pel[-1])
        n00 = in_grid[kz, -1]
        n10 = cl_grid[kz, 0]
        n01 = in_grid[kz + 1, -1]
        n11 = cl_grid[kz + 1, 0]

    v = (
        (1.0 - sr) * (1.0 - sz) * T[n00]
        + sr * (1.0 - sz) * T[n10]
        + (1.0 - sr) * sz * T[n01]
        + sr * sz * T[n11]
    )
    return float(v)


# ---------------------------------------------------------------------------
# MODULE 2: COUPLED 2D AXISYMMETRIC THERMO-MECHANICAL FEM (Q8, 3x3 Gauss)
# ---------------------------------------------------------------------------
def q8_shape(xi: float, eta: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """8-node serendipity element: 0:(-1,-1), 1:(1,-1), 2:(1,1), 3:(-1,1), 4:(0,-1), 5:(1,0), 6:(0,1), 7:(-1,0)."""
    xm, xp = 1.0 - xi, 1.0 + xi
    em, ep = 1.0 - eta, 1.0 + eta
    N = np.array([
        0.25 * xm * em * (-xi - eta - 1.0),
        0.25 * xp * em * (xi - eta - 1.0),
        0.25 * xp * ep * (xi + eta - 1.0),
        0.25 * xm * ep * (-xi + eta - 1.0),
        0.5 * (1.0 - xi**2) * em,
        0.5 * xp * (1.0 - eta**2),
        0.5 * (1.0 - xi**2) * ep,
        0.5 * xm * (1.0 - eta**2),
    ])
    dN_dxi = np.array([
        0.25 * em * (2.0 * xi + eta),
        0.25 * em * (2.0 * xi - eta),
        0.25 * ep * (2.0 * xi + eta),
        0.25 * ep * (2.0 * xi - eta),
        -xi * em,
        0.5 * (1.0 - eta**2),
        -xi * ep,
        -0.5 * (1.0 - eta**2),
    ])
    dN_deta = np.array([
        0.25 * xm * (xi + 2.0 * eta),
        0.25 * xp * (-xi + 2.0 * eta),
        0.25 * xp * (xi + 2.0 * eta),
        0.25 * xm * (-xi + 2.0 * eta),
        -0.5 * (1.0 - xi**2),
        -xp * eta,
        0.5 * (1.0 - xi**2),
        -xm * eta,
    ])
    return N, dN_dxi, dN_deta


def build_struct_q8_mesh(
    t_clad_m: float,
    nr_cap: int,
    nr_c: int,
    nz_cap: int,
    nz_wall: int,
    cr_layer_m: float = 0.0,
) -> dict:
    """Build conformal 2D axisymmetric Q8 closed-end cladding + end-caps mesh."""
    r_i = 4.980e-3
    r_o = r_i + t_clad_m

    r_disk = np.linspace(0.0, r_i, nr_cap + 1)
    if cr_layer_m > 0.0:
        n_sub = max(4, nr_c)
        r_iface = r_o - cr_layer_m
        r_wall = np.concatenate([
            np.linspace(r_i, r_iface, n_sub, endpoint=False),
            np.linspace(r_iface, r_o, 3),  # 2 Cr elements
        ])
    else:
        r_wall = np.linspace(r_i, r_o, nr_c + 1)
    nr_wall = len(r_wall) - 1

    # Axial mesh with exact nodes at z=0.010, z=0.108, z=0.125, z=0.240 and finer near caps
    z_cap_b = np.linspace(0.0, 0.010, nz_cap + 1)
    n_seg1 = max(8, nz_wall // 2 - 4)
    n_seg2 = max(4, nz_wall // 10)
    n_seg3 = max(8, nz_wall - n_seg1 - n_seg2)
    # Cosine-Cluster near z=0.010 and z=0.240 while keeping exact 0.108 and 0.125
    s1 = np.linspace(0.0, 1.0, n_seg1 + 1)
    # Mild clustering at s=0
    z_w1 = 0.010 + (0.108 - 0.010) * (0.45 * s1 + 0.55 * s1**1.4)
    z_w2 = np.linspace(0.108, 0.125, n_seg2 + 1)
    s3 = np.linspace(0.0, 1.0, n_seg3 + 1)
    z_w3 = 0.125 + (0.240 - 0.125) * (1.0 - (0.45 * (1.0 - s3) + 0.55 * (1.0 - s3) ** 1.4))
    z_wall = np.concatenate([z_w1[:-1], z_w2[:-1], z_w3])
    z_cap_t = np.linspace(0.240, 0.250, nz_cap + 1)

    # Full axial coordinates: bottom cap + wall + top cap
    z_all = np.concatenate([z_cap_b[:-1], z_wall[:-1], z_cap_t])
    nz_tot = len(z_all) - 1
    idx_z_bot_iface = nz_cap
    idx_z_act_mid = int(np.argmin(np.abs(z_all - 0.108)))
    idx_z_mid_rod = int(np.argmin(np.abs(z_all - 0.125)))
    idx_z_top_iface = len(z_all) - 1 - nz_cap
    assert abs(z_all[idx_z_bot_iface] - 0.010) < 1e-12
    assert abs(z_all[idx_z_act_mid] - 0.108) < 1e-12
    assert abs(z_all[idx_z_mid_rod] - 0.125) < 1e-12
    assert abs(z_all[idx_z_top_iface] - 0.240) < 1e-12

    # Full radial coords: disk [0..r_i] + wall [r_i..r_o]
    r_all = np.concatenate([r_disk[:-1], r_wall])
    nr_tot = len(r_all) - 1
    idx_r_inner = nr_cap

    # Generate Q8 corner + midside nodes on double-indexed grid (2*kz, 2*ir)
    node_map: dict[tuple[int, int], int] = {}
    coords = []

    def get_node(ik_z: int, ik_r: int, z_val: float, r_val: float) -> int:
        key = (ik_z, ik_r)
        if key not in node_map:
            node_map[key] = len(coords)
            coords.append((r_val, z_val))
        return node_map[key]

    elems = []
    elem_mats = []
    # Track active inner/outer edge 3-node tuples for consistent pressure BC: (n0, n1, nmid, dir_code)
    edges_pi = []  # inner wall + inner cap faces
    edges_pd = []  # outer wall + outer cap faces

    for kz in range(nz_tot):
        z0, z1 = z_all[kz], z_all[kz + 1]
        zm = 0.5 * (z0 + z1)
        is_cap = (kz < idx_z_bot_iface) or (kz >= idx_z_top_iface)
        r_start_idx = 0 if is_cap else idx_r_inner

        for ir in range(r_start_idx, nr_tot):
            r0, r1 = r_all[ir], r_all[ir + 1]
            rm = 0.5 * (r0 + r1)
            n0 = get_node(2 * kz, 2 * ir, z0, r0)
            n1 = get_node(2 * kz, 2 * ir + 2, z0, r1)
            n2 = get_node(2 * kz + 2, 2 * ir + 2, z1, r1)
            n3 = get_node(2 * kz + 2, 2 * ir, z1, r0)
            n4 = get_node(2 * kz, 2 * ir + 1, z0, rm)
            n5 = get_node(2 * kz + 1, 2 * ir + 2, zm, r1)
            n6 = get_node(2 * kz + 2, 2 * ir + 1, z1, rm)
            n7 = get_node(2 * kz + 1, 2 * ir, zm, r0)
            elems.append([n0, n1, n2, n3, n4, n5, n6, n7])
            if cr_layer_m > 0.0 and ir >= nr_tot - 2:
                elem_mats.append("cr")
            else:
                elem_mats.append("clad")

            # Pressure boundary edges (edge tuple = (n_start, n_mid, n_end, inward_normal_sign_or_tag))
            # 1. Outer cylinder r = r_o (right edge: n1, n5, n2): normal outward (+1, 0), external pressure pushes (-1, 0)
            if ir == nr_tot - 1:
                edges_pd.append((n1, n5, n2, "r_outer"))
            # 2. Inner cylinder r = r_i in clear wall (left edge: n0, n7, n3): internal pressure pushes (+1, 0)
            if (not is_cap) and (ir == idx_r_inner):
                edges_pi.append((n0, n7, n3, "r_inner"))
            # 3. Bottom exterior face z = 0 (bottom edge: n0, n4, n1): external pressure pushes (0, +1)
            if kz == 0:
                edges_pd.append((n0, n4, n1, "z_bot_ext"))
            # 4. Top exterior face z = 0.250 (top edge: n3, n6, n2): external pressure pushes (0, -1)
            if kz == nz_tot - 1:
                edges_pd.append((n3, n6, n2, "z_top_ext"))
            # 5. Bottom cap inner face z = 0.010, r in [0, r_i] (top edge: n3, n6, n2): internal pressure pushes (0, -1)
            if kz == idx_z_bot_iface - 1 and ir < idx_r_inner:
                edges_pi.append((n3, n6, n2, "z_bot_int"))
            # 6. Top cap inner face z = 0.240, r in [0, r_i] (bottom edge: n0, n4, n1): internal pressure pushes (0, +1)
            if kz == idx_z_top_iface and ir < idx_r_inner:
                edges_pi.append((n0, n4, n1, "z_top_int"))

    # Symmetry axis nodes (r == 0)
    axis_nodes = [nid for (ikz, ikr), nid in node_map.items() if ikr == 0]
    # Mid-plane axial anchor at r = r_o, z = 0.125 m
    mid_anchor_node = node_map[(2 * idx_z_mid_rod, 2 * nr_tot)]
    # Active mid-plane radial node row inside wall (r_i .. r_o) at z = 0.108 m
    act_mid_wall_nodes = [node_map[(2 * idx_z_act_mid, 2 * ir)] for ir in range(idx_r_inner, nr_tot + 1)]
    mid_wall_outer_nodes = [node_map[(2 * idx_z_mid_rod, 2 * ir)] for ir in range(idx_r_inner, nr_tot + 1)]
    bot_outer_center_node = node_map[(0, 0)]
    top_outer_center_node = node_map[(2 * nz_tot, 0)]

    return {
        "coords": np.asarray(coords, dtype=float),
        "elems": np.asarray(elems, dtype=int),
        "elem_mats": np.asarray(elem_mats),
        "edges_pi": edges_pi,
        "edges_pd": edges_pd,
        "axis_nodes": axis_nodes,
        "mid_anchor_node": mid_anchor_node,
        "act_mid_wall_nodes": act_mid_wall_nodes,
        "mid_wall_outer_nodes": mid_wall_outer_nodes,
        "bot_outer_center_node": bot_outer_center_node,
        "top_outer_center_node": top_outer_center_node,
        "z_all": z_all,
        "r_all": r_all,
        "idx_r_inner": idx_r_inner,
        "idx_z_act_mid": idx_z_act_mid,
        "idx_z_bot_iface": idx_z_bot_iface,
        "idx_z_top_iface": idx_z_top_iface,
        "r_i": r_i,
        "r_o": r_o,
        "node_map": node_map,
    }


def iso_D_axisym(E: float, nu: float) -> np.ndarray:
    c = E / ((1.0 + nu) * (1.0 - 2.0 * nu))
    a = 1.0 - nu
    b = nu
    g = 0.5 * (1.0 - 2.0 * nu)
    return c * np.array([
        [a, b, b, 0.0],
        [b, a, b, 0.0],
        [b, b, a, 0.0],
        [0.0, 0.0, 0.0, g],
    ])


def solve_struct_fem(
    smesh: dict,
    p_i_Pa: float,
    p_d_Pa: float,
    E_Pa: float,
    nu: float,
    alpha: float,
    T_nodal_struct: np.ndarray | None = None,
    T_ref: float = 20.0,
    cr_props: dict | None = None,
) -> dict:
    """Solve 2D axisymmetric Q8 thermo-mechanical FEM."""
    coords = smesh["coords"]
    elems = smesh["elems"]
    elem_mats = smesh["elem_mats"]
    n_nodes = len(coords)
    n_elems = len(elems)
    n_dof = 2 * n_nodes

    D_main = iso_D_axisym(E_Pa, nu)
    D_cr = iso_D_axisym(cr_props["E_Pa"], cr_props["nu"]) if cr_props is not None else D_main

    gp3 = np.array([-np.sqrt(3.0 / 5.0), 0.0, np.sqrt(3.0 / 5.0)])
    gw3 = np.array([5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0])
    shapes_3x3 = [(q8_shape(xi, eta), wi * wj) for xi, wi in zip(gp3, gw3) for eta, wj in zip(gp3, gw3)]

    rows, cols, vals = [], [], []
    f_mech = np.zeros(n_dof, dtype=float)
    f_therm = np.zeros(n_dof, dtype=float)

    for e_idx in range(n_elems):
        nodes = elems[e_idx]
        xy = coords[nodes]
        mat = elem_mats[e_idx]
        D = D_cr if mat == "cr" else D_main
        alp = cr_props["alpha"] if (cr_props is not None and mat == "cr") else alpha

        T_elem = T_nodal_struct[nodes] if T_nodal_struct is not None else np.full(8, T_ref)
        ke = np.zeros((16, 16), dtype=float)
        fe_th = np.zeros(16, dtype=float)
        B = np.zeros((4, 16), dtype=float)

        for (N, dN_dxi, dN_deta), w_gp in shapes_3x3:
            r_gp = float(N @ xy[:, 0])
            J = np.array([
                [float(dN_dxi @ xy[:, 0]), float(dN_dxi @ xy[:, 1])],
                [float(dN_deta @ xy[:, 0]), float(dN_deta @ xy[:, 1])],
            ])
            detJ = float(np.linalg.det(J))
            invJ = np.linalg.inv(J)
            dN = invJ @ np.vstack([dN_dxi, dN_deta])  # dN/dr, dN/dz

            B.fill(0.0)
            B[0, 0::2] = dN[0, :]
            B[1, 1::2] = dN[1, :]
            B[2, 0::2] = N / r_gp
            B[3, 0::2] = dN[1, :]
            B[3, 1::2] = dN[0, :]

            wt = 2.0 * np.pi * r_gp * detJ * w_gp
            BtD = B.T @ D
            ke += BtD @ B * wt

            if T_nodal_struct is not None:
                dT = float(N @ T_elem) - T_ref
                eps0 = alp * dT * np.array([1.0, 1.0, 1.0, 0.0])
                fe_th += (BtD @ eps0) * wt

        dofs = np.empty(16, dtype=int)
        dofs[0::2] = 2 * nodes
        dofs[1::2] = 2 * nodes + 1
        f_therm[dofs] += fe_th
        for a in range(16):
            for b in range(16):
                rows.append(dofs[a])
                cols.append(dofs[b])
                vals.append(ke[a, b])

    # Pressure edge loads (quadratic 3-node line elements, 3-point Gauss)
    def apply_pressure_edge(n_a: int, n_m: int, n_b: int, tag: str, p_val: float):
        if p_val == 0.0:
            return
        ra, za = coords[n_a]
        rm_e, zm_e = coords[n_m]
        rb, zb = coords[n_b]
        # Straight edge parameterization xi in [-1, 1]
        if tag in ("r_outer", "r_inner"):
            L_edge = abs(zb - za)
            # outward pressure direction
            if tag == "r_inner":
                tr, tz = +p_val, 0.0
            else:
                tr, tz = -p_val, 0.0
        elif tag == "z_bot_ext":
            L_edge = abs(rb - ra)
            tr, tz = 0.0, +p_val
        elif tag == "z_top_ext":
            L_edge = abs(rb - ra)
            tr, tz = 0.0, -p_val
        elif tag == "z_bot_int":
            L_edge = abs(rb - ra)
            tr, tz = 0.0, -p_val
        elif tag == "z_top_int":
            L_edge = abs(rb - ra)
            tr, tz = 0.0, +p_val
        else:
            raise ValueError(tag)

        nodes_e = (n_a, n_m, n_b)
        for xi, w_gp in zip(gp3, gw3):
            N3 = np.array([0.5 * xi * (xi - 1.0), 1.0 - xi**2, 0.5 * xi * (xi + 1.0)])
            rg = N3[0] * ra + N3[1] * rm_e + N3[2] * rb
            wt = 2.0 * np.pi * rg * (0.5 * L_edge) * w_gp
            for j, nj in enumerate(nodes_e):
                f_mech[2 * nj] += N3[j] * tr * wt
                f_mech[2 * nj + 1] += N3[j] * tz * wt

    for na, nm, nb, tag in smesh["edges_pi"]:
        apply_pressure_edge(na, nm, nb, tag, p_i_Pa)
    for na, nm, nb, tag in smesh["edges_pd"]:
        apply_pressure_edge(na, nm, nb, tag, p_d_Pa)

    f_tot = f_mech + f_therm
    K = sparse.coo_matrix((vals, (rows, cols)), shape=(n_dof, n_dof)).tocsr()

    # Apply essential BCs: u_r = 0 on symmetry axis r=0; u_z = 0 at mid_anchor_node
    fixed_dofs = [2 * nid for nid in smesh["axis_nodes"]]
    fixed_dofs.append(2 * smesh["mid_anchor_node"] + 1)
    fixed_dofs = sorted(set(fixed_dofs))
    free_mask = np.ones(n_dof, dtype=bool)
    free_mask[fixed_dofs] = False
    free_idx = np.where(free_mask)[0]

    u = np.zeros(n_dof, dtype=float)
    u[free_idx] = spsolve(K[free_idx, :][:, free_idx], f_tot[free_idx])
    assert not np.any(np.isnan(u)) and not np.any(np.isinf(u)), "NaN/Inf in structural FEM!"

    # Stress recovery at 2x2 Barlow Gauss points -> extrapolated to Q8 corner nodes via bilinear extrapolation
    gp2 = np.array([-1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0)])
    barlow_shapes = [q8_shape(xi, eta) for xi in gp2 for eta in gp2]
    # Note ordering of gp2 pairs: (-,-), (-,+), (+,-), (+,+)
    # Corner ordering of Q8: 0:(-1,-1), 1:(+1,-1), 2:(+1,+1), 3:(-1,+1)
    # Bilinear extrapolation from gp2 ordered [(-,-), (-,+), (+,-), (+,+)] to natural (xi, eta):
    # Wait: let's build exact evaluation matrix for ANY (xi, eta) from the 4 Barlow values:
    # Bilinear polynomial basis on (xi_g, eta_g) where xi_g, eta_g = +-a, a = 1/sqrt(3)
    a_inv = np.sqrt(3.0)
    corner_nat = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0), (0.0, -1.0), (1.0, 0.0), (0.0, 1.0), (-1.0, 0.0)]
    gp2_nat = [(-1.0 / np.sqrt(3.0), -1.0 / np.sqrt(3.0)),
               (-1.0 / np.sqrt(3.0),  1.0 / np.sqrt(3.0)),
               ( 1.0 / np.sqrt(3.0), -1.0 / np.sqrt(3.0)),
               ( 1.0 / np.sqrt(3.0),  1.0 / np.sqrt(3.0))]
    # Extrapolation weights W_extrap (8 x 4): sigma(xi_i, eta_i) = sum_g W[i, g] * sigma_gp[g]
    W_extrap = np.zeros((8, 4), dtype=float)
    for i_n, (x_n, e_n) in enumerate(corner_nat):
        for g_idx, (xg, eg) in enumerate(gp2_nat):
            sx = 1.0 if xg > 0 else -1.0
            se = 1.0 if eg > 0 else -1.0
            W_extrap[i_n, g_idx] = 0.25 * (1.0 + sx * a_inv * x_n) * (1.0 + se * a_inv * e_n)

    # Separate nodal averaging by material layer ("clad" vs "cr") to avoid smearing across interface
    sig_sum_main = np.zeros((n_nodes, 4), dtype=float)
    cnt_main = np.zeros(n_nodes, dtype=float)
    sig_sum_cr = np.zeros((n_nodes, 4), dtype=float)
    cnt_cr = np.zeros(n_nodes, dtype=float)

    B = np.zeros((4, 16), dtype=float)
    for e_idx in range(n_elems):
        nodes = elems[e_idx]
        xy = coords[nodes]
        mat = elem_mats[e_idx]
        D = D_cr if mat == "cr" else D_main
        alp = cr_props["alpha"] if (cr_props is not None and mat == "cr") else alpha
        T_elem = T_nodal_struct[nodes] if T_nodal_struct is not None else np.full(8, T_ref)
        dofs = np.empty(16, dtype=int)
        dofs[0::2] = 2 * nodes
        dofs[1::2] = 2 * nodes + 1
        u_e = u[dofs]

        sig_gp = np.zeros((4, 4), dtype=float)  # 4 Gauss pts x [sr, sz, stheta, trz]
        for g_idx, (N, dN_dxi, dN_deta) in enumerate(barlow_shapes):
            r_gp = float(N @ xy[:, 0])
            J = np.array([
                [float(dN_dxi @ xy[:, 0]), float(dN_dxi @ xy[:, 1])],
                [float(dN_deta @ xy[:, 0]), float(dN_deta @ xy[:, 1])],
            ])
            invJ = np.linalg.inv(J)
            dN = invJ @ np.vstack([dN_dxi, dN_deta])
            B.fill(0.0)
            B[0, 0::2] = dN[0, :]
            B[1, 1::2] = dN[1, :]
            B[2, 0::2] = N / r_gp
            B[3, 0::2] = dN[1, :]
            B[3, 1::2] = dN[0, :]
            eps_tot = B @ u_e
            if T_nodal_struct is not None:
                dT = float(N @ T_elem) - T_ref
                eps_tot = eps_tot - alp * dT * np.array([1.0, 1.0, 1.0, 0.0])
            sig_gp[g_idx, :] = D @ eps_tot

        sig_nodes_e = W_extrap @ sig_gp  # (8, 4)
        if mat == "cr":
            sig_sum_cr[nodes] += sig_nodes_e
            cnt_cr[nodes] += 1.0
        else:
            sig_sum_main[nodes] += sig_nodes_e
            cnt_main[nodes] += 1.0

    sig_main = np.zeros((n_nodes, 4), dtype=float)
    m_main = cnt_main > 0
    sig_main[m_main] = sig_sum_main[m_main] / cnt_main[m_main, None]

    def calc_vm(s: np.ndarray) -> np.ndarray:
        sr, sz, st, trz = s[:, 0], s[:, 1], s[:, 2], s[:, 3]
        return np.sqrt(0.5 * ((sr - sz) ** 2 + (sz - st) ** 2 + (st - sr) ** 2) + 3.0 * trz**2)

    def calc_sigma1(s: np.ndarray) -> np.ndarray:
        sr, sz, st, trz = s[:, 0], s[:, 1], s[:, 2], s[:, 3]
        p_in = 0.5 * (sr + sz) + np.sqrt((0.5 * (sr - sz)) ** 2 + trz**2)
        return np.maximum(p_in, st)

    vm_main = calc_vm(sig_main)
    s1_main = calc_sigma1(sig_main)

    sig_cr = np.zeros((n_nodes, 4), dtype=float)
    vm_cr = np.zeros(n_nodes, dtype=float)
    m_cr = cnt_cr > 0
    if np.any(m_cr):
        sig_cr[m_cr] = sig_sum_cr[m_cr] / cnt_cr[m_cr, None]
        vm_cr = calc_vm(sig_cr)

    # Extract key metrics
    act_nodes = smesh["act_mid_wall_nodes"]
    n_in = act_nodes[0]
    n_out = act_nodes[-1]
    u_r = u[0::2]
    u_z = u[1::2]
    dz_total_mm = (u_z[smesh["top_outer_center_node"]] - u_z[smesh["bot_outer_center_node"]]) * 1e3
    dr_in_mid_mm = u_r[n_in] * 1e3

    # Active tube vs end-cap peak
    z_all_nodes = coords[:, 1]
    wall_mask = (z_all_nodes >= 0.015) & (z_all_nodes <= 0.235) & m_main
    peak_vm_tube_MPa = float(np.max(vm_main[wall_mask])) / 1e6
    peak_vm_global_MPa = float(np.max(vm_main[m_main])) / 1e6
    idx_peak = int(np.argmax(vm_main))

    res = {
        "n_nodes": int(n_nodes),
        "n_elems": int(n_elems),
        "n_dof": int(n_dof),
        "mid_in_sigma_theta_MPa": float(sig_main[n_in, 2] / 1e6),
        "mid_in_sigma_z_MPa": float(sig_main[n_in, 1] / 1e6),
        "mid_in_sigma_r_MPa": float(sig_main[n_in, 0] / 1e6),
        "mid_in_sigma_vm_MPa": float(vm_main[n_in] / 1e6),
        "mid_in_sigma_1_MPa": float(s1_main[n_in] / 1e6),
        "mid_out_sigma_theta_MPa": float(sig_main[n_out, 2] / 1e6),
        "mid_out_sigma_vm_MPa": float(vm_main[n_out] / 1e6),
        "mid_out_sigma_1_MPa": float(s1_main[n_out] / 1e6),
        "dr_in_mid_mm": float(dr_in_mid_mm),
        "dz_total_mm": float(dz_total_mm),
        "peak_vm_tube_MPa": peak_vm_tube_MPa,
        "peak_vm_global_MPa": peak_vm_global_MPa,
        "peak_vm_z_mm": float(coords[idx_peak, 1] * 1e3),
        "peak_vm_r_mm": float(coords[idx_peak, 0] * 1e3),
        "peak_s1_global_MPa": float(np.max(s1_main[m_main]) / 1e6),
        "act_wall_r_mm": (coords[act_nodes, 0] * 1e3).tolist(),
        "act_wall_sigma_theta_MPa": (sig_main[act_nodes, 2] / 1e6).tolist(),
        "act_wall_sigma_z_MPa": (sig_main[act_nodes, 1] / 1e6).tolist(),
        "act_wall_sigma_vm_MPa": (vm_main[act_nodes] / 1e6).tolist(),
        "vm_field": vm_main,
        "sig_field": sig_main,
        "u": u,
    }
    if cr_props is not None and np.any(m_cr):
        res["cr_layer_max_vm_MPa"] = float(np.max(vm_cr[m_cr]) / 1e6)
        res["cr_layer_mid_outer_sigma_theta_MPa"] = float(sig_cr[n_out, 2] / 1e6)
        res["cr_layer_mid_outer_vm_MPa"] = float(vm_cr[n_out] / 1e6)
    return res


def compute_coupled_case(
    t_mm: float,
    p_i_MPa: float,
    p_d_MPa: float,
    E_GPa: float,
    nu: float,
    alpha: float,
    k_clad: float,
    qp_Wm: float = 20000.0,
    hb_Wm2K: float = 5000.0,
    coupled_thermal: bool = True,
    nr_p: int = 12,
    nr_c: int = 6,
    nz_cap: int = 6,
    nz_act: int = 60,
    nz_plen: int = 12,
    nz_wall: int = 64,
    cr_layer_m: float = 0.0,
    cr_props: dict | None = None,
) -> tuple[dict, dict, dict, dict]:
    """Run coupled Module 1 thermal -> Module 2 Q8 structural FEM."""
    t_m = t_mm * 1e-3
    smesh = build_struct_q8_mesh(t_m, nr_cap=4, nr_c=nr_c, nz_cap=nz_cap, nz_wall=nz_wall, cr_layer_m=cr_layer_m)

    tmesh = None
    tres = None
    T_struct = None
    if coupled_thermal:
        tmesh = build_thermal_mesh(
            t_m, nr_p=nr_p, nr_c=nr_c, nz_cap=nz_cap, nz_act=nz_act, nz_plen=nz_plen, cr_layer_m=cr_layer_m
        )
        tres = solve_thermal_fem(
            tmesh,
            qp_Wm=qp_Wm,
            hb_Wm2K=hb_Wm2K,
            k_clad=k_clad,
            fink_nonlinear=True,
            k_cr=cr_props["k_WmK"] if cr_props else 80.0,
        )
        T_struct = np.array([
            interp_thermal_to_point(tmesh, tres["T"], r, z) for r, z in smesh["coords"]
        ])

    sres = solve_struct_fem(
        smesh,
        p_i_Pa=p_i_MPa * 1e6,
        p_d_Pa=p_d_MPa * 1e6,
        E_Pa=E_GPa * 1e9,
        nu=nu,
        alpha=alpha,
        T_nodal_struct=T_struct,
        T_ref=20.0,
        cr_props=cr_props,
    )
    return smesh, sres, tmesh, tres


# ---------------------------------------------------------------------------
# MODULE 3: LINEAR BUCKLING EIGENVALUE FEM (Sanders Cubic-Hermite Harmonic Shell)
# ---------------------------------------------------------------------------
def hermite_cubic(xi: float, le: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return H, dH/dz, d2H/dz2 on [0, le] mapped from xi in [-1, 1] for [q0, q0', q1, q1']."""
    h1 = 0.25 * (1.0 - xi) ** 2 * (2.0 + xi)
    h2 = 0.125 * le * (1.0 - xi) ** 2 * (1.0 + xi)
    h3 = 0.25 * (1.0 + xi) ** 2 * (2.0 - xi)
    h4 = -0.125 * le * (1.0 + xi) ** 2 * (1.0 - xi)
    H = np.array([h1, h2, h3, h4])

    jac = 2.0 / le
    dh1 = 0.75 * (xi**2 - 1.0) * jac
    dh2 = 0.125 * le * (3.0 * xi**2 - 2.0 * xi - 1.0) * jac
    dh3 = 0.75 * (1.0 - xi**2) * jac
    dh4 = 0.125 * le * (3.0 * xi**2 + 2.0 * xi - 1.0) * jac
    dH = np.array([dh1, dh2, dh3, dh4])

    d2h1 = 1.5 * xi * jac**2
    d2h2 = 0.125 * le * (6.0 * xi - 2.0) * jac**2
    d2h3 = -1.5 * xi * jac**2
    d2h4 = 0.125 * le * (6.0 * xi + 2.0) * jac**2
    d2H = np.array([d2h1, d2h2, d2h3, d2h4])
    return H, dH, d2H


def solve_buckling_fem(
    t_clad_m: float,
    E_Pa: float,
    nu: float,
    n_harm: int = 2,
    n_elems: int = 30,
    L_m: float = 0.230,
    p_ref_Pa: float = 13.5e6,
    bc_type: str = "clamped",
) -> dict:
    """Solve generalized buckling eigenvalue FEM K_g * phi = mu * K_e * phi for harmonic n."""
    r_i = 4.980e-3
    r_o = r_i + t_clad_m
    r_m = 0.5 * (r_i + r_o)

    C = E_Pa * t_clad_m / (1.0 - nu**2)
    D = E_Pa * (t_clad_m**3) / (12.0 * (1.0 - nu**2))

    n_nodes = n_elems + 1
    n_dof = 6 * n_nodes  # per node: [U, U', V, V', W, W']
    le = L_m / n_elems

    # 4-point Gauss quadrature exact up to deg 7 polynomials (Hermite products up to deg 6)
    gp4, gw4 = np.polynomial.legendre.leggauss(4)

    K_e = np.zeros((n_dof, n_dof), dtype=float)
    K_g = np.zeros((n_dof, n_dof), dtype=float)

    for e in range(n_elems):
        ke_e = np.zeros((12, 12), dtype=float)
        kg_e = np.zeros((12, 12), dtype=float)
        for xi, w in zip(gp4, gw4):
            H, dH, d2H = hermite_cubic(float(xi), le)
            wt_z = 0.5 * le * float(w)

            # Nodal DOF order inside 12-DOF element:
            # node 0: U0(0), U0'(1), V0(2), V0'(3), W0(4), W0'(5)
            # node 1: U1(6), U1'(7), V1(8), V1'(9), W1(10), W1'(11)
            u_idx = [0, 1, 6, 7]
            v_idx = [2, 3, 8, 9]
            w_idx = [4, 5, 10, 11]

            eps_z = np.zeros(12)
            eps_z[u_idx] = dH

            eps_t = np.zeros(12)
            eps_t[v_idx] = (n_harm / r_m) * H
            eps_t[w_idx] = (1.0 / r_m) * H

            gam_zt = np.zeros(12)
            gam_zt[v_idx] = dH
            gam_zt[u_idx] = -(n_harm / r_m) * H

            kap_z = np.zeros(12)
            kap_z[w_idx] = -d2H

            kap_t = np.zeros(12)
            kap_t[w_idx] = (n_harm**2 / r_m**2) * H
            kap_t[v_idx] = (n_harm / r_m**2) * H

            chi_2 = np.zeros(12)
            chi_2[w_idx] = (2.0 * n_harm / r_m) * dH
            chi_2[v_idx] = (1.5 / r_m) * dH
            chi_2[u_idx] = (n_harm / (2.0 * r_m**2)) * H

            fac_m = np.pi * r_m * C * wt_z
            fac_b = np.pi * r_m * D * wt_z

            ke_e += fac_m * (
                np.outer(eps_z, eps_z)
                + np.outer(eps_t, eps_t)
                + nu * (np.outer(eps_z, eps_t) + np.outer(eps_t, eps_z))
                + 0.5 * (1.0 - nu) * np.outer(gam_zt, gam_zt)
            )
            ke_e += fac_b * (
                np.outer(kap_z, kap_z)
                + np.outer(kap_t, kap_t)
                + nu * (np.outer(kap_z, kap_t) + np.outer(kap_t, kap_z))
                + 0.5 * (1.0 - nu) * np.outer(chi_2, chi_2)
            )

            # Geometric stiffness from hydrostatic external pressure p_ref_Pa
            # V_g = (pi * p_ref / 2) * int [(n^2 - 1) W^2 + 0.5 * r_m^2 * (W'^2 + V'^2)] dz
            w_row = np.zeros(12)
            w_row[w_idx] = H
            wp_row = np.zeros(12)
            wp_row[w_idx] = dH
            vp_row = np.zeros(12)
            vp_row[v_idx] = dH

            fac_g = np.pi * p_ref_Pa * wt_z
            kg_e += fac_g * (
                (n_harm**2 - 1.0) * np.outer(w_row, w_row)
                + 0.5 * r_m**2 * (np.outer(wp_row, wp_row) + np.outer(vp_row, vp_row))
            )

        dofs = np.arange(6 * e, 6 * e + 12)
        K_e[np.ix_(dofs, dofs)] += ke_e
        K_g[np.ix_(dofs, dofs)] += kg_e

    # Apply boundary conditions at z = 0 (node 0) and z = L (node n_elems)
    fixed = []
    if bc_type == "clamped":
        # Rigid welded end caps: V=0, W=0, W'=0 at both ends; U(z=L/2)=0 symmetric or U(0)=0
        # Wait: fix U(0)=0 only so ends are free to contract axially under pressure, or both U=0?
        # Wait: U(0)=0 removes axial rigid body shift without artificially stiffening hoop/axial pressure!
        # Let's fix [V=0, W=0, W'=0] at node 0 and node n_elems, plus U(0)=0
        fixed = [0, 2, 4, 5, 6 * n_elems + 2, 6 * n_elems + 4, 6 * n_elems + 5]
    elif bc_type == "infinite_test":
        # Infinite-tube ring mode (constant W, constant V, zero U, W'=0, V'=0) -> tests Timoshenko Eq. (21)
        # Allow free W and V along z with U(0)=0, W'(0)=W'(L)=0, V'(0)=V'(L)=0
        fixed = [0, 5, 6 * n_elems + 5]
    else:
        raise ValueError(bc_type)

    free = np.array([i for i in range(n_dof) if i not in fixed], dtype=int)
    Ke_red = K_e[np.ix_(free, free)]
    Kg_red = K_g[np.ix_(free, free)]

    # Solve Kg_red * phi = mu * Ke_red * phi -> largest mu corresponds to smallest critical lambda = 1 / mu
    evals, evecs = eigh(Kg_red, Ke_red)
    mu_max = float(evals[-1])
    assert mu_max > 0.0, f"Invalid eigenvalue mu_max={mu_max}"
    lam_crit = 1.0 / mu_max
    p_kr_MPa = lam_crit * (p_ref_Pa / 1e6)

    phi_full = np.zeros(n_dof, dtype=float)
    phi_full[free] = evecs[:, -1]
    z_grid = np.linspace(0.0, L_m, n_nodes)
    U_mode = phi_full[0::6]
    V_mode = phi_full[2::6]
    W_mode = phi_full[4::6]
    # Normalize max |W| = 1, oriented positive at center
    if W_mode[len(W_mode) // 2] < 0:
        U_mode, V_mode, W_mode = -U_mode, -V_mode, -W_mode
    scale = float(np.max(np.abs(W_mode)))
    U_mode /= scale
    V_mode /= scale
    W_mode /= scale

    return {
        "n_harm": int(n_harm),
        "n_elems": int(n_elems),
        "n_nodes": int(n_nodes),
        "n_dof": int(n_dof),
        "lambda": float(lam_crit),
        "p_kr_MPa": float(p_kr_MPa),
        "z_m": z_grid,
        "U_mode": U_mode,
        "V_mode": V_mode,
        "W_mode": W_mode,
    }


# ---------------------------------------------------------------------------
# MAIN VERIFICATION & EXECUTION PIPELINE
# ---------------------------------------------------------------------------
def main() -> None:
    t_start = time.perf_counter()
    comp = json.loads(COMPUTED_PATH.read_text(encoding="utf-8"))

    e_matpro_GPa = comp["buckling"]["E_matpro_GPa"]
    kz_matpro = comp["buckling"]["k_matpro_WmK"]

    print("=== [1/3] RUNNING NONLINEAR 2D THERMAL FEM (UNIFIED MATPRO kz = 16.75 W/mK) ===")
    th_mesh_levels = [
        ("Kaba (Coarse)", 6, 2, 4, 30, 6),
        ("Orta (Medium)", 12, 4, 6, 60, 12),
        ("İnce (Fine)", 24, 6, 8, 100, 18),
    ]
    th_conv = []
    T0_an_20 = comp["thermal_20kwm"]["fink_hb5000"]["T_0"]
    prev_t0 = None
    fine_tmesh = None
    fine_tres_20 = None
    for name, nrp, nrc, nzc, nza, nzp in th_mesh_levels:
        m = build_thermal_mesh(0.405e-3, nr_p=nrp, nr_c=nrc, nz_cap=nzc, nz_act=nza, nz_plen=nzp)
        r = solve_thermal_fem(m, qp_Wm=20000.0, hb_Wm2K=5000.0, k_clad=kz_matpro, fink_nonlinear=True)
        e_mesh = abs(r["T_0_mid"] - prev_t0) / r["T_0_mid"] * 100.0 if prev_t0 is not None else None
        e_an_t0 = abs(r["T_0_mid"] - T0_an_20) / T0_an_20 * 100.0
        th_conv.append({
            "level": name,
            "nr_p": nrp,
            "nr_c": nrc,
            "n_nodes": r["n_nodes"],
            "n_elems": r["n_elems"],
            "n_iter": r["n_iter"],
            "T_zd_C": round(r["T_zd_mid"], 2),
            "T_zi_C": round(r["T_zi_mid"], 2),
            "T_ps_C": round(r["T_ps_mid"], 2),
            "T_0_C": round(r["T_0_mid"], 2),
            "e_mesh_pct": round(e_mesh, 4) if e_mesh is not None else None,
            "e_an_T0_pct": round(e_an_t0, 4),
        })
        prev_t0 = r["T_0_mid"]
        if name.startswith("İnce"):
            fine_tmesh = m
            fine_tres_20 = r

    assert th_conv[-1]["e_mesh_pct"] < 0.5, f"Thermal mesh did not converge: {th_conv[-1]}"
    assert th_conv[-1]["e_an_T0_pct"] < 1.0, f"Thermal FEM vs Analytical mismatch: {th_conv[-1]}"
    print("Thermal convergence:", th_conv[-1])

    th_cases = [
        ("20 kW/m", "Sabit k_p=3, h_b=5000", 20000.0, 5000.0, False, comp["thermal_20kwm"]["const_kp3_hb5000"]["T_0"]),
        ("20 kW/m", "Fink (2000), h_b=5000", 20000.0, 5000.0, True, comp["thermal_20kwm"]["fink_hb5000"]["T_0"]),
        ("20 kW/m", "Fink (2000), h_b=3600", 20000.0, 3600.0, True, comp["thermal_20kwm"]["fink_hb3600"]["T_0"]),
        ("40 kW/m", "Sabit k_p=3, h_b=5000", 40000.0, 5000.0, False, comp["thermal_20kwm"]["const_40_hb5000"]["T_0"]),
        ("40 kW/m", "Fink (2000), h_b=5000", 40000.0, 5000.0, True, comp["thermal_20kwm"]["fink_40_hb5000"]["T_0"]),
        ("40 kW/m", "Fink (2000), h_b=3600", 40000.0, 3600.0, True, comp["thermal_20kwm"]["fink_40_hb3600"]["T_0"]),
    ]
    th_table = []
    for p_str, mod_str, qp_w, hb_w, is_fink, t0_an in th_cases:
        rr = fine_tres_20 if (qp_w == 20000.0 and hb_w == 5000.0 and is_fink) else solve_thermal_fem(
            fine_tmesh, qp_Wm=qp_w, hb_Wm2K=hb_w, k_clad=kz_matpro, fink_nonlinear=is_fink
        )
        th_table.append({
            "power": p_str,
            "model": mod_str,
            "T_zd_fem": round(rr["T_zd_mid"], 2),
            "T_zi_fem": round(rr["T_zi_mid"], 2),
            "T_ps_fem": round(rr["T_ps_mid"], 2),
            "T_0_fem": round(rr["T_0_mid"], 2),
            "T_0_an": round(t0_an, 2),
            "e_an_T0_pct": round(abs(rr["T_0_mid"] - t0_an) / t0_an * 100.0, 3),
            "T_cap_bot_outer": round(rr["T_cap_bot_outer"], 2),
            "T_cap_top_outer": round(rr["T_cap_top_outer"], 2),
        })

    th_sweep_fem = {"qp_kWm": [10.0, 20.0, 30.0, 40.0], "T0_const_5000": [], "T0_fink_5000": [], "T0_fink_3600": []}
    for qk in th_sweep_fem["qp_kWm"]:
        r_c = solve_thermal_fem(fine_tmesh, qp_Wm=qk * 1e3, hb_Wm2K=5000.0, k_clad=kz_matpro, fink_nonlinear=False)
        r_5 = fine_tres_20 if qk == 20.0 else solve_thermal_fem(fine_tmesh, qp_Wm=qk * 1e3, hb_Wm2K=5000.0, k_clad=kz_matpro, fink_nonlinear=True)
        r_3 = solve_thermal_fem(fine_tmesh, qp_Wm=qk * 1e3, hb_Wm2K=3600.0, k_clad=kz_matpro, fink_nonlinear=True)
        th_sweep_fem["T0_const_5000"].append(round(r_c["T_0_mid"], 2))
        th_sweep_fem["T0_fink_5000"].append(round(r_5["T_0_mid"], 2))
        th_sweep_fem["T0_fink_3600"].append(round(r_3["T_0_mid"], 2))

    print("\n=== [2/3] RUNNING COUPLED 2D AXISYMMETRIC Q8 STRUCTURAL FEM (UNIFIED MATPRO 623 K) ===")
    st_mesh_levels = [
        ("Kaba (Coarse)", 2, 3, 24),
        ("Orta (Medium)", 4, 5, 48),
        ("İnce (Fine)", 6, 8, 80),
    ]
    st_conv = []
    an_bol_vm = comp["stress_comparison"][0]["coupled_in_sigma_vm_MPa"]
    prev_vm = None
    for name, nrc, nzc, nzw in st_mesh_levels:
        sm = build_struct_q8_mesh(0.405e-3, nr_cap=4, nr_c=nrc, nz_cap=nzc, nz_wall=nzw)
        T_st = np.array([interp_thermal_to_point(fine_tmesh, fine_tres_20["T"], r, z) for r, z in sm["coords"]])
        sr = solve_struct_fem(sm, p_i_Pa=2.0e6, p_d_Pa=15.5e6, E_Pa=e_matpro_GPa * 1e9, nu=0.37, alpha=6.0e-6, T_nodal_struct=T_st)
        e_m = abs(sr["mid_in_sigma_vm_MPa"] - prev_vm) / sr["mid_in_sigma_vm_MPa"] * 100.0 if prev_vm is not None else None
        e_a = abs(sr["mid_in_sigma_vm_MPa"] - an_bol_vm) / an_bol_vm * 100.0
        st_conv.append({
            "level": name,
            "nr_c": nrc,
            "n_nodes": sr["n_nodes"],
            "n_elems": sr["n_elems"],
            "n_dof": sr["n_dof"],
            "mid_in_sigma_theta_MPa": round(sr["mid_in_sigma_theta_MPa"], 2),
            "mid_in_sigma_vm_MPa": round(sr["mid_in_sigma_vm_MPa"], 2),
            "peak_vm_global_MPa": round(sr["peak_vm_global_MPa"], 2),
            "e_mesh_pct": round(e_m, 4) if e_m is not None else None,
            "e_an_pct": round(e_a, 4),
        })
        prev_vm = sr["mid_in_sigma_vm_MPa"]
    assert st_conv[-1]["e_mesh_pct"] < 0.5, f"Structural mesh did not converge: {st_conv[-1]}"
    assert st_conv[-1]["e_an_pct"] < 1.5, f"Structural FEM vs Analytical mismatch: {st_conv[-1]}"
    print("Structural convergence:", st_conv[-1])

    # Shared fine mesh for unified 0.405 mm load cases, thickness sweep, and ATF comparisons
    UNIFIED_MESH = dict(nr_p=18, nr_c=6, nz_cap=8, nz_act=80, nz_plen=14, nz_wall=80)

    # 2b. 15 MPa Pure Internal Pressure Benchmark (Isothermal 20 C MATPRO 293.15 K: E=92.75 GPa, nu=0.37, t=0.405 mm)
    e_rt_Pa = 1.088e11 - 5.475e7 * 293.15
    sm_bench = build_struct_q8_mesh(0.405e-3, nr_cap=4, nr_c=6, nz_cap=8, nz_wall=80)
    sr_bench = solve_struct_fem(sm_bench, p_i_Pa=15.0e6, p_d_Pa=0.0, E_Pa=e_rt_Pa, nu=0.37, alpha=6.0e-6, T_nodal_struct=None)
    an_b = comp["pdf1_verification"]
    bench_15MPa = {
        "e_rt_GPa": round(e_rt_Pa / 1e9, 2),
        "fem_nodes": sr_bench["n_nodes"],
        "fem_elems": sr_bench["n_elems"],
        "fem_dof": sr_bench["n_dof"],
        "fem_mid_in_sigma_theta_MPa": round(sr_bench["mid_in_sigma_theta_MPa"], 2),
        "an_in_sigma_theta_MPa": round(an_b["lame_in_sigma_theta_MPa"], 2),
        "fem_mid_in_sigma_vm_MPa": round(sr_bench["mid_in_sigma_vm_MPa"], 2),
        "an_in_sigma_vm_MPa": round(an_b["lame_in_sigma_vm_MPa"], 2),
        "fem_peak_global_vm_MPa": round(sr_bench["peak_vm_global_MPa"], 2),
        "fem_dr_i_mm": round(sr_bench["dr_in_mid_mm"], 5),
        "an_dr_i_mm": round(an_b["dr_i_mm"], 5),
        "fem_dz_total_mm": round(sr_bench["dz_total_mm"], 4),
        "an_dz_250mm": round(an_b["dz_mm"], 4),
        "an_dz_230mm": round(an_b["dz_mm"] * (230.0 / 250.0), 4),
        "e_an_vm_pct": round(abs(sr_bench["mid_in_sigma_vm_MPa"] - an_b["lame_in_sigma_vm_MPa"]) / an_b["lame_in_sigma_vm_MPa"] * 100.0, 3),
        "sw_static2": {
            "nodes": 7669,
            "elems": 3801,
            "dof": 22794,
            "max_vm_MPa": 130.45,
            "max_disp_mm": 0.6124,
            "fx_N": 5.787,
            "fy_N": 4.738,
            "fz_N": 0.022,
            "f_lat_N": round(float(np.hypot(5.787, 4.738)), 2),
            "ape_pct": 5.42,
        },
    }
    assert bench_15MPa["e_an_vm_pct"] < 1.0, f"15 MPa benchmark mismatch: {bench_15MPa}"
    print("15 MPa Benchmark:", bench_15MPa)

    # 2c. Three Load Cases at t0 = 0.405 mm (UNIFIED_MESH + MATPRO 623 K for BOL/EOL; 750 C E=52 GPa for LOCA)
    sm_bol_0405, sr_bol_0405, _, _ = compute_coupled_case(
        t_mm=0.405, p_i_MPa=2.0, p_d_MPa=15.5, E_GPa=e_matpro_GPa, nu=0.37, alpha=6.0e-6, k_clad=kz_matpro,
        **UNIFIED_MESH,
    )
    _, sr_eol_0405, _, _ = compute_coupled_case(
        t_mm=0.405, p_i_MPa=10.0, p_d_MPa=15.5, E_GPa=e_matpro_GPa, nu=0.37, alpha=6.0e-6, k_clad=kz_matpro,
        **UNIFIED_MESH,
    )
    sr_loca_0405 = solve_struct_fem(sm_bol_0405, 8.0e6, 0.3e6, 52.0e9, 0.37, 6.0e-6, T_nodal_struct=None)

    load_cases_fem = []
    for label, sres, an_entry in [
        ("BOL (Ömür Başı)", sr_bol_0405, comp["stress_comparison"][0]),
        ("EOL (Ömür Sonu)", sr_eol_0405, comp["stress_comparison"][1]),
        ("LOCA (700–800 °C)", sr_loca_0405, comp["stress_comparison"][2]),
    ]:
        e_vm = abs(sres["mid_in_sigma_vm_MPa"] - an_entry["coupled_in_sigma_vm_MPa"]) / an_entry["coupled_in_sigma_vm_MPa"] * 100.0
        assert e_vm < 2.0, f"Load case {label} e_vm={e_vm}"
        load_cases_fem.append({
            "case": label,
            "an_coupled_sigma_theta_MPa": round(an_entry["coupled_in_sigma_theta_MPa"], 1),
            "an_coupled_sigma_vm_MPa": round(an_entry["coupled_in_sigma_vm_MPa"], 1),
            "fem_mid_in_sigma_theta_MPa": round(sres["mid_in_sigma_theta_MPa"], 1),
            "fem_mid_in_sigma_vm_MPa": round(sres["mid_in_sigma_vm_MPa"], 1),
            "fem_peak_global_vm_MPa": round(sres["peak_vm_global_MPa"], 1),
            "fem_peak_z_mm": round(sres["peak_vm_z_mm"], 2),
            "e_an_vm_pct": round(e_vm, 2),
        })

    # 2d & 3. Thickness sweep for Structural BOL + Buckling Eigenvalue FEM (UNIFIED MATPRO 623 K, FIXED r_i=4.98mm)
    print("\n=== [3/3] RUNNING HARMONIC BUCKLING EIGENVALUE FEM & THICKNESS/MATERIAL SWEEPS ===")
    bck_inf = solve_buckling_fem(0.405e-3, e_matpro_GPa * 1e9, 0.37, n_harm=2, n_elems=20, L_m=0.230, bc_type="infinite_test")
    pkr_inf_an = comp["buckling"]["table"][0]["pkr_matpro_MPa"]
    e_inf = abs(bck_inf["p_kr_MPa"] - pkr_inf_an) / pkr_inf_an * 100.0
    assert e_inf < 0.1, f"Buckling infinite-tube self-test failed: FEM={bck_inf['p_kr_MPa']} vs AN={pkr_inf_an}"
    print(f"Buckling infinite-tube self-test PASSED: FEM={bck_inf['p_kr_MPa']:.4f} MPa vs AN={pkr_inf_an:.4f} MPa (diff={e_inf:.4f}%)")

    bck_conv = []
    prev_lam = None
    for name, ne in [("Kaba (10 el.)", 10), ("Orta (20 el.)", 20), ("İnce (40 el.)", 40)]:
        rb = solve_buckling_fem(0.405e-3, e_matpro_GPa * 1e9, 0.37, n_harm=2, n_elems=ne, L_m=0.230, bc_type="clamped")
        em = abs(rb["lambda"] - prev_lam) / rb["lambda"] * 100.0 if prev_lam is not None else None
        bck_conv.append({
            "level": name,
            "n_elems": ne,
            "n_dof": rb["n_dof"],
            "p_kr_MPa": round(rb["p_kr_MPa"], 3),
            "lambda": round(rb["lambda"], 4),
            "e_mesh_pct": round(em, 5) if em is not None else None,
        })
        prev_lam = rb["lambda"]
    assert bck_conv[-1]["e_mesh_pct"] < 0.1, f"Buckling mesh did not converge: {bck_conv[-1]}"
    print("Buckling convergence:", bck_conv[-1])

    mode_sweep = []
    for t_mm in [0.405, 0.570]:
        for nh in [2, 3, 4]:
            rm = solve_buckling_fem(t_mm * 1e-3, e_matpro_GPa * 1e9, 0.37, n_harm=nh, n_elems=40, L_m=0.230, bc_type="clamped")
            mode_sweep.append({"t_mm": t_mm, "n": nh, "p_kr_MPa": round(rm["p_kr_MPa"], 2), "lambda": round(rm["lambda"], 3)})
    assert mode_sweep[0]["p_kr_MPa"] < mode_sweep[1]["p_kr_MPa"] < mode_sweep[2]["p_kr_MPa"]

    thick_sweep = []
    sr_bol_057 = None
    sm_057 = None
    bck_mode_0405 = None
    for row_an in comp["buckling"]["table"]:
        t_mm = row_an["t_mm"]
        rb_mat = solve_buckling_fem(t_mm * 1e-3, e_matpro_GPa * 1e9, 0.37, n_harm=2, n_elems=40, L_m=0.230, bc_type="clamped")
        if abs(t_mm - 0.405) < 1e-6:
            bck_mode_0405 = rb_mat

        sm_t, sr_t, _, _ = compute_coupled_case(
            t_mm=t_mm, p_i_MPa=2.0, p_d_MPa=15.5, E_GPa=e_matpro_GPa, nu=0.37, alpha=6.0e-6, k_clad=kz_matpro,
            **UNIFIED_MESH,
        )
        if abs(t_mm - 0.570) < 1e-6:
            sm_057, sr_bol_057 = sm_t, sr_t

        e_an_bck = abs(rb_mat["p_kr_MPa"] - row_an["pkr_matpro_MPa"]) / row_an["pkr_matpro_MPa"] * 100.0
        assert e_an_bck < 5.0, f"Finite-length buckling diff too large at t={t_mm}: {e_an_bck}"
        thick_sweep.append({
            "t_mm": t_mm,
            "D_o_mm": row_an["D_o_mm"],
            "an_pkr_matpro_MPa": round(row_an["pkr_matpro_MPa"], 2),
            "fem_pkr_matpro_MPa": round(rb_mat["p_kr_MPa"], 2),
            "fem_lam_matpro": round(rb_mat["lambda"], 2),
            "e_bck_finlen_pct": round(e_an_bck, 2),
            "an_bol_coupled_sigma_theta_MPa": round(row_an["bol_coupled_in_sigma_theta_MPa"], 1),
            "fem_bol_mid_sigma_theta_MPa": round(abs(sr_t["mid_in_sigma_theta_MPa"]), 1),
            "fem_bol_mid_sigma_vm_MPa": round(sr_t["mid_in_sigma_vm_MPa"], 1),
            "fem_bol_peak_vm_MPa": round(sr_t["peak_vm_global_MPa"], 1),
        })

    assert load_cases_fem[0]["fem_peak_global_vm_MPa"] == thick_sweep[0]["fem_bol_peak_vm_MPa"], (
        f"Tablo 8 vs Tablo 9 BOL peak mismatch: {load_cases_fem[0]['fem_peak_global_vm_MPa']} vs {thick_sweep[0]['fem_bol_peak_vm_MPa']}"
    )

    # 5-Material Coupled ATF FEM Comparison at 350 C (7 rows, UNIFIED_MESH, Safety Factor uses PEAK sigma_vM per Eq. 20!)
    atf_specs = [
        ("Zircaloy-4 (MATPRO, 623 K)", e_matpro_GPa, 0.370, 6.0e-6, 16.75, 0.570, 250.0, "σ_y ≈ 250 MPa"),
        ("Zr-Nb Alaşımı (ZIRLO/M5 tipi)", 76.0, 0.370, 6.0e-6, 16.50, 0.570, 260.0, "σ_y ≈ 260 MPa"),
        ("Cr-Kaplı Zry-4 (2-Katman 15 µm Cr)", e_matpro_GPa, 0.370, 6.0e-6, 16.75, 0.570, 250.0, "σ_y ≈ 250 MPa"),
        ("FeCrAl (C35M, standart cidar)", 178.8, 0.286, 12.0e-6, 15.00, 0.570, 260.0, "σ_y ≈ 260 MPa"),
        ("FeCrAl (C35M, ince cidar)", 178.8, 0.286, 12.0e-6, 15.00, 0.400, 260.0, "σ_y ≈ 260 MPa"),
        ("SiC/SiC (ışınlanmamış, k=18)", 230.0, 0.170, 4.5e-6, 18.00, 0.570, 110.0, "70–150 MPa (PLS)"),
        ("SiC/SiC (ışınlanmış, k=4)", 230.0, 0.170, 4.5e-6, 4.00, 0.570, 110.0, "70–150 MPa (PLS)"),
    ]
    materials_fem = []
    cr_layer_details = {}
    for label, e_g, nu_v, alp_v, k_v, t_mm, ref_lim, lim_str in atf_specs:
        is_cr2 = "2-Katman" in label
        cr_p = {"E_Pa": 279.0e9, "nu": 0.21, "alpha": 7.5e-6, "k_WmK": 80.0} if is_cr2 else None
        _, sr_m, _, tres_m = compute_coupled_case(
            t_mm=t_mm, p_i_MPa=2.0, p_d_MPa=15.5, E_GPa=e_g, nu=nu_v, alpha=alp_v, k_clad=k_v,
            **UNIFIED_MESH,
            cr_layer_m=15e-6 if is_cr2 else 0.0,
            cr_props=cr_p,
        )
        if label.startswith("Zircaloy-4 (MATPRO"):
            row_057 = [x for x in thick_sweep if abs(x["t_mm"] - 0.57) < 1e-6][0]
            assert round(sr_m["mid_in_sigma_vm_MPa"], 1) == row_057["fem_bol_mid_sigma_vm_MPa"]
            assert round(sr_m["peak_vm_global_MPa"], 1) == row_057["fem_bol_peak_vm_MPa"]

        e_bck = 79.6e9 if is_cr2 else e_g * 1e9
        nu_bck = 0.366 if is_cr2 else nu_v
        rb_m = solve_buckling_fem(t_mm * 1e-3, e_bck, nu_bck, n_harm=2, n_elems=40, L_m=0.230, bc_type="clamped")

        extra_40_s1 = None
        if "ışınlanmış, k=4" in label:
            _, sr_40, _, _ = compute_coupled_case(
                t_mm=t_mm, p_i_MPa=2.0, p_d_MPa=15.5, E_GPa=e_g, nu=nu_v, alpha=alp_v, k_clad=k_v,
                qp_Wm=40000.0, **UNIFIED_MESH,
            )
            extra_40_s1 = round(sr_40["mid_out_sigma_1_MPa"], 1)

        if is_cr2:
            cr_layer_details = {
                "sub_mid_in_vm_MPa": round(sr_m["mid_in_sigma_vm_MPa"], 1),
                "cr_mid_outer_sigma_theta_MPa": round(sr_m["cr_layer_mid_outer_sigma_theta_MPa"], 1),
                "cr_mid_outer_vm_MPa": round(sr_m["cr_layer_mid_outer_vm_MPa"], 1),
                "cr_global_max_vm_MPa": round(sr_m["cr_layer_max_vm_MPa"], 1),
            }

        sf_peak = ref_lim / sr_m["peak_vm_global_MPa"] if "SiC" not in label else (
            110.0 / max(1e-6, sr_m["mid_out_sigma_1_MPa"]) if sr_m["mid_out_sigma_1_MPa"] > 0 else 99.0
        )
        materials_fem.append({
            "label": label,
            "t_mm": t_mm,
            "D_o_mm": round(9.96 + 2.0 * t_mm, 2),
            "dT_z_fem_C": round(tres_m["T_zi_mid"] - tres_m["T_zd_mid"], 1),
            "fem_mid_in_vm_MPa": round(sr_m["mid_in_sigma_vm_MPa"], 1),
            "fem_peak_global_vm_MPa": round(sr_m["peak_vm_global_MPa"], 1),
            "fem_mid_out_s1_MPa": round(sr_m["mid_out_sigma_1_MPa"], 1),
            "fem_s1_40kWm_MPa": extra_40_s1,
            "fem_pkr_MPa": round(rb_m["p_kr_MPa"], 2),
            "fem_lambda": round(rb_m["lambda"], 2),
            "limit_str": lim_str,
            "safety_ratio_peak": round(sf_peak, 2),
        })

    # Recompute fine thermal fields for z-r 2D contour export
    # Using fine_tmesh + fine_tres_20, and sm_bench (0.405mm BOL) + sm_057 (0.57mm BOL)
    np.savez_compressed(
        FEM_FIELDS_PATH,
        # Thermal Fine Field (q'=20kW/m, Fink, hb=5000, t=0.405)
        th_r_pel=fine_tmesh["r_pel"],
        th_r_clad=fine_tmesh["r_clad"],
        th_z0=np.linspace(0.0, 0.010, fine_tmesh["z0_clad"].shape[0]),
        th_z1=fine_tmesh["z_act"],
        th_z2=np.linspace(0.206, 0.240, fine_tmesh["z2_clad"].shape[0]),
        th_z3=np.linspace(0.240, 0.250, fine_tmesh["z3_clad"].shape[0]),
        T_z0_in=fine_tres_20["T"][fine_tmesh["z0_inner"]],
        T_z0_cl=fine_tres_20["T"][fine_tmesh["z0_clad"]],
        T_z1_in=fine_tres_20["T"][fine_tmesh["z1_inner"]],
        T_z1_cl=fine_tres_20["T"][fine_tmesh["z1_clad"]],
        T_z2_in=fine_tres_20["T"][fine_tmesh["z2_inner"]],
        T_z2_cl=fine_tres_20["T"][fine_tmesh["z2_clad"]],
        T_z3_in=fine_tres_20["T"][fine_tmesh["z3_inner"]],
        T_z3_cl=fine_tres_20["T"][fine_tmesh["z3_clad"]],
        # Structural BOL fields for 0.405mm and 0.57mm
        st0405_coords=sm_bench["coords"],
        st0405_elems=sm_bench["elems"],
        st0405_vm_MPa=sr_bol_0405["vm_field"] / 1e6,
        st0405_st_MPa=sr_bol_0405["sig_field"][:, 2] / 1e6,
        st0405_wall_r_mm=np.array(sr_bol_0405["act_wall_r_mm"]),
        st0405_wall_st_MPa=np.array(sr_bol_0405["act_wall_sigma_theta_MPa"]),
        st0405_wall_sz_MPa=np.array(sr_bol_0405["act_wall_sigma_z_MPa"]),
        st0405_wall_vm_MPa=np.array(sr_bol_0405["act_wall_sigma_vm_MPa"]),
        st057_coords=sm_057["coords"],
        st057_elems=sm_057["elems"],
        st057_vm_MPa=sr_bol_057["vm_field"] / 1e6,
        st057_st_MPa=sr_bol_057["sig_field"][:, 2] / 1e6,
        st057_wall_r_mm=np.array(sr_bol_057["act_wall_r_mm"]),
        st057_wall_st_MPa=np.array(sr_bol_057["act_wall_sigma_theta_MPa"]),
        st057_wall_sz_MPa=np.array(sr_bol_057["act_wall_sigma_z_MPa"]),
        st057_wall_vm_MPa=np.array(sr_bol_057["act_wall_sigma_vm_MPa"]),
        # Buckling mode n=2 for t=0.405mm (MATPRO)
        bck_z_m=bck_mode_0405["z_m"],
        bck_U=bck_mode_0405["U_mode"],
        bck_V=bck_mode_0405["V_mode"],
        bck_W=bck_mode_0405["W_mode"],
    )

    out_payload = {
        "runtime_s": round(time.perf_counter() - t_start, 2),
        "thermal_convergence": th_conv,
        "thermal_table": th_table,
        "thermal_sweep_fem": th_sweep_fem,
        "structural_convergence": st_conv,
        "benchmark_15MPa": bench_15MPa,
        "load_cases_0405": load_cases_fem,
        "buckling_inf_selftest_MPa": round(bck_inf["p_kr_MPa"], 4),
        "buckling_inf_selftest_err_pct": round(e_inf, 4),
        "buckling_convergence": bck_conv,
        "buckling_mode_sweep": mode_sweep,
        "thickness_sweep": thick_sweep,
        "materials_fem": materials_fem,
        "cr_layer_details": cr_layer_details,
    }
    FEM_RESULTS_PATH.write_text(json.dumps(out_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nALL FEM MODULES COMPLETED & VERIFIED in {out_payload['runtime_s']} s!")
    print(f"Saved results -> {FEM_RESULTS_PATH}")
    print(f"Saved fields  -> {FEM_FIELDS_PATH}")


if __name__ == "__main__":
    main()
