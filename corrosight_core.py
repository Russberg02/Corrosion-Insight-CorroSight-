"""CorroSight core calculations (no Streamlit, no machine learning).

Everything here is plain formulas plus the finite-element results from the
project's ANSYS parametric study, so it can be unit-tested without the UI.

Units: lengths in mm, stresses and pressures in MPa.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

# ---------------------------------------------------------------------------
# Material presets for the code calculators (API 5L specified minimums, MPa).
# These are NOT the true-stress values used inside the FE model.
# ---------------------------------------------------------------------------
GRADE_PRESETS = {
    "API 5L X52": {"smys": 359.0, "smts": 455.0},
    "API 5L X60": {"smys": 414.0, "smts": 517.0},
    "API 5L X65": {"smys": 448.0, "smts": 531.0},
    "API 5L X80": {"smys": 552.0, "smts": 625.0},
}

MAX_DEPTH_RATIO = 0.80  # codes below are not valid beyond this d/t


# ---------------------------------------------------------------------------
# Code burst-pressure equations (single rectangular / idealised defect)
# ---------------------------------------------------------------------------
def _check(D: float, t: float, d: float, L: float) -> None:
    if D <= 0 or t <= 0:
        raise ValueError("Diameter and wall thickness must be positive.")
    if not 0 <= d < t:
        raise ValueError("Defect depth must satisfy 0 <= d < t.")
    if L < 0:
        raise ValueError("Defect length cannot be negative.")


def barlow_intact(D: float, t: float, uts: float) -> float:
    """Intact-pipe burst pressure, Barlow with UTS."""
    return 2.0 * t * uts / D


def b31g_original(D: float, t: float, d: float, L: float, smys: float) -> float:
    """Original ASME B31G: parabolic defect, flow stress = 1.1 SMYS."""
    _check(D, t, d, L)
    flow = 1.1 * smys
    z = L**2 / (D * t)
    dt = d / t
    if z <= 20.0:
        m = math.sqrt(1.0 + 0.8 * z)
        return flow * (2 * t / D) * ((1 - (2 / 3) * dt) / (1 - (2 / 3) * dt / m))
    return flow * (2 * t / D) * (1 - dt)


def b31g_modified(D: float, t: float, d: float, L: float, smys: float) -> float:
    """Modified B31G (0.85 dL): flow stress = SMYS + 69 MPa, Folias factor."""
    _check(D, t, d, L)
    flow = smys + 68.95
    z = L**2 / (D * t)
    dt = d / t
    if z <= 50.0:
        m = math.sqrt(1.0 + 0.6275 * z - 0.003375 * z**2)
    else:
        m = 0.032 * z + 3.3
    return flow * (2 * t / D) * ((1 - 0.85 * dt) / (1 - 0.85 * dt / m))


def dnv_f101(D: float, t: float, d: float, L: float, smts: float,
             strength_factor: float = 1.0) -> float:
    """DNV-RP-F101 Part B capacity equation for a single defect.

    strength_factor scales the tensile strength (1.0 = use smts as given).
    """
    _check(D, t, d, L)
    q = math.sqrt(1.0 + 0.31 * (L / math.sqrt(D * t)) ** 2)
    dt = d / t
    return (2 * t * strength_factor * smts / (D - t)) * ((1 - dt) / (1 - dt / q))


def pcorrc(D: float, t: float, d: float, L: float, uts: float) -> float:
    """PCORRC (Stephens & Leis) burst pressure for a single defect."""
    _check(D, t, d, L)
    r = D / 2.0
    exp_term = math.exp(-0.157 * L / math.sqrt(r * (t - d)))
    return (2 * t * uts / D) * (1 - (d / t) * (1 - exp_term))


CODE_METHODS = {
    "ASME B31G (original)": "b31g_original",
    "ASME B31G (modified)": "b31g_modified",
    "DNV-RP-F101 (Part B)": "dnv_f101",
    "PCORRC": "pcorrc",
}


def all_code_pressures(D, t, d, L, smys, smts, dnv_strength_factor=1.0) -> dict:
    """Burst pressure from every code method for one defect (MPa)."""
    return {
        "Intact pipe (Barlow, UTS)": barlow_intact(D, t, smts),
        "ASME B31G (original)": b31g_original(D, t, d, L, smys),
        "ASME B31G (modified)": b31g_modified(D, t, d, L, smys),
        "DNV-RP-F101 (Part B)": dnv_f101(D, t, d, L, smts, dnv_strength_factor),
        "PCORRC": pcorrc(D, t, d, L, smts),
    }


def erf(operating_pressure: float, burst_pressure: float,
        design_factor: float = 0.72) -> float:
    """Estimated repair factor = operating pressure / safe pressure."""
    safe = design_factor * burst_pressure
    return operating_pressure / safe if safe > 0 else float("inf")


def growth_projection(D, t, d0, L0, smys, smts, op_pressure, d_rate, L_rate,
                      years, design_factor=0.72, dnv_strength_factor=1.0) -> list:
    """Year-by-year code check with linear defect growth (mm/year)."""
    rows = []
    for yr in range(0, int(years) + 1):
        d = min(d0 + d_rate * yr, MAX_DEPTH_RATIO * t)
        L = L0 + L_rate * yr
        p = all_code_pressures(D, t, d, L, smys, smts, dnv_strength_factor)
        codes = {k: v for k, v in p.items() if not k.startswith("Intact")}
        lowest_name = min(codes, key=codes.get)
        rows.append({
            "Year": yr,
            "Depth (mm)": d,
            "Length (mm)": L,
            "Lowest code": lowest_name,
            "Lowest burst (MPa)": codes[lowest_name],
            "ERF": erf(op_pressure, codes[lowest_name], design_factor),
        })
    return rows


# ---------------------------------------------------------------------------
# Finite-element study results (ANSYS, 3D nonlinear elastic-plastic, true UTS)
# Burst pressure = max load x last converged time.
# ---------------------------------------------------------------------------
DEFECT_CASES = {
    "Single defect (Test 1)": {
        "test": 1, "wall": 8.88, "end_factor": 13.556,
        "experimental": 19.54, "mesh": "91,881 elements (SOLID185)",
    },
    "Longitudinal pair (Test 5)": {
        "test": 5, "wall": 9.54, "end_factor": 12.567,
        "experimental": 19.03, "mesh": "99,198 elements (SOLID185)",
    },
    "Circumferential pair (Test 7)": {
        "test": 7, "wall": 9.44, "end_factor": 12.709,
        "experimental": 19.32, "mesh": "100,168 elements (SOLID185)",
    },
}

# FE material inputs: E (GPa), yield (MPa), TRUE ultimate stress (MPa).
FE_MATERIALS = {
    "Single defect (Test 1)": {
        "X52": (210, 359.0, 612.0), "X60": (171, 478.0, 636.0),
        "X65": (210, 464.0, 629.0), "X80": (210, 531.0, 718.2),
    },
    "Longitudinal pair (Test 5)": {
        "X52": (210, 359.0, 612.0), "X60": (195, 456.0, 645.0),
        "X65": (210, 464.0, 629.0), "X80": (210, 531.0, 718.2),
    },
    "Circumferential pair (Test 7)": {
        "X52": (210, 359.0, 612.0), "X60": (195, 456.0, 645.0),
        "X65": (210, 464.0, 629.0), "X80": (210, 531.0, 718.2),
    },
}

# (maximum load applied in the run, MPa; time of last converged substep)
_FE_RUNS = {
    ("Single defect (Test 1)", "X52"): (22.0, 0.66316),
    ("Single defect (Test 1)", "X60"): (22.0, 0.847172),
    ("Single defect (Test 1)", "X65"): (22.0, 0.82707),
    ("Single defect (Test 1)", "X80"): (22.0, 0.94498),
    ("Longitudinal pair (Test 5)", "X52"): (22.0, 0.70036),
    ("Longitudinal pair (Test 5)", "X60"): (22.0, 0.84196),
    ("Longitudinal pair (Test 5)", "X65"): (22.0, 0.85004),
    ("Longitudinal pair (Test 5)", "X80"): (22.0, 0.96889),
    ("Circumferential pair (Test 7)", "X52"): (22.0, 0.70526),
    ("Circumferential pair (Test 7)", "X60"): (22.0, 0.86588),
    ("Circumferential pair (Test 7)", "X65"): (22.0, 0.88480),
    ("Circumferential pair (Test 7)", "X80"): (30.0, 0.74142),
}

GRADES = ["X52", "X60", "X65", "X80"]


@dataclass(frozen=True)
class FEResult:
    case: str
    grade: str
    max_load: float
    last_time: float
    burst: float
    wall: float
    youngs_gpa: float
    yield_mpa: float
    true_uts_mpa: float


def fe_result(case: str, grade: str) -> FEResult:
    load, t_last = _FE_RUNS[(case, grade)]
    e, sy, uts = FE_MATERIALS[case][grade]
    return FEResult(case, grade, load, t_last, round(load * t_last, 2),
                    DEFECT_CASES[case]["wall"], e, sy, uts)


def fe_table() -> list[FEResult]:
    return [fe_result(c, g) for c in DEFECT_CASES for g in GRADES]


def percent_vs_x60(case: str, grade: str) -> float:
    ref = fe_result(case, "X60").burst
    return (fe_result(case, grade).burst - ref) / ref * 100.0


def validation_error(case: str) -> float:
    """FE (X60) vs experimental burst pressure, percent of experimental."""
    exp = DEFECT_CASES[case]["experimental"]
    return (fe_result(case, "X60").burst - exp) / exp * 100.0


# Geometry of the single-defect model (Test 1) used for the code comparison.
TEST1_GEOMETRY = {"D": 508.0, "t": 8.88, "L": 35.0, "depth_ratio": 0.5}
