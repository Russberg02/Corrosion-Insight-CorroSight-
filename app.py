"""CorroSight - Pipeline Corrosion Insight.

A simple calculating tool for burst pressure of corroded pipelines:
  1. Code assessment (ASME B31G, Modified B31G, DNV-RP-F101, PCORRC)
  2. FE results database from the FYP ANSYS parametric study
  3. Code vs FE comparison (single-defect model)
No machine learning is used anywhere in this app.
"""
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

import corrosight_core as cc

PRIMARY, SECONDARY, ACCENT, WARNING = "#2E86AB", "#5C6B73", "#F18F01", "#C73E1D"
GRADE_COLORS = {"X52": "#5C6B73", "X60": "#2E86AB", "X65": "#F18F01", "X80": "#C73E1D"}

st.set_page_config(page_title="CorroSight", page_icon="🛢️", layout="wide")

st.title("CorroSight - Pipeline Corrosion Insight")
st.caption(
    "Final Year Project: Role of Surface Corrosion Geometry in Governing Failure "
    "Limits of Subsea Oil and Gas Pipelines. Calculating tool only - no machine learning."
)

tab_code, tab_fe, tab_cmp, tab_about = st.tabs(
    ["Code assessment", "FE results (ANSYS)", "Code vs FE", "About & limits"]
)

# ---------------------------------------------------------------- Code tab
with tab_code:
    st.subheader("Burst pressure by design code")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**Pipe**")
        grade = st.selectbox("Grade preset", list(cc.GRADE_PRESETS) + ["Custom"], index=2)
        preset = cc.GRADE_PRESETS.get(grade, {"smys": 450.0, "smts": 535.0})
        D = st.number_input("Outside diameter D (mm)", 50.0, 2000.0, 508.0, 1.0)
        t = st.number_input("Wall thickness t (mm)", 2.0, 60.0, 8.88, 0.01)
        smys = st.number_input("SMYS (MPa)", 100.0, 1000.0, float(preset["smys"]), 1.0)
        smts = st.number_input("SMTS / UTS (MPa)", 100.0, 1200.0, float(preset["smts"]), 1.0)
    with c2:
        st.markdown("**Defect**")
        d = st.number_input("Depth d (mm)", 0.0, float(t) - 0.01, min(4.44, t - 0.01), 0.01)
        L = st.number_input("Axial length L (mm)", 0.0, 1000.0, 35.0, 1.0)
        st.metric("d/t", f"{d / t:.2f}")
        if d / t > cc.MAX_DEPTH_RATIO:
            st.warning("d/t above 0.80: outside the validity range of these codes.")
    with c3:
        st.markdown("**Operation**")
        p_op = st.number_input("Operating pressure (MPa)", 0.0, 60.0, 10.0, 0.1)
        df = st.number_input("Design factor", 0.3, 1.0, 0.72, 0.01)
        sf = st.number_input("DNV strength factor on SMTS", 0.5, 1.0, 1.0, 0.01,
                             help="1.0 uses SMTS as entered.")

    pres = cc.all_code_pressures(D, t, d, L, smys, smts, sf)
    rows = []
    for name, p in pres.items():
        row = {"Method": name, "Burst pressure (MPa)": round(p, 2)}
        if not name.startswith("Intact"):
            row["Safe pressure (MPa)"] = round(df * p, 2)
            e = cc.erf(p_op, p, df)
            row["ERF"] = round(e, 2)
            row["Status"] = "Acceptable" if e < 1 else "Repair / reduce pressure"
        rows.append(row)
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    st.caption("ERF = operating pressure / (design factor x burst pressure); ERF < 1 is acceptable.")

    fig, ax = plt.subplots(figsize=(7, 3.2))
    codes = {k: v for k, v in pres.items() if not k.startswith("Intact")}
    ax.barh(list(codes), list(codes.values()), color=PRIMARY)
    ax.axvline(pres["Intact pipe (Barlow, UTS)"], color=SECONDARY, ls="--", label="Intact (Barlow)")
    ax.axvline(p_op, color=WARNING, ls=":", label="Operating pressure")
    ax.set_xlabel("Burst pressure (MPa)")
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    st.pyplot(fig)

    with st.expander("Optional: corrosion growth projection (linear rates)"):
        g1, g2, g3 = st.columns(3)
        dr = g1.number_input("Depth growth (mm/yr)", 0.0, 5.0, 0.30, 0.05)
        lr = g2.number_input("Length growth (mm/yr)", 0.0, 50.0, 1.0, 0.5)
        yrs = g3.number_input("Years", 1, 50, 10, 1)
        proj = pd.DataFrame(cc.growth_projection(D, t, d, L, smys, smts, p_op, dr, lr, yrs, df, sf))
        st.dataframe(proj.round(2), use_container_width=True, hide_index=True)
        fig2, ax2 = plt.subplots(figsize=(7, 2.8))
        ax2.plot(proj["Year"], proj["ERF"], color=ACCENT, marker="o")
        ax2.axhline(1.0, color=WARNING, ls="--")
        ax2.set_xlabel("Years from inspection")
        ax2.set_ylabel("ERF (governing code)")
        ax2.spines[["top", "right"]].set_visible(False)
        st.pyplot(fig2)

# ---------------------------------------------------------------- FE tab
with tab_fe:
    st.subheader("Finite-element burst pressures (X52, X60, X65, X80)")
    st.caption("3D nonlinear elastic-plastic ANSYS model validated on X60 against "
               "Al-Owaisi et al. (2018). Burst pressure = max load x last converged time.")
    table = pd.DataFrame([{
        "Defect case": r.case, "Grade": r.grade, "Wall t (mm)": r.wall,
        "Yield (MPa)": r.yield_mpa, "True UTS (MPa)": r.true_uts_mpa,
        "FE burst (MPa)": r.burst,
        "vs X60 (%)": round(cc.percent_vs_x60(r.case, r.grade), 1),
    } for r in cc.fe_table()])
    st.dataframe(table, use_container_width=True, hide_index=True)

    fig3, ax3 = plt.subplots(figsize=(8, 3.6))
    cases = list(cc.DEFECT_CASES)
    w = 0.2
    for i, gname in enumerate(cc.GRADES):
        vals = [cc.fe_result(c, gname).burst for c in cases]
        xs = [j + (i - 1.5) * w for j in range(len(cases))]
        ax3.bar(xs, vals, w, label=gname, color=GRADE_COLORS[gname])
    ax3.set_xticks(range(len(cases)))
    ax3.set_xticklabels([c.replace(" (", "\n(") for c in cases], fontsize=8)
    ax3.set_ylabel("Burst pressure (MPa)")
    ax3.legend(frameon=False, ncol=4, fontsize=8)
    ax3.spines[["top", "right"]].set_visible(False)
    st.pyplot(fig3)
    st.caption("Compare grades within one defect case only; wall thickness differs between cases.")

    st.markdown("**Validation (X60): experimental vs FE**")
    st.dataframe(pd.DataFrame([{
        "Case": c, "Experimental (MPa)": cc.DEFECT_CASES[c]["experimental"],
        "FE (MPa)": cc.fe_result(c, "X60").burst,
        "Error (%)": round(cc.validation_error(c), 1),
    } for c in cases]), use_container_width=True, hide_index=True)

# ---------------------------------------------------------------- Compare tab
with tab_cmp:
    st.subheader("Code predictions vs FE (single defect, Test 1)")
    g = cc.TEST1_GEOMETRY
    Dg, tg, Lg = g["D"], g["t"], g["L"]
    dg = g["depth_ratio"] * tg
    st.caption(f"D = {Dg} mm, t = {tg} mm, defect {Lg:.0f} mm long, d = {dg:.2f} mm (d/t = 0.5). "
               "Codes use the FE material inputs (yield, true UTS) so the comparison is like-for-like.")
    comp_rows = []
    for gname in cc.GRADES:
        r = cc.fe_result("Single defect (Test 1)", gname)
        p = cc.all_code_pressures(Dg, tg, dg, Lg, r.yield_mpa, r.true_uts_mpa)
        row = {"Grade": gname, "FE (MPa)": r.burst}
        for m in ["ASME B31G (original)", "ASME B31G (modified)", "DNV-RP-F101 (Part B)", "PCORRC"]:
            row[m] = round(p[m], 2)
        comp_rows.append(row)
    cdf = pd.DataFrame(comp_rows)
    st.dataframe(cdf, use_container_width=True, hide_index=True)
    fig4, ax4 = plt.subplots(figsize=(8, 3.6))
    ax4.plot(cdf["Grade"], cdf["FE (MPa)"], "k-o", lw=2.5, label="FE (ANSYS)")
    for m, col in zip(cdf.columns[2:], [SECONDARY, PRIMARY, ACCENT, WARNING]):
        ax4.plot(cdf["Grade"], cdf[m], "--s", color=col, label=m)
    ax4.set_ylabel("Burst pressure (MPa)")
    ax4.legend(frameon=False, fontsize=8)
    ax4.spines[["top", "right"]].set_visible(False)
    st.pyplot(fig4)
    st.info("Pair-defect cases (Tests 5 and 7) are not compared with the codes because the codes "
            "cover single defects; interaction rules are outside this tool.")

# ---------------------------------------------------------------- About tab
with tab_about:
    st.subheader("About and limits")
    st.markdown(
        """
- **Scope:** burst pressure of corroded steel pipe under internal pressure. Calculator only; no ML.
- **Codes:** original and modified ASME B31G, DNV-RP-F101 Part B (single defect), PCORRC.
  Valid roughly for d/t up to 0.80. Spacing/interaction rules are not implemented.
- **FE database:** 12 ANSYS cases (3 defect geometries x 4 grades). X60 validated against
  experiment (errors -4.6%, -2.7%, -1.4%). X52, X65, X80 use the same model with their own
  material inputs, so they are not separately validated.
- **Data caveat:** the X60 pipe in the validation tests is stronger than nominal X60/X65 on some
  cases, so grade ordering in the FE table follows the actual material inputs shown.
- **Author:** Russell Spielberg Richard Liangson (UiTM). Supervisor: Dr. Adel Aldhahebi.
"""
    )
