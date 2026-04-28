import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import math

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="spring_opt (anjnim)",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# GLOBAL STYLE
# ─────────────────────────────────────────────
st.markdown("""
<style>
    /* Base dark theme */
    .stApp { background-color: #0f1117; color: #e2e8f0; }
    section[data-testid="stSidebar"] { background-color: #1a1d27; }
    section[data-testid="stSidebar"] * { color: #e2e8f0 !important; }

    /* Cards */
    .card {
        background: #1e2130;
        border: 1px solid #2d3148;
        border-radius: 10px;
        padding: 20px 24px;
        margin-bottom: 16px;
    }
    .card-title {
        font-size: 11px;
        font-weight: 600;
        letter-spacing: 1.2px;
        text-transform: uppercase;
        color: #64748b;
        margin-bottom: 14px;
    }
    .card-value {
        font-size: 28px;
        font-weight: 700;
        color: #38bdf8;
        line-height: 1.1;
    }
    .card-label {
        font-size: 12px;
        color: #94a3b8;
        margin-top: 4px;
    }

    /* Metric grid */
    .metric-grid {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 12px;
    }
    .metric-box {
        background: #1e2130;
        border: 1px solid #2d3148;
        border-radius: 8px;
        padding: 14px 16px;
    }
    .metric-val {
        font-size: 22px;
        font-weight: 700;
        color: #a78bfa;
    }
    .metric-lbl {
        font-size: 11px;
        color: #64748b;
        margin-top: 3px;
        text-transform: uppercase;
        letter-spacing: 0.8px;
    }

    /* Recommended card accent */
    .rec-card {
        background: linear-gradient(135deg, #1e2130 0%, #1a2540 100%);
        border: 1px solid #3b82f6;
        border-radius: 10px;
        padding: 20px 24px;
        margin-bottom: 16px;
    }

    /* Warning box */
    .warn-box {
        background: #2d1f1f;
        border: 1px solid #ef4444;
        border-radius: 8px;
        padding: 16px 20px;
        color: #fca5a5;
        font-size: 14px;
    }

    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        background-color: #1a1d27;
        border-radius: 8px;
        padding: 4px;
        gap: 4px;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: transparent;
        color: #94a3b8;
        border-radius: 6px;
        font-size: 13px;
        font-weight: 500;
        padding: 8px 18px;
    }
    .stTabs [aria-selected="true"] {
        background-color: #2d3148 !important;
        color: #e2e8f0 !important;
    }

    /* Dataframe */
    .stDataFrame { border-radius: 8px; overflow: hidden; }

    /* Section headers */
    .section-header {
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 1.4px;
        text-transform: uppercase;
        color: #475569;
        padding: 6px 0 10px 0;
        border-bottom: 1px solid #2d3148;
        margin-bottom: 14px;
    }

    h1 { color: #f1f5f9 !important; font-weight: 800 !important; }
    h2 { color: #e2e8f0 !important; font-weight: 700 !important; }
    h3 { color: #cbd5e1 !important; font-weight: 600 !important; }
    p  { color: #94a3b8; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# MATERIAL DATABASE
# ─────────────────────────────────────────────
# ─────────────────────────────────────────────
# SPRING MATERIAL DATABASE (Shigley Style)
# ─────────────────────────────────────────────
MATERIALS = {
    "Music Wire ASTM A228": {
        "G": 81500,
        "Sut": 2300,
        "rho": 7.85e-6,
        "d_list": [0.5,0.8,1.0,1.2,1.4,1.6,1.8,2.0,2.3,2.5,2.8,3.0,3.2,3.5,4.0,4.5,5.0,5.5,6.0,6.5,7.0,8.0,9.0,10.0,11.0,12.0]
    },

    "Hard Drawn ASTM A227": {
        "G": 78500,
        "Sut": 1600,
        "rho": 7.85e-6,
        "d_list": [0.8,1.0,1.2,1.4,1.6,1.8,2.0,2.3,2.5,2.8,3.0,3.5,4.0,4.5,5.0,5.5,6.0,6.5,7.0,8.0,9.0,10.0,11.0,12.0]
    },

    "Oil Tempered ASTM A229": {
        "G": 79000,
        "Sut": 1450,
        "rho": 7.85e-6,
        "d_list": [2.0,2.5,3.0,3.5,4.0,4.5,5.0,5.5,6.0,6.5,7.0,8.0,9.0,10.0,11.0,12.0,13.0,14.0,15.0,16.0]
    },

    "Chrome Vanadium ASTM A232": {
        "G": 79000,
        "Sut": 1800,
        "rho": 7.85e-6,
        "d_list": [2.0,2.5,3.0,3.5,4.0,4.5,5.0,5.5,6.0,6.5,7.0,8.0,9.0,10.0,11.0,12.0,13.0,14.0,15.0,16.0]
    },

    "Stainless Steel 302": {
        "G": 77000,
        "Sut": 1700,
        "rho": 7.90e-6,
        "d_list": [0.5,0.8,1.0,1.2,1.4,1.6,1.8,2.0,2.3,2.5,2.8,3.0,3.5,4.0,4.5,5.0,5.5,6.0,7.0,8.0,9.0,10.0]
    },

    "Phosphor Bronze": {
        "G": 44000,
        "Sut": 900,
        "rho": 8.80e-6,
        "d_list": [0.5,0.8,1.0,1.2,1.4,1.6,1.8,2.0,2.3,2.5,2.8,3.0,3.5,4.0,4.5,5.0,5.5,6.0,7.0,8.0]
    }
}
# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="section-header">Design Requirements</div>', unsafe_allow_html=True)

    D = st.slider("Mean Coil Diameter D (mm)", min_value=80, max_value=200, value=120, step=1)
    Fmax = st.slider("Maximum Load Fmax (N)", min_value=500, max_value=5000, value=1500, step=50)
    k_req = st.slider("Required Spring Rate k_req (N/mm)", min_value=5, max_value=80, value=25, step=1)
    Lf_limit = st.slider("Maximum Free Length Limit Lf_limit (mm)", min_value=150, max_value=800, value=500, step=10)
    FoS_min = st.slider("Minimum Factor of Safety", min_value=1.0, max_value=3.0, value=1.2, step=0.05)

    st.markdown('<div class="section-header" style="margin-top:20px;">Material Selection</div>', unsafe_allow_html=True)

    material_name = st.selectbox("Material", list(MATERIALS.keys()))
    mat = MATERIALS[material_name]
    G = mat["G"]
    Sut = mat["Sut"]
    rho = mat["rho"]
    tau_allow = 0.45 * Sut

    st.markdown(f"""
    <div class="card" style="margin-top:10px;">
        <div class="card-title">Material Properties</div>
        <table style="width:100%;font-size:13px;color:#cbd5e1;border-collapse:collapse;">
            <tr><td style="padding:4px 0;color:#64748b;">G (MPa)</td><td style="text-align:right;color:#38bdf8;">{G:,}</td></tr>
            <tr><td style="padding:4px 0;color:#64748b;">Sut (MPa)</td><td style="text-align:right;color:#38bdf8;">{Sut}</td></tr>
            <tr><td style="padding:4px 0;color:#64748b;">rho (kg/mm3)</td><td style="text-align:right;color:#38bdf8;">{rho:.2e}</td></tr>
            <tr><td style="padding:4px 0;color:#64748b;">tau_allow (MPa)</td><td style="text-align:right;color:#a78bfa;">{tau_allow:.1f}</td></tr>
        </table>
    </div>
    """, unsafe_allow_html=True)

# Material-specific standard wire diameters
try:
    d_values = np.array(mat.get("d_list", [5,6,8,10,12]))
except:
    d_values = np.array([5,6,8,10,12])

Na_values = np.arange(3.0, 15.25, 0.25)
STANDARD_SIZES = list(d_values)

# ─────────────────────────────────────────────
# OPTIMIZATION LOOP
# ─────────────────────────────────────────────
results = []

for d in d_values:
    C = D / d
    K_b = (4 * C + 2) / (4 * C - 3)
    tau_max = (8 * Fmax * D / (math.pi * d**3)) * K_b
    n = tau_allow / tau_max if tau_max > 0 else 0

    # Find Na closest to k_req
    best_Na = None
    best_k_diff = 1e18
    for Na in Na_values:
        k = (G * d**4) / (8 * D**3 * Na)
        diff = abs(k - k_req)
        if diff < best_k_diff:
            best_k_diff = diff
            best_Na = Na

    Na = best_Na
    k = (G * d**4) / (8 * D**3 * Na)
    delta = Fmax / k
    Nt = Na + 2
    Lf = Nt * d + delta + 0.15 * delta
    L_wire = math.pi * D * Nt
    A_wire = math.pi * d**2 / 4
    mass = L_wire * A_wire * rho * 1e6  # convert to grams (rho in kg/mm3 -> g/mm3 * 1000)
    # mass in grams: rho [kg/mm3] * volume [mm3] * 1000 [g/kg]
    mass_g = L_wire * A_wire * rho * 1e6  # grams

    # Constraints
    c1 = 4 <= C <= 12
    c2 = 3 <= Na <= 15
    c3 = n >= FoS_min
    c4 = Lf <= Lf_limit
    c5 = abs(k - k_req) <= 3
    overall_ok = c1 and c2 and c3 and c4 and c5

    results.append({
        "d": d,
        "D": D,
        "C": round(C, 3),
        "Na": round(Na, 2),
        "Nt": round(Nt, 2),
        "k": round(k, 3),
        "tau_max": round(tau_max, 3),
        "n": round(n, 3),
        "Lf": round(Lf, 2),
        "mass_g": round(mass_g, 4),
        "feasible": overall_ok,
        "c_spring_index": c1,
        "c_active_coils": c2,
        "c_fos": c3,
        "c_free_length": c4,
        "c_spring_rate": c5,
    })

df = pd.DataFrame(results)
df_feasible = df[df["feasible"] == True]

# ─────────────────────────────────────────────
# RECOMMENDED DESIGN
# ─────────────────────────────────────────────
has_feasible = not df_feasible.empty

if has_feasible:
    opt_d = df_feasible["d"].min()
    rec_std_d = next((s for s in STANDARD_SIZES if s >= opt_d), STANDARD_SIZES[-1])
    robust_std_d = next((s for s in STANDARD_SIZES if s > rec_std_d), rec_std_d)

    # Get row for recommended standard d (closest feasible)
    rec_row = df[df["d"] == opt_d].iloc[0]
    rec_C = rec_row["C"]
    rec_Na = rec_row["Na"]
    rec_k = rec_row["k"]
    rec_Lf = rec_row["Lf"]
    rec_n = rec_row["n"]
    rec_mass = rec_row["mass_g"]
else:
    opt_d = None
    rec_std_d = None
    robust_std_d = None
    rec_C = rec_Na = rec_k = rec_Lf = rec_n = rec_mass = None

# ─────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────
st.markdown("## Helical Spring: Design Optimization")
st.markdown(
    "<p style='color:#64748b;font-size:14px;margin-top:-10px;margin-bottom:24px;'>"
    "Optimizes helical compression spring geometry using Shigley-based formulas. "
    "Select material and design requirements in the sidebar to explore feasible designs and identify the minimum-weight solution."
    "</p>",
    unsafe_allow_html=True,
)

# ─────────────────────────────────────────────
# TOP SUMMARY
# ─────────────────────────────────────────────
if has_feasible:
    col_left, col_right = st.columns([1, 1.6], gap="large")

    with col_left:
        st.markdown(f"""
        <div class="rec-card">
            <div class="card-title">Recommended Design</div>
            <table style="width:100%;font-size:13px;color:#cbd5e1;border-collapse:collapse;">
                <tr>
                    <td style="padding:6px 0;color:#64748b;">Material</td>
                    <td style="text-align:right;color:#e2e8f0;font-weight:600;">{material_name}</td>
                </tr>
                <tr>
                    <td style="padding:6px 0;color:#64748b;">Optimum Wire Dia. d</td>
                    <td style="text-align:right;color:#38bdf8;font-weight:700;">{opt_d:.1f} mm</td>
                </tr>
                <tr>
                    <td style="padding:6px 0;color:#64748b;">Standard Wire Dia. d</td>
                    <td style="text-align:right;color:#34d399;font-weight:700;">{rec_std_d} mm</td>
                </tr>
                <tr>
                    <td style="padding:6px 0;color:#64748b;">Robust Standard d</td>
                    <td style="text-align:right;color:#a78bfa;">{robust_std_d} mm</td>
                </tr>
                <tr>
                    <td style="padding:6px 0;color:#64748b;">Mass</td>
                    <td style="text-align:right;color:#fbbf24;font-weight:600;">{rec_mass:.2f} g</td>
                </tr>
                <tr>
                    <td style="padding:6px 0;color:#64748b;">Factor of Safety</td>
                    <td style="text-align:right;color:#f87171;font-weight:600;">{rec_n:.3f}</td>
                </tr>
            </table>
        </div>
        """, unsafe_allow_html=True)

    with col_right:
        st.markdown(f"""
        <div class="metric-grid">
            <div class="metric-box">
                <div class="metric-val">{rec_C:.2f}</div>
                <div class="metric-lbl">Spring Index C</div>
            </div>
            <div class="metric-box">
                <div class="metric-val">{rec_Na:.2f}</div>
                <div class="metric-lbl">Active Coils Na</div>
            </div>
            <div class="metric-box">
                <div class="metric-val">{rec_Lf:.1f} mm</div>
                <div class="metric-lbl">Free Length Lf</div>
            </div>
            <div class="metric-box">
                <div class="metric-val">{rec_k:.2f} N/mm</div>
                <div class="metric-lbl">Spring Rate k</div>
            </div>
        </div>
        """, unsafe_allow_html=True)
else:
    st.markdown("""
    <div class="warn-box">
        No feasible spring design found. Adjust constraints or inputs in the sidebar and try again.
    </div>
    """, unsafe_allow_html=True)

st.markdown("<div style='height:24px'></div>", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# PLOTLY THEME HELPER
# ─────────────────────────────────────────────
PLOT_BG = "#0f1117"
PAPER_BG = "#0f1117"
GRID_COLOR = "#1e2130"
AXIS_COLOR = "#475569"
TEXT_COLOR = "#94a3b8"
GREEN = "#22c55e"
RED = "#ef4444"
LINE_COLOR = "#1e293b"
VLINE_COLOR = "#38bdf8"

def base_layout(title_text, xaxis_title, yaxis_title):
    return dict(
        title=dict(text=title_text, font=dict(size=13, color="#e2e8f0"), x=0.01),
        plot_bgcolor=PLOT_BG,
        paper_bgcolor=PAPER_BG,
        font=dict(color=TEXT_COLOR, size=11),
        xaxis=dict(
            title=xaxis_title,
            gridcolor=GRID_COLOR,
            linecolor=AXIS_COLOR,
            tickcolor=AXIS_COLOR,
            title_font=dict(color=TEXT_COLOR),
        ),
        yaxis=dict(
            title=yaxis_title,
            gridcolor=GRID_COLOR,
            linecolor=AXIS_COLOR,
            tickcolor=AXIS_COLOR,
            title_font=dict(color=TEXT_COLOR),
        ),
        margin=dict(l=50, r=20, t=45, b=45),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            bordercolor=GRID_COLOR,
            font=dict(color=TEXT_COLOR, size=10),
        ),
        height=300,
    )

def make_chart(df, y_col, title, yaxis_title, rec_d=None):
    df_f = df[df["feasible"] == True]
    df_i = df[df["feasible"] == False]

    fig = go.Figure()

    # Trend line (all points)
    fig.add_trace(go.Scatter(
        x=df["d"], y=df[y_col],
        mode="lines",
        line=dict(color="#1e293b", width=2),
        name="Trend",
        showlegend=True,
    ))

    # Infeasible
    if len(df_i):
        fig.add_trace(go.Scatter(
            x=df_i["d"], y=df_i[y_col],
            mode="markers",
            marker=dict(color=RED, size=5, opacity=0.7),
            name="Infeasible",
        ))

    # Feasible
    if len(df_f):
        fig.add_trace(go.Scatter(
            x=df_f["d"], y=df_f[y_col],
            mode="markers",
            marker=dict(color=GREEN, size=6, opacity=0.9),
            name="Feasible",
        ))

    # Vertical dashed line at recommended d
    if rec_d is not None:
        fig.add_vline(
            x=rec_d,
            line=dict(color=VLINE_COLOR, width=1.5, dash="dash"),
            annotation_text=f"d={rec_d:.1f}",
            annotation_font=dict(color=VLINE_COLOR, size=10),
            annotation_position="top right",
        )

    fig.update_layout(**base_layout(title, "Wire Diameter d (mm)", yaxis_title))
    return fig

# ─────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "Optimization Graphs",
    "Full Results Table",
    "Final Design Report",
    "Material Properties",
])

# ── TAB 1: GRAPHS ──────────────────────────────
with tab1:
    rec_d_line = opt_d if has_feasible else None

    charts = [
        ("C",       "Spring Index C vs Wire Diameter",       "Spring Index C"),
        ("Na",      "Active Coils Na vs Wire Diameter",       "Active Coils Na"),
        ("n",       "Factor of Safety vs Wire Diameter",      "Factor of Safety n"),
        ("Lf",      "Free Length vs Wire Diameter",           "Free Length Lf (mm)"),
        ("k",       "Spring Rate vs Wire Diameter",           "Spring Rate k (N/mm)"),
        ("mass_g",  "Mass vs Wire Diameter",                  "Mass (g)"),
    ]

    for i in range(0, len(charts), 2):
        c1, c2 = st.columns(2, gap="medium")
        with c1:
            col, title, ylabel = charts[i]
            st.plotly_chart(
                make_chart(df, col, title, ylabel, rec_d_line),
                use_container_width=True,
            )
        if i + 1 < len(charts):
            with c2:
                col, title, ylabel = charts[i + 1]
                st.plotly_chart(
                    make_chart(df, col, title, ylabel, rec_d_line),
                    use_container_width=True,
                )

# ── TAB 2: FULL TABLE ──────────────────────────
with tab2:
    st.markdown("#### All Design Candidates")
    display_df = df[[
        "d", "D", "C", "Na", "Nt", "k", "tau_max", "n", "Lf", "mass_g", "feasible"
    ]].copy()
    display_df.columns = [
        "d (mm)", "D (mm)", "C", "Na", "Nt",
        "k (N/mm)", "tau_max (MPa)", "n (FoS)", "Lf (mm)", "Mass (g)", "Feasible"
    ]

    def highlight_feasible(row):
        color = "background-color: #14291f; color: #22c55e;" if row["Feasible"] else "background-color: #1f1414; color: #ef4444;"
        return [color] * len(row)

    styled = display_df.style.apply(highlight_feasible, axis=1).format({
        "d (mm)": "{:.1f}",
        "D (mm)": "{:.0f}",
        "C": "{:.3f}",
        "Na": "{:.2f}",
        "Nt": "{:.2f}",
        "k (N/mm)": "{:.3f}",
        "tau_max (MPa)": "{:.2f}",
        "n (FoS)": "{:.3f}",
        "Lf (mm)": "{:.2f}",
        "Mass (g)": "{:.4f}",
    })
    st.dataframe(styled, use_container_width=True, height=500)

# ── TAB 3: FINAL DESIGN REPORT ─────────────────
with tab3:
    st.markdown("#### Final Design Report")
    if has_feasible:
        row = df[df["d"] == opt_d].iloc[0]
        Nt_val = row["Nt"]
        delta_val = Fmax / row["k"]
        L_wire_val = math.pi * D * Nt_val

        report_data = {
            "Parameter": [
                "Material",
                "Mean Coil Diameter D",
                "Optimum Wire Diameter d",
                "Recommended Standard d",
                "Robust Standard d",
                "Spring Index C",
                "Active Coils Na",
                "Total Coils Nt",
                "Spring Rate k",
                "Max Shear Stress tau_max",
                "Allowable Shear Stress tau_allow",
                "Factor of Safety n",
                "Deflection delta",
                "Free Length Lf",
                "Wire Length L",
                "Mass",
            ],
            "Value": [
                material_name,
                f"{D} mm",
                f"{opt_d:.1f} mm",
                f"{rec_std_d} mm",
                f"{robust_std_d} mm",
                f"{row['C']:.3f}",
                f"{row['Na']:.2f}",
                f"{Nt_val:.2f}",
                f"{row['k']:.3f} N/mm",
                f"{row['tau_max']:.2f} MPa",
                f"{tau_allow:.2f} MPa",
                f"{row['n']:.3f}",
                f"{delta_val:.2f} mm",
                f"{row['Lf']:.2f} mm",
                f"{L_wire_val:.1f} mm",
                f"{row['mass_g']:.4f} g",
            ],
            "Status": [
                "",
                "Input",
                "Optimized",
                "Commercial",
                "Commercial",
                "4 <= C <= 12" + (" [OK]" if 4 <= row["C"] <= 12 else " [FAIL]"),
                "3 <= Na <= 15" + (" [OK]" if 3 <= row["Na"] <= 15 else " [FAIL]"),
                "",
                f"Target: {k_req} N/mm" + (" [OK]" if abs(row["k"] - k_req) <= 3 else " [WARN]"),
                f"Limit: {tau_allow:.1f} MPa",
                "0.45 * Sut",
                f">= {FoS_min}" + (" [OK]" if row["n"] >= FoS_min else " [FAIL]"),
                "",
                f"Limit: {Lf_limit} mm" + (" [OK]" if row["Lf"] <= Lf_limit else " [FAIL]"),
                "",
                "",
            ],
        }

        report_df = pd.DataFrame(report_data)

        def style_report(row):
            if "[OK]" in str(row["Status"]):
                return ["", "", "color: #22c55e; font-weight: 600;"]
            elif "[FAIL]" in str(row["Status"]):
                return ["", "", "color: #ef4444; font-weight: 600;"]
            elif "[WARN]" in str(row["Status"]):
                return ["", "", "color: #fbbf24; font-weight: 600;"]
            return ["", "", ""]

        styled_report = report_df.style.apply(style_report, axis=1)
        st.dataframe(styled_report, use_container_width=True, hide_index=True, height=560)
    else:
        st.markdown("""
        <div class="warn-box">
            No feasible spring design found. Adjust constraints or inputs in the sidebar.
        </div>
        """, unsafe_allow_html=True)

# ── TAB 4: MATERIAL PROPERTIES ─────────────────
with tab4:
    st.markdown("#### Material Properties")

    mat_table = pd.DataFrame([
        {"Property": "Material Name",                "Value": material_name,          "Unit": ""},
        {"Property": "Shear Modulus G",              "Value": f"{G:,}",               "Unit": "MPa"},
        {"Property": "Ultimate Tensile Strength Sut","Value": f"{Sut}",               "Unit": "MPa"},
        {"Property": "Density rho",                  "Value": f"{rho:.3e}",           "Unit": "kg/mm3"},
        {"Property": "Allowable Shear Stress",       "Value": f"{tau_allow:.2f}",     "Unit": "MPa"},
        {"Property": "tau_allow formula",            "Value": "0.45 x Sut",           "Unit": ""},
    ])

    st.dataframe(mat_table, use_container_width=True, hide_index=True)

    st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)
    st.markdown("#### All Materials Reference")

    all_mat_rows = []
    for name, props in MATERIALS.items():
        all_mat_rows.append({
            "Material": name,
            "G (MPa)": f"{props['G']:,}",
            "Sut (MPa)": props["Sut"],
            "rho (kg/mm3)": f"{props['rho']:.3e}",
            "tau_allow (MPa)": f"{0.45 * props['Sut']:.1f}",
        })

    all_mat_df = pd.DataFrame(all_mat_rows)

    def highlight_selected(row):
        if row["Material"] == material_name:
            return ["background-color: #1a2540; color: #38bdf8; font-weight: 600;"] * len(row)
        return [""] * len(row)

    st.dataframe(
        all_mat_df.style.apply(highlight_selected, axis=1),
        use_container_width=True,
        hide_index=True,
    )
