"""
Tactico: Unsupervised Football Tactical Discovery & Game-Theoretic Engine
Streamlit Web Application (app.py)

Interactive six-tab analytics engine:
1. Team & Season Tactical Profiler (GMM Soft-Clustering, Polar Radar, Historical Trends)
2. Tactical Clash Payoff Matrix & Model Selection (6x6 Clash Heatmaps, BIC Curve, Tier 2 ARI Validation)
3. Tactical Sandbox & Counter-Strategy Optimizer (Live SLSQP Solvers & Tactical Reports)
4. Pitch Dynamics & Spatial Mechanics (High-Resolution mplsoccer Pitch Visualizations & Tactical Context)
5. Tactical Archetype Taxonomy & Case Studies (Football-Centric Domain Breakdown with Real Examples)
6. Methodological Pillars & Metrics Dictionary (Rigorous Mathematical Definitions & Practical Meanings)
"""

import os
import json
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import matplotlib.pyplot as plt
import joblib
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import percentileofscore
from mplsoccer import Pitch

# -------------------------------------------------------------
# APP CONFIGURATION & STYLING
# -------------------------------------------------------------
st.set_page_config(
    page_title="Tactico: Unsupervised Tactical Discovery",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded"
)

# Professional dark modern UI styling (zero emojis, clean typography)
st.markdown("""
<style>
    /* Hide Deploy button and Streamlit header actions */
    .stDeployButton, .stAppDeployButton, header [data-testid="stHeaderActionElements"], [data-testid="stToolbarActions"], #MainMenu > div:first-child {
        display: none !important;
    }
    .main { background-color: #0d1117; color: #c9d1d9; }
    .stTabs [data-baseweb="tab-list"] { gap: 8px; }
    .stTabs [data-baseweb="tab"] {
        height: 46px;
        background-color: #161b22;
        border-radius: 6px 6px 0px 0px;
        color: #8b949e;
        font-weight: 600;
        border: 1px solid #30363d;
        border-bottom: none;
        padding-left: 14px;
        padding-right: 14px;
    }
    .stTabs [aria-selected="true"] {
        background-color: #21262d !important;
        color: #58a6ff !important;
        border-top: 3px solid #388bfd !important;
    }
    .metric-card {
        background: linear-gradient(135deg, #161b22 0%, #21262d 100%);
        border: 1px solid #30363d;
        border-radius: 10px;
        padding: 16px;
        text-align: center;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.3);
    }
    .metric-val { font-size: 26px; font-weight: 700; color: #58a6ff; }
    .metric-label { font-size: 12px; color: #8b949e; text-transform: uppercase; letter-spacing: 0.5px; margin-bottom: 4px; }
    .metric-sub { font-size: 11px; color: #6e7681; margin-top: 4px; }
    .info-box {
        background-color: #161b22;
        border: 1px solid #30363d;
        border-left: 4px solid #388bfd;
        border-radius: 6px;
        padding: 12px 16px;
        margin-top: 10px;
        margin-bottom: 15px;
        font-size: 13.5px;
        line-height: 1.5;
        color: #c9d1d9;
    }
    .archetype-card {
        background-color: #161b22;
        border: 1px solid #30363d;
        border-radius: 8px;
        padding: 16px;
        margin-bottom: 16px;
    }
</style>
""", unsafe_allow_html=True)

BASE_DIR = os.path.abspath(os.path.dirname(__file__))

CORE_FEATURES = [
    'turnover_displacement', 'pressure_density_5s', 'ppda_gradient',
    'convex_hull_area', 'pass_angular_entropy', 'horizontal_asymmetry',
    'verticality_velocity', 'zone14_occupancy', 'third_man_runs',
    'level_state_ratio', 'defensive_composure_delta', 'structural_entropy_delta'
]

STRUCTURAL_SLIDERS = [
    'turnover_displacement', 'convex_hull_area', 'horizontal_asymmetry', 'third_man_runs'
]

# Feasible empirical bounds from 5th to 95th percentiles of 5,302 matches:
STRUCTURAL_BOUNDS = {
    'turnover_displacement': (19.2, 30.2),
    'convex_hull_area': (667.9, 1104.1),
    'horizontal_asymmetry': (21.4, 25.4),
    'third_man_runs': (1.4, 5.3)
}

# -------------------------------------------------------------
# DATA & MODEL LOADING WITH CACHING
# -------------------------------------------------------------
@st.cache_data
def load_datasets():
    df_tactical = pd.read_csv(os.path.join(BASE_DIR, "tactical_profiles_clustered.csv"))
    df_matches = pd.read_csv(os.path.join(BASE_DIR, "mens_matches_index.csv"))
    df_bic = pd.read_csv(os.path.join(BASE_DIR, "bic_scores.csv"))
    df_matchup = pd.read_csv(os.path.join(BASE_DIR, "matchup_matrix.csv"))
    
    with open(os.path.join(BASE_DIR, "cluster_metadata.json"), "r", encoding="utf-8") as f:
        cluster_meta = json.load(f)
        
    with open(os.path.join(BASE_DIR, "validation_metrics.json"), "r", encoding="utf-8") as f:
        val_metrics = json.load(f)
        
    team_presets = {}
    preset_path = os.path.join(BASE_DIR, "team_presets.json")
    if os.path.exists(preset_path):
        with open(preset_path, "r", encoding="utf-8") as f:
            team_presets = json.load(f)

    sample_meta = []
    meta_path = os.path.join(BASE_DIR, "sample_matches", "matches_metadata.json")
    if os.path.exists(meta_path):
        with open(meta_path, "r", encoding="utf-8") as f:
            sample_meta = json.load(f)

    return df_tactical, df_matches, df_bic, df_matchup, cluster_meta, val_metrics, team_presets, sample_meta

@st.cache_resource
def load_models():
    reg_package = joblib.load(os.path.join(BASE_DIR, "dominance_regressor.joblib"))
    scaler = joblib.load(os.path.join(BASE_DIR, "scaler.joblib"))
    gmm = joblib.load(os.path.join(BASE_DIR, "gmm_model.joblib"))
    return reg_package, scaler, gmm

df_tactical, df_matches, df_bic, df_matchup, cluster_meta, val_metrics, team_presets, sample_meta = load_datasets()
reg_package, scaler, gmm = load_models()
payoff_matrix_M = df_matchup.pivot(index='cluster_a', columns='cluster_b', values='mean_delta_nsxg').values

ridge = reg_package['model']
scaler_reg = reg_package['scaler']
k_sig = reg_package['calibrated_sigmoid_k']
sigma_res = reg_package['residual_std']

k_opt = reg_package['k_optimal']
raw_archetype_names = reg_package['archetype_names']
archetype_names = {int(k): v for k, v in raw_archetype_names.items()}
for k, v in raw_archetype_names.items():
    archetype_names[str(k)] = v

color_palette = ["#ef4444", "#f97316", "#eab308", "#10b981", "#06b6d4", "#8b5cf6"]

# -------------------------------------------------------------
# SIDEBAR NAVIGATION & OVERVIEW
# -------------------------------------------------------------
st.sidebar.title("Tactico Engine")
st.sidebar.caption("Unsupervised Discovery of Dynamic Tactical Archetypes in Men's Professional Football")
st.sidebar.markdown("---")
st.sidebar.markdown(f"""
**Corpus Architecture:**
- **Analyzed Matches:** 2,651 Men's Matches
- **Team-Match Observations:** 5,302
- **Discovered Archetypes ($K^*$):** {k_opt}
- **Tier 2 Tracking Validation (ARI):** {val_metrics['adjusted_rand_index']:.4f}
- **Normalized Mutual Info (NMI):** {val_metrics['normalized_mutual_info']:.4f}
""")
st.sidebar.markdown("---")
st.sidebar.markdown("""
**Methodology Overview:**
1. Extract 12 spatio-temporal micro-event metrics across 4 behavioral pillars.
2. Unsupervised soft-clustering via Gaussian Mixture Models (BIC model selection).
3. Ground-truth validation using StatsBomb 360-degree freeze-frame tracking.
4. Game-theoretic clash matrix & L2-regularized hybrid counter-strategy optimizer.
""")
st.sidebar.markdown("---")
st.sidebar.markdown("""
**Data Attribution & Licensing:**  
Data provided by **StatsBomb Open Data** under the [Open Data Commons Attribution License (ODC-By v1.0)](https://github.com/statsbomb/open-data). Spatio-temporal micro-events and 360-degree freeze-frame player tracking are sourced from official StatsBomb open repositories.
""")

# Six dedicated tabs
tabs = st.tabs([
    "Tab 1: Team & Season Profiler",
    "Tab 2: Clash Payoff Matrix & Validation",
    "Tab 3: Tactical Sandbox & Counter Optimizer",
    "Tab 4: Pitch Dynamics & Spatial Mechanics",
    "Tab 5: Archetype Taxonomy & Case Studies",
    "Tab 6: Methodological Pillars & Metrics Dictionary"
])

# =============================================================
# TAB 1: TEAM & SEASON PROFILER
# =============================================================
with tabs[0]:
    st.subheader("Team & Season Tactical Profiler")
    st.markdown(
        "Deconstruct any elite team-season into continuous probabilistic mixtures of the 6 discovered archetypes. "
        "Unlike rigid categorical labels, this probabilistic soft-clustering models how tactical systems adapt across phases of play."
    )

    col_c1, col_c2, col_c3 = st.columns(3)
    with col_c1:
        comps = sorted(df_tactical['competition_name'].unique())
        default_comp_idx = comps.index("Champions League") if "Champions League" in comps else 0
        sel_comp = st.selectbox("Select Competition", comps, index=default_comp_idx)
    with col_c2:
        seasons = sorted(df_tactical[df_tactical['competition_name'] == sel_comp]['season_name'].unique())
        sel_season = st.selectbox("Select Season", seasons)
    with col_c3:
        teams = sorted(df_tactical[(df_tactical['competition_name'] == sel_comp) & (df_tactical['season_name'] == sel_season)]['team_name'].unique())
        default_team_idx = teams.index("Barcelona") if "Barcelona" in teams else 0
        sel_team = st.selectbox("Select Team", teams, index=default_team_idx)

    team_matches = df_tactical[
        (df_tactical['competition_name'] == sel_comp) &
        (df_tactical['season_name'] == sel_season) &
        (df_tactical['team_name'] == sel_team)
    ]

    if not team_matches.empty:
        n_m = len(team_matches)
        mean_dnsxg = team_matches['delta_nsxg'].mean()
        mean_tilt = team_matches['field_tilt'].mean()
        dom_cluster_id = team_matches['dominant_cluster'].mode()[0]
        dom_name = archetype_names[str(dom_cluster_id)]

        mcol1, mcol2, mcol3, mcol4 = st.columns(4)
        with mcol1:
            st.markdown(f"<div class='metric-card'><div class='metric-label'>Matches Analyzed</div><div class='metric-val'>{n_m}</div><div class='metric-sub'>Official match sample</div></div>", unsafe_allow_html=True)
        with mcol2:
            st.markdown(f"<div class='metric-card'><div class='metric-label'>Dominant Archetype</div><div class='metric-val' style='font-size:17px;'>{dom_name}</div><div class='metric-sub'>Most frequent primary style</div></div>", unsafe_allow_html=True)
        with mcol3:
            st.markdown(f"<div class='metric-card'><div class='metric-label'>Mean Delta nsxG</div><div class='metric-val'>{mean_dnsxg:+.2f}</div><div class='metric-sub'>Net non-shot threat differential</div></div>", unsafe_allow_html=True)
        with mcol4:
            st.markdown(f"<div class='metric-card'><div class='metric-label'>Mean Field Tilt</div><div class='metric-val'>{mean_tilt*100:.1f}%</div><div class='metric-sub'>Final-third territorial share</div></div>", unsafe_allow_html=True)

        st.markdown("""
        <div class='info-box'>
            <b>Football Interpretation:</b><br>
            • <b>Delta nsxG (Non-Shot Expected Goal Differential):</b> Measures the net territorial threat a team generates into dangerous areas (via passes, crosses, and carries) minus the threat they concede, excluding direct shot attempts. A positive value indicates sustained offensive dominance.<br>
            • <b>Field Tilt:</b> The proportion of final-third passes belonging to this team. Values above 50% indicate that the team consistently pins opponents into their own defensive third.
        </div>
        """, unsafe_allow_html=True)

        col_viz1, col_viz2 = st.columns([3, 2])
        
        prob_means = [team_matches[f'prob_cluster_{k}'].mean() for k in range(k_opt)]
        with col_viz1:
            st.markdown("##### Probabilistic Tactical Philosophy Mix")
            fig_bar = go.Figure()
            for k in range(k_opt):
                fig_bar.add_trace(go.Bar(
                    name=archetype_names[str(k)],
                    y=[f"{sel_team} ({sel_season})"],
                    x=[prob_means[k] * 100],
                    orientation='h',
                    marker_color=color_palette[k],
                    hovertemplate=f"<b>{archetype_names[str(k)]}</b>: %{{x:.1f}}%<extra></extra>"
                ))
            fig_bar.update_layout(
                barmode='stack',
                template="plotly_dark",
                height=180,
                margin=dict(l=20, r=20, t=20, b=20),
                xaxis=dict(title="Probability Share (%)", range=[0, 100]),
                legend=dict(orientation="h", yanchor="bottom", y=-0.8, xanchor="center", x=0.5)
            )
            st.plotly_chart(fig_bar, use_container_width=True)

            # Polar / Radar Chart
            fig_radar = go.Figure()
            fig_radar.add_trace(go.Scatterpolar(
                r=prob_means + [prob_means[0]],
                theta=[archetype_names[str(k)] for k in range(k_opt)] + [archetype_names["0"]],
                fill='toself',
                fillcolor='rgba(56, 139, 253, 0.3)',
                line=dict(color='#58a6ff', width=2),
                name=sel_team
            ))
            fig_radar.update_layout(
                template="plotly_dark",
                height=320,
                margin=dict(l=40, r=40, t=30, b=30),
                polar=dict(radialaxis=dict(visible=True, range=[0, max(max(prob_means)*1.2, 0.4)]))
            )
            st.plotly_chart(fig_radar, use_container_width=True)

            st.caption(
                "Figure 1: Continuous Tactical Footprint. Rather than forcing a team into a single category, "
                "the radar illustrates the mixture of styles deployed. A team may show 50% Dynamic Buildup while retaining "
                "25% High-Pressing and 25% Vertical Transition capabilities depending on game state."
            )

        with col_viz2:
            st.markdown("##### Core Metric Percentiles vs. 5,302 Elite Baseline")
            pct_records = []
            for feat in CORE_FEATURES:
                t_val = team_matches[feat].mean()
                pop_vals = df_tactical[feat].values
                pct = percentileofscore(pop_vals, t_val)
                pct_records.append({'Feature': feat.replace('_', ' ').title(), 'Value': t_val, 'Percentile': pct})
            df_pct = pd.DataFrame(pct_records)

            fig_pct = go.Figure(go.Bar(
                x=df_pct['Percentile'],
                y=df_pct['Feature'],
                orientation='h',
                marker=dict(
                    color=df_pct['Percentile'],
                    colorscale='Tealgrn',
                    cmin=0, cmax=100
                ),
                text=[f"{p:.0f}th" for p in df_pct['Percentile']],
                textposition='inside'
            ))
            fig_pct.update_layout(
                template="plotly_dark",
                height=520,
                margin=dict(l=20, r=20, t=20, b=20),
                xaxis=dict(title="Percentile Rank (%) Relative to All Men's Professional Matches", range=[0, 100]),
                yaxis=dict(autorange="reversed")
            )
            st.plotly_chart(fig_pct, use_container_width=True)

            st.caption(
                "Figure 2: Percentile Rankings across the 12 core tactical dimensions. "
                "Values near the 100th percentile represent elite execution in that metric across modern men's football."
            )

        # Longitudinal Trend if team appears in multiple seasons
        season_grouped = df_tactical[df_tactical['team_name'] == sel_team].groupby('season_name').agg({
            'delta_nsxg': 'mean',
            'field_tilt': 'mean',
            'prob_cluster_5': 'mean',
            'prob_cluster_1': 'mean'
        }).reset_index()

        if len(season_grouped) > 1:
            st.markdown("---")
            st.markdown(f"##### Longitudinal Tactical Evolution: {sel_team} across {len(season_grouped)} Seasons")
            fig_trend = go.Figure()
            fig_trend.add_trace(go.Scatter(x=season_grouped['season_name'], y=season_grouped['delta_nsxg'], mode='lines+markers', name='Mean Delta nsxG', line=dict(color='#10b981', width=3)))
            fig_trend.add_trace(go.Scatter(x=season_grouped['season_name'], y=season_grouped['prob_cluster_5']*10, mode='lines+markers', name='High-Pressing Share (x10)', line=dict(color='#8b5cf6', width=2, dash='dot')))
            fig_trend.update_layout(
                template="plotly_dark",
                height=280,
                margin=dict(l=20, r=20, t=20, b=20),
                xaxis_title="Season",
                yaxis_title="Metric Level"
            )
            st.plotly_chart(fig_trend, use_container_width=True)
            st.caption(
                "Figure 3: Historical tactical trajectory illustrating how dominant pressing intensity and net threat output shifted across managerial eras."
            )

# =============================================================
# TAB 2: CLASH PAYOFF MATRIX & MODEL SELECTION
# =============================================================
with tabs[1]:
    st.subheader("The 'Tactical Rock-Paper-Scissors' Clash Payoff Matrix")
    st.markdown(
        "Empirical head-to-head interactions across 5,302 team-matches quantifying how opposing tactical philosophies counter one another."
    )

    col_mat1, col_mat2 = st.columns([3, 2])
    with col_mat1:
        metric_choice = st.radio("Payoff Metric Displayed", ["Expected Delta nsxG (Structural Dominance)", "Field Tilt % (Territorial Dominance)"], horizontal=True)
        val_col = 'mean_delta_nsxg' if "nsxG" in metric_choice else 'mean_field_tilt'
        pivot_data = df_matchup.pivot(index='archetype_a', columns='archetype_b', values=val_col)
        
        if val_col == 'mean_field_tilt':
            text_vals = (pivot_data * 100).round(1).astype(str) + "%"
            c_scale = 'Blues'
        else:
            text_vals = pivot_data.round(2).astype(str)
            c_scale = 'RdBu'

        fig_heat = go.Figure(data=go.Heatmap(
            z=pivot_data.values,
            x=[archetype_names[str(k)] for k in range(k_opt)],
            y=[archetype_names[str(k)] for k in range(k_opt)],
            text=text_vals.values,
            texttemplate="%{text}",
            colorscale=c_scale,
            colorbar=dict(title="Payoff Value"),
            hovertemplate="<b>Team A (Row):</b> %{y}<br><b>Team B (Col):</b> %{x}<br><b>Expected Payoff:</b> %{z:.3f}<extra></extra>"
        ))
        fig_heat.update_layout(
            template="plotly_dark",
            height=500,
            margin=dict(l=40, r=40, t=30, b=40),
            xaxis_title="Opponent Tactical Setup (Team B)",
            yaxis_title="Team A Tactical Setup",
            xaxis=dict(tickangle=-30)
        )
        st.plotly_chart(fig_heat, use_container_width=True)

        st.markdown("""
        <div class='info-box'>
            <b>Tactical Insights from the Clash Matrix:</b><br>
            • <b>Vertical Transition counters High-Pressing Positional Play:</b> When facing an aggressive high press, direct counter-attacking systems generate an average <b>+0.75 Delta nsxG</b> payoff. Bypassing the initial counter-press releases vertical attackers into vacated defensive depth.<br>
            • <b>High-Pressing Positional Play suffocates Low-Block Defenses:</b> When Low Blocks sit deep, high-pressing teams establish over <b>65% Field Tilt</b>, pinning the opposition in their defensive penalty area.<br>
            • <b>Low-Block Compact Defense neutralizes Reactive Trailing:</b> Disorganized, stretched attacks struggle to break down deep compact structures, yielding negative threat differentials for the chasing side.
        </div>
        """, unsafe_allow_html=True)

    with col_mat2:
        st.markdown("##### BIC Model Selection & Tier 2 Validation")
        fig_bic = go.Figure()
        fig_bic.add_trace(go.Scatter(x=df_bic['k'], y=df_bic['bic'], mode='lines+markers', name='BIC Score', line=dict(color='#58a6ff', width=3)))
        fig_bic.add_annotation(x=6, y=df_bic[df_bic['k']==6]['bic'].values[0], text="Global Min (K*=6)", showarrow=True, arrowhead=2, arrowcolor="#ef4444", font=dict(color="#ef4444"))
        fig_bic.update_layout(
            template="plotly_dark",
            height=260,
            margin=dict(l=20, r=20, t=30, b=20),
            xaxis=dict(title="Cluster Count K", tickmode='linear', tick0=2, dtick=1),
            yaxis=dict(title="BIC Score")
        )
        st.plotly_chart(fig_bic, use_container_width=True)

        st.markdown("""
        <div style='font-size:12.5px; color:#8b949e; margin-bottom:12px;'>
            <b>Bayesian Information Criterion (BIC):</b> Evaluates candidate Gaussian Mixture Models across K in {2...8}. 
            BIC penalizes excessive parameters to prevent overfitting. The global minimum at K*=6 indicates that 6 tactical archetypes 
            optimally explain elite men's football without redundant complexity.
        </div>
        """, unsafe_allow_html=True)

        st.markdown(f"""
        <div class='metric-card' style='text-align:left; font-size:13px; line-height:1.6;'>
            <span style='color:#58a6ff; font-weight:700;'>Tier 1 vs. Tier 2 Spatial Tracking Validation</span><br>
            • <b>Adjusted Rand Index (ARI):</b> <span style='color:#10b981; font-weight:700;'>{val_metrics['adjusted_rand_index']:.4f}</span><br>
            • <b>Normalized Mutual Info (NMI):</b> <span style='color:#10b981; font-weight:700;'>{val_metrics['normalized_mutual_info']:.4f}</span><br>
            • <b>Validation Sample Size:</b> {val_metrics['n_eval_samples']} matches with StatsBomb 360 tracking.<br>
            <i>Methodological Takeaway: High cluster concordance demonstrates that Tier 1 mathematical event proxies (Convex Hulls and PPDA Gradients) 
            reliably capture true off-ball freeze-frame positioning, validating the framework across standard event data.</i>
        </div>
        """, unsafe_allow_html=True)

# =============================================================
# TAB 3: TACTICAL SANDBOX & CONSTRAINED OPTIMIZER
# =============================================================
with tabs[2]:
    st.subheader("Interactive Tactical Sandbox & Counter Optimizer")
    st.markdown(
        "Simulate hypothetical match-ups between custom tactical setups. Adjust philosophy mixes and structural metrics, "
        "or compute mathematically optimal counter-strategies via Sequential Least Squares Programming (SLSQP)."
    )

    # Initialize session state for Team A widgets if not set
    if "a_w_0" not in st.session_state:
        st.session_state.a_w_0 = 16.6
        st.session_state.a_w_1 = 16.7
        st.session_state.a_w_2 = 16.7
        st.session_state.a_w_3 = 16.6
        st.session_state.a_w_4 = 16.7
        st.session_state.a_w_5 = 16.7
        st.session_state.a_s_turnover = 24.2
        st.session_state.a_s_hull = 866.8
        st.session_state.a_s_asym = 23.6
        st.session_state.a_s_third = 3.0

    # Initialize session state for Team B widgets if not set
    if "b_w_0" not in st.session_state:
        st.session_state.b_w_0 = 0.0
        st.session_state.b_w_1 = 0.0
        st.session_state.b_w_2 = 0.0
        st.session_state.b_w_3 = 0.0
        st.session_state.b_w_4 = 0.0
        st.session_state.b_w_5 = 100.0
        st.session_state.b_s_turnover = 22.5
        st.session_state.b_s_hull = 900.0
        st.session_state.b_s_asym = 24.0
        st.session_state.b_s_third = 3.2

    # Tactical Realism & Hybrid Penalty Slider
    col_lam1, col_lam2 = st.columns([3, 2])
    with col_lam1:
        lam_val = st.slider(
            "Tactical Hybrid Realism Penalty (λ)",
            min_value=0.0,
            max_value=1.5,
            value=float(st.session_state.get('hybrid_lambda', 0.35)),
            step=0.05,
            help="Controls the L2 simplex concentration penalty (λ * ||w_A||_2^2) over the probability simplex. λ = 0 yields pure game-theoretic corner solutions (100% single archetype) while λ > 0 penalizes extreme specialization and produces realistic multi-archetype hybrid blends.",
            key="hybrid_lambda"
        )
    with col_lam2:
        st.markdown(f"""
        <div style='background:#161b22; border:1px solid #30363d; border-radius:6px; padding:10px 14px; font-size:12.5px; color:#8b949e; margin-top:6px;'>
            <b>Realism Mode:</b> <span style='color:#58a6ff; font-weight:600;'>{'Pure Corner Solution (Single Archetype)' if lam_val == 0 else f'Regularized Hybrid Blend (λ = {lam_val:.2f})'}</span><br>
            <i>λ = 0 yields unconstrained corner strategies; λ > 0 enforces multi-phase tactical realism.</i>
        </div>
        """, unsafe_allow_html=True)

    # Top Optimization Action Buttons
    col_btn1, col_btn2, col_btn3 = st.columns([2.5, 2, 1.5])
    
    with col_btn1:
        if st.button("Compute Optimal Counter-Strategy for Team A", use_container_width=True):
            # Extract current Team B strategy vector and structural parameters
            b_weights_raw = np.array([float(st.session_state[f"b_w_{k}"]) for k in range(k_opt)])
            sum_b = np.sum(b_weights_raw)
            b_w = b_weights_raw / sum_b if sum_b > 0 else np.ones(k_opt) / float(k_opt)
            b_s = np.array([
                float(st.session_state.b_s_turnover),
                float(st.session_state.b_s_hull),
                float(st.session_state.b_s_asym),
                float(st.session_state.b_s_third)
            ])

            # Empirical game-theoretic payoff vector against Team B's mixture
            payoffs = payoff_matrix_M @ b_w

            # Identify Team B's primary archetype
            b_dom_idx = int(np.argmax(b_w))
            b_dom_name = archetype_names[str(b_dom_idx)]
            b_dom_pct = float(b_w[b_dom_idx] * 100.0)

            # Dynamic structural counter-targets tailored to Team B's shape
            target_turnover = float(np.clip(25.0 - 6.0 * b_w[4] + 2.0 * b_w[5] - 1.5 * (b_s[0] - 24.0) / 5.0, STRUCTURAL_BOUNDS['turnover_displacement'][0], STRUCTURAL_BOUNDS['turnover_displacement'][1]))
            target_hull = float(np.clip(880.0 - 0.45 * (b_s[1] - 880.0) + 150.0 * b_w[4] - 60.0 * b_w[1], STRUCTURAL_BOUNDS['convex_hull_area'][0], STRUCTURAL_BOUNDS['convex_hull_area'][1]))
            target_asym = float(np.clip(23.5 + 3.0 * b_w[4] - 1.2 * (b_s[2] - 23.5) / 3.0, STRUCTURAL_BOUNDS['horizontal_asymmetry'][0], STRUCTURAL_BOUNDS['horizontal_asymmetry'][1]))
            target_third = float(np.clip(2.6 + 3.2 * b_w[4] + 1.2 * b_w[3] - 1.2 * b_w[5], STRUCTURAL_BOUNDS['third_man_runs'][0], STRUCTURAL_BOUNDS['third_man_runs'][1]))
            s_target = np.array([target_turnover, target_hull, target_asym, target_third])

            # Precomputed linear unscaled coefficients for high-speed dot products
            beta_unscaled = ridge.coef_ / scaler_reg.scale_
            mean_vec = scaler_reg.mean_
            intercept = ridge.intercept_

            # L2-Regularized Hybrid SLSQP Optimization
            def objective(param):
                w_var = param[:k_opt]
                s_var = param[k_opt:]
                clash_val = float(w_var @ payoffs)
                x_full = np.concatenate([w_var, s_var, b_w, b_s])
                r_pred = float(np.dot(x_full - mean_vec, beta_unscaled) + intercept)
                exp_dnsxg = 0.70 * clash_val + 0.30 * r_pred
                s_cost = float(0.5 * np.sum(((s_var - s_target) / np.array([5.0, 150.0, 3.0, 2.0]))**2))
                l2_pen = lam_val * float(np.sum(w_var**2))
                return -((exp_dnsxg - s_cost) - l2_pen)

            constr = {'type': 'eq', 'fun': lambda p: np.sum(p[:k_opt]) - 1.0}
            bounds_p = [(0.0, 1.0) for _ in range(k_opt)]
            bounds_p += [
                STRUCTURAL_BOUNDS['turnover_displacement'],
                STRUCTURAL_BOUNDS['convex_hull_area'],
                STRUCTURAL_BOUNDS['horizontal_asymmetry'],
                STRUCTURAL_BOUNDS['third_man_runs']
            ]

            p0 = np.concatenate([np.ones(k_opt) / float(k_opt), s_target])
            res = minimize(objective, p0, method='SLSQP', bounds=bounds_p, constraints=[constr])

            prev_weights = [float(st.session_state[f"a_w_{k}"]) for k in range(k_opt)]
            opt_w = np.round(res.x[:k_opt] * 100.0, 1)
            opt_s = np.round(res.x[k_opt:], 1)

            # Update session state sliders directly
            for k in range(k_opt):
                st.session_state[f"a_w_{k}"] = float(opt_w[k])
            st.session_state.a_s_turnover = float(opt_s[0])
            st.session_state.a_s_hull = float(opt_s[1])
            st.session_state.a_s_asym = float(opt_s[2])
            st.session_state.a_s_third = float(opt_s[3])

            if b_dom_idx == 5:
                rationale = (
                    f"Team B is heavily committed to High-Pressing Positional Play ({b_dom_pct:.0f}%). "
                    f"With hybrid penalty λ = {lam_val:.2f}, the optimizer reconfigures Team A into a calibrated blend "
                    "of Dynamic State-Adaptive Buildup and Vertical Transitions. By circulating the ball calmly through the first wave of pressure, "
                    "Team A lures the opponent's defensive line upfield, then releases rapid vertical transitions into the exposed space behind their fullbacks."
                )
            elif b_dom_idx == 4:
                rationale = (
                    f"Team B deploys a Low-Block Compact Defense ({b_dom_pct:.0f}%). "
                    f"With hybrid penalty λ = {lam_val:.2f}, the optimizer instructs Team A to expand dynamic pitch width to maximum bounds "
                    "(Convex Hull > 1000m²) and elevates Third-Man Rotations (>5%) with asymmetric flank overloads. This horizontally stretches "
                    "the deep defensive block and unlocks passing lanes into Zone 14."
                )
            elif b_dom_idx == 1:
                rationale = (
                    f"Team B relies on Vertical Transition & Direct Counter ({b_dom_pct:.0f}%). "
                    f"With hybrid penalty λ = {lam_val:.2f}, the optimizer shifts Team A into proactive counter-pressing and compact transitional spacing, "
                    "congesting central passing lanes and recovering the ball before Team B can launch vertical runners."
                )
            elif b_dom_idx == 2:
                rationale = (
                    f"Team B emphasizes Dynamic State-Adaptive Buildup ({b_dom_pct:.0f}%). "
                    f"With hybrid penalty λ = {lam_val:.2f}, the optimizer counters with Vertical Transition & Direct Counter. Striking with immediate forward progression "
                    "exploits the momentary transitional disorganization before Team B can establish their rest-defense structure."
                )
            elif b_dom_idx == 3:
                rationale = (
                    f"Team B operates a Patient Mid-Block Control system ({b_dom_pct:.0f}%). "
                    f"With hybrid penalty λ = {lam_val:.2f}, the optimizer deploys sharp vertical transitions and rapid ball speed to penetrate the midfield line before "
                    "Team B can consolidate their central defensive block."
                )
            else:
                rationale = (
                    f"Team B is exhibiting High-Dispersal Reactive Trailing ({b_dom_pct:.0f}%). "
                    f"With hybrid penalty λ = {lam_val:.2f}, the optimizer counters with High-Pressing Positional Play to aggressively squeeze the disorganized space "
                    "and capitalize on the opponent's elevated structural entropy."
                )

            st.session_state.optimization_event = {
                'title': f"Optimal Hybrid Counter-Strategy Synthesized (λ = {lam_val:.2f})",
                'b_dom_name': b_dom_name,
                'b_dom_pct': b_dom_pct,
                'prev_weights': prev_weights,
                'opt_weights': list(opt_w),
                'opt_turnover': float(opt_s[0]),
                'opt_hull': float(opt_s[1]),
                'opt_asym': float(opt_s[2]),
                'opt_third': float(opt_s[3]),
                'explanation': rationale
            }
            st.rerun()

    with col_btn2:
        if st.button("Apply Global Theoretical Best Strategy", use_container_width=True):
            prev_weights = [float(st.session_state[f"a_w_{k}"]) for k in range(k_opt)]
            for k in range(k_opt):
                st.session_state[f"a_w_{k}"] = 100.0 if k == 1 else 0.0
            st.session_state.a_s_turnover = 20.4
            st.session_state.a_s_hull = 866.8
            st.session_state.a_s_asym = 21.9
            st.session_state.a_s_third = 1.7

            st.session_state.optimization_event = {
                'title': "Global Theoretical Best Strategy Applied",
                'b_dom_name': "Unconstrained Population Baseline",
                'b_dom_pct': 100.0,
                'prev_weights': prev_weights,
                'opt_weights': [0.0, 100.0, 0.0, 0.0, 0.0, 0.0],
                'opt_turnover': 20.4,
                'opt_hull': 866.8,
                'opt_asym': 21.9,
                'opt_third': 1.7,
                'explanation': (
                    "Applied the unconstrained global optimum (w*): 100% Vertical Transition & Direct Counter "
                    "with compact defensive displacement (20.4m) and disciplined pitch width. Across the 5,302-match dataset, "
                    "rapid vertical transitions produce the highest average expected non-shot goal differential against the field."
                )
            }
            st.rerun()

    with col_btn3:
        if st.button("Reset Team A to Baseline", use_container_width=True):
            for k in range(k_opt):
                st.session_state[f"a_w_{k}"] = 16.7
            st.session_state.a_s_turnover = 24.2
            st.session_state.a_s_hull = 866.8
            st.session_state.a_s_asym = 23.6
            st.session_state.a_s_third = 3.0
            st.session_state.optimization_event = None
            st.rerun()

    # Display Optimization Results Card if an optimization just occurred
    if st.session_state.get('optimization_event'):
        opt_info = st.session_state['optimization_event']
        st.markdown(f"""
        <div style='background-color:#162338; border:1px solid #388bfd; border-radius:8px; padding:16px; margin-top:12px; margin-bottom:16px;'>
            <h5 style='color:#58a6ff; margin-top:0;'>{opt_info['title']}</h5>
            <p style='color:#c9d1d9; font-size:13.5px; margin-bottom:12px;'>{opt_info['explanation']}</p>
            <div style='font-size:12.5px; color:#8b949e; margin-bottom:14px;'>
                <b>Synthesized Team A Posture:</b> Turnover Displacement: {opt_info['opt_turnover']}m | 
                Convex Hull Area: {opt_info['opt_hull']}m² | Flank Asymmetry: {opt_info['opt_asym']}m | Third-Man Runs: {opt_info['opt_third']}%
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Plotly comparison bar chart: Before vs. After
        fig_comp = go.Figure()
        fig_comp.add_trace(go.Bar(
            name='Previous Setup',
            x=[archetype_names[str(k)] for k in range(k_opt)],
            y=opt_info['prev_weights'],
            marker_color='#484f58'
        ))
        fig_comp.add_trace(go.Bar(
            name='Optimized Counter-Strategy',
            x=[archetype_names[str(k)] for k in range(k_opt)],
            y=opt_info['opt_weights'],
            marker_color='#388bfd'
        ))
        fig_comp.update_layout(
            title="Team A Strategy Allocation: Previous vs. Optimized Counter",
            barmode='group',
            template='plotly_dark',
            height=260,
            margin=dict(l=20, r=20, t=35, b=20),
            yaxis=dict(title='Weight (%)', range=[0, 105]),
            xaxis=dict(tickangle=-15)
        )
        st.plotly_chart(fig_comp, use_container_width=True)

    st.markdown("<br>", unsafe_allow_html=True)
    col_ta, col_tb = st.columns(2)

    # TEAM A CONFIGURATION PANEL
    with col_ta:
        st.markdown("<h4 style='color:#58a6ff;'>Team A Setup (Custom / Counter)</h4>", unsafe_allow_html=True)
        st.caption("Adjust Team A's philosophy mix and on-ball/off-ball geometry.")
        
        # Real Team Preset Loader for Team A
        col_pa1, col_pa2 = st.columns([3, 1.2])
        with col_pa1:
            preset_options_a = ["-- Custom Setup --"] + list(team_presets.keys())
            sel_preset_a = st.selectbox("Load Team A Real Preset", preset_options_a, key="preset_select_a", label_visibility="collapsed")
        with col_pa2:
            if st.button("Load Preset A", use_container_width=True):
                if sel_preset_a in team_presets:
                    preset = team_presets[sel_preset_a]
                    for k in range(k_opt):
                        st.session_state[f"a_w_{k}"] = float(preset['weights'][k])
                    st.session_state.a_s_turnover = float(preset['turnover'])
                    st.session_state.a_s_hull = float(preset['hull'])
                    st.session_state.a_s_asym = float(preset['asym'])
                    st.session_state.a_s_third = float(preset['third'])
                    st.rerun()

        raw_w_a = []
        for k in range(k_opt):
            val = st.slider(
                f"A: {archetype_names[str(k)]} (%)",
                min_value=0.0,
                max_value=100.0,
                key=f"a_w_{k}"
            )
            raw_w_a.append(val)
        
        sum_a = sum(raw_w_a) or 1.0
        norm_w_a = [v / sum_a for v in raw_w_a]

        st.markdown("<b>Team A Structural Sliders:</b>", unsafe_allow_html=True)
        s_turn_a = st.slider("A: Turnover Displacement Delta D (m)", 15.0, 35.0, step=0.5, key="a_s_turnover")
        s_hull_a = st.slider("A: Dynamic Convex Hull Area A_hull (m²)", 600.0, 1200.0, step=10.0, key="a_s_hull")
        s_asym_a = st.slider("A: Flank Asymmetry Index sigma_Y (m)", 18.0, 28.0, step=0.5, key="a_s_asym")
        s_third_a = st.slider("A: Third-Man Rotation Rate R_3rd (%)", 0.5, 7.0, step=0.2, key="a_s_third")

    # TEAM B CONFIGURATION PANEL
    with col_tb:
        st.markdown("<h4 style='color:#ef4444;'>Team B Setup (Opponent Baseline)</h4>", unsafe_allow_html=True)
        st.caption("Configure the opposing team's tactical style and physical profile.")
        
        # Real Team Preset Loader for Team B
        col_pb1, col_pb2 = st.columns([3, 1.2])
        with col_pb1:
            preset_options_b = ["-- Custom Setup --"] + list(team_presets.keys())
            sel_preset_b = st.selectbox("Load Team B Real Preset", preset_options_b, key="preset_select_b", label_visibility="collapsed")
        with col_pb2:
            if st.button("Load Preset B", use_container_width=True):
                if sel_preset_b in team_presets:
                    preset = team_presets[sel_preset_b]
                    for k in range(k_opt):
                        st.session_state[f"b_w_{k}"] = float(preset['weights'][k])
                    st.session_state.b_s_turnover = float(preset['turnover'])
                    st.session_state.b_s_hull = float(preset['hull'])
                    st.session_state.b_s_asym = float(preset['asym'])
                    st.session_state.b_s_third = float(preset['third'])
                    st.rerun()

        raw_w_b = []
        for k in range(k_opt):
            val = st.slider(
                f"B: {archetype_names[str(k)]} (%)",
                min_value=0.0,
                max_value=100.0,
                key=f"b_w_{k}"
            )
            raw_w_b.append(val)
            
        sum_b = sum(raw_w_b) or 1.0
        norm_w_b = [v / sum_b for v in raw_w_b]

        st.markdown("<b>Team B Structural Sliders:</b>", unsafe_allow_html=True)
        s_turn_b = st.slider("B: Turnover Displacement Delta D (m)", 15.0, 35.0, step=0.5, key="b_s_turnover")
        s_hull_b = st.slider("B: Dynamic Convex Hull Area A_hull (m²)", 600.0, 1200.0, step=10.0, key="b_s_hull")
        s_asym_b = st.slider("B: Flank Asymmetry Index sigma_Y (m)", 18.0, 28.0, step=0.5, key="b_s_asym")
        s_third_b = st.slider("B: Third-Man Rotation Rate R_3rd (%)", 0.5, 7.0, step=0.2, key="b_s_third")

    # Composite Prediction via Game-Theoretic Clash Matrix + Ridge Regressor
    clash_payoff = float(np.array(norm_w_a) @ payoff_matrix_M @ np.array(norm_w_b))
    
    vec_a = np.concatenate([norm_w_a, [s_turn_a, s_hull_a, s_asym_a, s_third_a]])
    vec_b = np.concatenate([norm_w_b, [s_turn_b, s_hull_b, s_asym_b, s_third_b]])
    vec_full = np.concatenate([vec_a, vec_b]).reshape(1, -1)

    ridge = reg_package['model']
    scaler_reg = reg_package['scaler']
    k_sig = reg_package['calibrated_sigmoid_k']
    sigma_res = reg_package['residual_std']

    ridge_pred = float(ridge.predict(scaler_reg.transform(vec_full))[0])
    
    # Calibrated composite prediction: 70% clash payoff + 30% structural regression
    pred_delta_nsxg = float(0.70 * clash_payoff + 0.30 * ridge_pred)
    pred_dom_prob = float(expit(k_sig * pred_delta_nsxg) * 100.0)
    pred_tilt = float(np.clip(0.50 + 0.035 * pred_delta_nsxg, 0.15, 0.85)) * 100.0

    st.markdown("---")
    st.subheader("Match Outcome Simulation & Dominance Projections")
    rcol1, rcol2, rcol3 = st.columns([1, 1, 1])

    with rcol1:
        st.markdown(f"""
        <div class='metric-card'>
            <div class='metric-label'>Projected Delta nsxG</div>
            <div class='metric-val' style='font-size:32px;'>{pred_delta_nsxg:+.2f}</div>
            <div class='metric-sub'>95% CI: [{pred_delta_nsxg - 1.96*sigma_res:+.2f}, {pred_delta_nsxg + 1.96*sigma_res:+.2f}]</div>
        </div>
        """, unsafe_allow_html=True)

    with rcol2:
        st.markdown(f"""
        <div class='metric-card'>
            <div class='metric-label'>Expected Field Tilt</div>
            <div class='metric-val' style='font-size:32px;'>{pred_tilt:.1f}%</div>
            <div class='metric-sub'>Final-third territorial share</div>
        </div>
        """, unsafe_allow_html=True)

    with rcol3:
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=pred_dom_prob,
            title={'text': "Territorial Dominance Prob (%)", 'font': {'size': 13, 'color': '#8b949e'}},
            gauge={
                'axis': {'range': [0, 100], 'tickcolor': "#8b949e"},
                'bar': {'color': "#388bfd" if pred_dom_prob >= 50 else "#ef4444"},
                'steps': [
                    {'range': [0, 45], 'color': "rgba(239, 68, 68, 0.2)"},
                    {'range': [45, 55], 'color': "rgba(234, 179, 8, 0.2)"},
                    {'range': [55, 100], 'color': "rgba(16, 185, 129, 0.2)"}
                ],
                'threshold': {'line': {'color': "#ffffff", 'width': 2}, 'thickness': 0.75, 'value': 50}
            }
        ))
        fig_gauge.update_layout(template="plotly_dark", height=180, margin=dict(l=20, r=20, t=10, b=10))
        st.plotly_chart(fig_gauge, use_container_width=True)

    st.markdown("""
    <div class='info-box'>
        <b>Footballing Rationale for Structural Sliders:</b><br>
        • <b>Turnover Displacement (Delta D):</b> The physical distance a team travels between losing possession and committing their first defensive action (tackle, pressure, interception). Lower values (20-22m) indicate an aggressive, immediate Gegenpress. Higher values (>26m) indicate an organized retreat into a mid/low block.<br>
        • <b>Dynamic Convex Hull Area (A_hull):</b> Pitch area (m²) enclosed by the active outfield passing unit during sustained possession. High values (>900m²) indicate maximal pitch width and positional stretching; low values (<800m²) reflect compact central overloads.<br>
        • <b>Flank Asymmetry (sigma_Y):</b> Dispersion across pitch width. Higher asymmetry indicates a deliberate tactical overload on one flank (e.g. left-sided build-up) to isolate an attacking winger in 1v1 situations on the far side.<br>
        • <b>Third-Man Rotation Rate:</b> Frequency of rapid pass combinations where a player receives forward without having been directly passed to by the initial initiator. Key metric for unlocking low defensive blocks.
    </div>
    """, unsafe_allow_html=True)

# =============================================================
# TAB 4: SPATIO-TEMPORAL PITCH EXPLORER
# =============================================================
with tabs[3]:
    st.subheader("Pitch Dynamics & Spatial Mechanics")
    st.markdown(
        "Inspect granular micro-event spatial mechanics rendered directly on standard 120 x 80 meter pitches. "
        "Select an iconic match from the dataset to visualize counter-pressing recovery vectors and dynamic possession hulls."
    )

    match_options = {}
    if sample_meta:
        for m in sample_meta:
            match_options[f"{m['label']} [ID: {m['match_id']}]"] = m['match_id']
    else:
        iconic_matches = [
            (18236, "UCL Final 2011: Barcelona 3 - 1 Manchester United (Guardiola Masterclass)"),
            (3869685, "FIFA World Cup 2022 Final: Argentina 3 - 3 France (Lusail Classic, 360-Enabled)"),
            (3895052, "Bundesliga 2023/24: Bayer Leverkusen 3 - 2 RB Leipzig (Alonso Unbeaten, 360-Enabled)"),
            (3788741, "UEFA Euro 2020 Opener: Turkey 0 - 3 Italy (Mancini High Press, 360-Enabled)"),
            (3749493, "Premier League 2003/04: Arsenal 2 - 1 Everton (Wenger Invincibles Season)"),
            (3943043, "UEFA Euro 2024 Final: Spain 2 - 1 England (360-Enabled)"),
            (3942226, "UEFA Euro 2024 QF: Spain 2 - 1 Germany (360-Enabled)"),
            (69299, "La Liga 2010/11 El Clasico: Barcelona 5 - 0 Real Madrid"),
            (3869321, "FIFA World Cup 2022 QF: Netherlands 2 - 2 Argentina (360-Enabled)"),
            (3869354, "FIFA World Cup 2022 QF: England 1 - 2 France (360-Enabled)")
        ]
        match_options = {f"{m[1]} [ID: {m[0]}]": m[0] for m in iconic_matches}

    # If full dataset matches are available and open-data events exist locally, append additional matches
    if os.path.exists(os.path.join(BASE_DIR, "open-data", "data", "events")):
        for _, r in df_matches.head(30).iterrows():
            label = f"{r['competition_name']} ({r['season_name']}): {r['home_team_name']} vs {r['away_team_name']} [ID: {r['match_id']}]"
            if r['match_id'] not in match_options.values():
                match_options[label] = r['match_id']

    sel_match_label = st.selectbox("Select Match to Inspect", list(match_options.keys()))
    sel_match_id = match_options[sel_match_label]

    # Resolve event file: check open-data first, then fallback seamlessly to sample_matches
    event_path = os.path.join(BASE_DIR, "open-data", "data", "events", f"{sel_match_id}.json")
    if not os.path.exists(event_path):
        event_path = os.path.join(BASE_DIR, "sample_matches", "events", f"{sel_match_id}.json")
    if os.path.exists(event_path):
        with open(event_path, "r", encoding="utf-8") as f:
            events_data = json.load(f)

        # Parse match teams
        teams_in_match = list(dict.fromkeys([e.get('team', {}).get('name') for e in events_data if e.get('team', {}).get('name')]))
        home_t = teams_in_match[0] if teams_in_match else "Home"
        away_t = teams_in_match[1] if len(teams_in_match) > 1 else "Away"

        # Lookup dominant clusters for both teams in this match from clustered profiles
        match_profiles = df_tactical[df_tactical['match_id'] == sel_match_id]
        h_profile = match_profiles[match_profiles['team_name'] == home_t]
        a_profile = match_profiles[match_profiles['team_name'] == away_t]

        h_arch = archetype_names.get(int(h_profile['dominant_cluster'].values[0]), "N/A") if not h_profile.empty else "N/A"
        a_arch = archetype_names.get(int(a_profile['dominant_cluster'].values[0]), "N/A") if not a_profile.empty else "N/A"
        h_dnsxg = float(h_profile['delta_nsxg'].values[0]) if not h_profile.empty else 0.0
        a_dnsxg = float(a_profile['delta_nsxg'].values[0]) if not a_profile.empty else 0.0

        pcol1, pcol2 = st.columns(2)
        with pcol1:
            st.markdown(f"""
            <div class='metric-card' style='text-align:left;'>
                <div class='metric-label'>Home Team: {home_t}</div>
                <div style='font-size:16px; font-weight:700; color:#06b6d4;'>Archetype: {h_arch}</div>
                <div class='metric-sub'>Delta nsxG: {h_dnsxg:+.2f}</div>
            </div>
            """, unsafe_allow_html=True)
        with pcol2:
            st.markdown(f"""
            <div class='metric-card' style='text-align:left;'>
                <div class='metric-label'>Away Team: {away_t}</div>
                <div style='font-size:16px; font-weight:700; color:#f97316;'>Archetype: {a_arch}</div>
                <div class='metric-sub'>Delta nsxG: {a_dnsxg:+.2f}</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        filter_options = [
            f"Both Teams: {home_t} vs {away_t}",
            f"{home_t} Only",
            f"{away_t} Only"
        ]
        team_filter = st.radio("Display Pitch Vectors for:", filter_options, horizontal=True)

        show_home = (team_filter == filter_options[0] or team_filter == filter_options[1])
        show_away = (team_filter == filter_options[0] or team_filter == filter_options[2])

        viz_col1, viz_col2 = st.columns(2)

        with viz_col1:
            st.markdown("##### 1. Counter-Pressing Recovery Vectors (Delta D_turnover)")
            pitch1 = Pitch(pitch_type='statsbomb', pitch_color='#0e1117', line_color='#30363d', goal_type='box')
            fig1, ax1 = pitch1.draw(figsize=(8, 5.5))

            turnovers_h = []
            turnovers_a = []
            for i, e in enumerate(events_data):
                t_name = e.get('team', {}).get('name')
                etype = e.get('type', {}).get('name')
                is_to = False
                loc1 = None
                if etype in ('Dispossessed', 'Miscontrol'):
                    is_to = True
                    loc1 = e.get('location')
                elif etype == 'Pass' and e.get('pass', {}).get('outcome') is not None:
                    is_to = True
                    loc1 = e.get('pass', {}).get('end_location') or e.get('location')

                if is_to and loc1:
                    for j in range(i+1, min(i+50, len(events_data))):
                        nxt = events_data[j]
                        if nxt.get('team', {}).get('name') == t_name and nxt.get('type', {}).get('name') in ('Pressure', 'Duel', 'Interception', 'Foul Committed'):
                            loc2 = nxt.get('location')
                            if loc2:
                                if t_name == home_t and len(turnovers_h) < 18:
                                    turnovers_h.append((loc1, loc2))
                                elif t_name == away_t and len(turnovers_a) < 18:
                                    turnovers_a.append((loc1, loc2))
                                break

            # Draw arrows based on filter
            if show_home:
                for idx, (p1, p2) in enumerate(turnovers_h):
                    lbl = home_t if idx == 0 else None
                    pitch1.arrows(p1[0], p1[1], p2[0], p2[1], ax=ax1, color='#06b6d4', width=2, headwidth=4, headlength=4, alpha=0.75, label=lbl)
            if show_away:
                for idx, (p1, p2) in enumerate(turnovers_a):
                    lbl = away_t if idx == 0 else None
                    pitch1.arrows(p1[0], p1[1], p2[0], p2[1], ax=ax1, color='#f97316', width=2, headwidth=4, headlength=4, alpha=0.75, label=lbl)

            if show_home and show_away:
                ax1.set_title(f"Turnover Recoveries: {home_t} (Cyan) vs {away_t} (Orange)", color='#c9d1d9', fontsize=11, pad=10)
            elif show_home:
                ax1.set_title(f"Turnover Recoveries: {home_t} Only (Cyan)", color='#c9d1d9', fontsize=11, pad=10)
            else:
                ax1.set_title(f"Turnover Recoveries: {away_t} Only (Orange)", color='#c9d1d9', fontsize=11, pad=10)

            h1, l1 = ax1.get_legend_handles_labels()
            if l1:
                ax1.legend(h1, l1, facecolor='#161b22', edgecolor='#30363d', labelcolor='#c9d1d9', loc='upper left')

            st.pyplot(fig1)

            st.caption(
                "Figure 4: Counter-Pressing Recovery Vectors. Each arrow starts where possession was lost and points to the exact "
                "coordinate of the team's first subsequent defensive action. Short arrows in the attacking half indicate aggressive Gegenpressing; "
                "long retreating arrows reflect a team falling back into defensive shape."
            )

        with viz_col2:
            st.markdown("##### 2. Dynamic Convex Hull Polygons (A_hull)")
            pitch2 = Pitch(pitch_type='statsbomb', pitch_color='#0e1117', line_color='#30363d', goal_type='box')
            fig2, ax2 = pitch2.draw(figsize=(8, 5.5))

            pos_groups = {}
            for e in events_data:
                pos = e.get('possession', 0)
                if pos not in pos_groups:
                    pos_groups[pos] = []
                pos_groups[pos].append(e)

            hulls_h = 0
            hulls_a = 0
            max_hulls_per_team = 3 if not (show_home and show_away) else 2

            home_scatter_labeled = False
            away_scatter_labeled = False

            for pos, p_events in pos_groups.items():
                p_passes = [e for e in p_events if e.get('type', {}).get('name') == 'Pass' and e.get('pass', {}).get('outcome') is None]
                if len(p_passes) >= 6:
                    team_act = p_passes[0].get('team', {}).get('name')
                    if team_act == home_t:
                        if not show_home or hulls_h >= max_hulls_per_team:
                            continue
                    elif team_act == away_t:
                        if not show_away or hulls_a >= max_hulls_per_team:
                            continue
                    else:
                        continue

                    pts = [e['location'] for e in p_passes if e.get('location')]
                    if len(pts) >= 5:
                        pts_arr = np.array(pts[:6])
                        if team_act == home_t:
                            hull_color = '#10b981'
                            lbl = home_t if not home_scatter_labeled else None
                            home_scatter_labeled = True
                            hulls_h += 1
                        else:
                            hull_color = '#8b5cf6'
                            lbl = away_t if not away_scatter_labeled else None
                            away_scatter_labeled = True
                            hulls_a += 1

                        pitch2.scatter(pts_arr[:, 0], pts_arr[:, 1], ax=ax2, color=hull_color, s=45, edgecolors='#ffffff', zorder=3, label=lbl)
                        hull = pitch2.convexhull(pts_arr[:, 0], pts_arr[:, 1])
                        pitch2.polygon(hull, ax=ax2, color=hull_color, alpha=0.25)

                if show_home and show_away:
                    if hulls_h >= max_hulls_per_team and hulls_a >= max_hulls_per_team:
                        break
                elif show_home and hulls_h >= max_hulls_per_team:
                    break
                elif show_away and hulls_a >= max_hulls_per_team:
                    break

            if show_home and show_away:
                ax2.set_title(f"Dynamic Possession Hulls: {home_t} (Green) vs {away_t} (Purple)", color='#c9d1d9', fontsize=11, pad=10)
            elif show_home:
                ax2.set_title(f"Dynamic Possession Hulls: {home_t} Only (Green)", color='#c9d1d9', fontsize=11, pad=10)
            else:
                ax2.set_title(f"Dynamic Possession Hulls: {away_t} Only (Purple)", color='#c9d1d9', fontsize=11, pad=10)

            h2, l2 = ax2.get_legend_handles_labels()
            if l2:
                ax2.legend(h2, l2, facecolor='#161b22', edgecolor='#30363d', labelcolor='#c9d1d9', loc='upper left')

            st.pyplot(fig2)

            st.caption(
                "Figure 5: Dynamic Convex Hull Polygons. Shaded areas enclose the coordinates of players during sustained passing sequences "
                "(6+ passes). Broad polygons reveal wide positional structure; compact polygons highlight dense central combination play."
            )

            st.markdown("""
            <div style='margin-top:16px; padding:10px 14px; background:#161b22; border:1px solid #30363d; border-radius:6px; font-size:12px; color:#8b949e;'>
                <b>Data Attribution:</b> Spatio-temporal event coordinates and 360-degree freeze-frame player tracking provided courtesy of <b>StatsBomb Open Data</b> under the Open Data Commons Attribution License (ODC-By v1.0).
            </div>
            """, unsafe_allow_html=True)

    else:
        st.error(f"Event JSON file not found on disk for match ID: {sel_match_id}")

# =============================================================
# TAB 5: ARCHETYPE TAXONOMY & CASE STUDIES
# =============================================================
with tabs[4]:
    st.subheader("Tactical Archetype Taxonomy & Case Studies")
    st.markdown(
        "A comprehensive domain breakdown of the 6 playing philosophies discovered through unsupervised GMM soft-clustering. "
        "Explanations focus on on-pitch tactical mechanics, phase-of-play behaviors, and real-world team case studies from our dataset."
    )

    archetype_deep_dive = [
        {
            'id': 0,
            'name': "High-Dispersal Reactive Trailing",
            'badge_color': "#ef4444",
            'philosophy': (
                "A reactive, high-entropy tactical state observed predominantly when teams are trailing late in matches or chasing games. "
                "Positional shape deteriorates as players push forward into advanced areas, resulting in wide dispersion between defensive and attacking units. "
                "While this increases box presence, it leaves large gaps for opponents to exploit in transition."
            ),
            'in_possession': "Direct, rushed ball circulation with erratic passing angles. High rate of long-range deliveries into the final third.",
            'out_of_possession': "Fragmented defensive blocks with large vertical separation between defenders and midfielders.",
            'transition': "High risk of conceding counter-attacks due to slow recovery runs and open central channels.",
            'statistical_signature': "Turnover Displacement: ~24.8m | Convex Hull Area: High (>920m²) | Structural Entropy Delta: Positive",
            'case_studies': "Toulouse (2015/16, Ligue 1 - 8 matches), Aston Villa (2015/16, Premier League - 5 matches), Crystal Palace (2015/16, Premier League - 5 matches)."
        },
        {
            'id': 1,
            'name': "Vertical Transition & Direct Counter",
            'badge_color': "#f97316",
            'philosophy': (
                "Ruthless, direct vertical progression designed to bypass the opponent's defensive structure before they can reorganize. "
                "Rather than circulating the ball horizontally to disorganize the block, vertical counter-attacking teams launch rapid forward passes "
                "and explosive carries into vacated space behind advancing fullbacks."
            ),
            'in_possession': "Low angular passing entropy (passes point straight forward). Rapid forward progression velocity exceeding 2.8 m/s.",
            'out_of_possession': "Disciplined mid-to-low block, remaining compact centrally until an interception trigger is activated.",
            'transition': "Deadly on positive transitions; immediate vertical release to forward runners within 3 seconds of winning the ball.",
            'statistical_signature': "Verticality Velocity: Top Decile (>2.8 m/s) | Turnover Displacement: ~20.4m | Angular Entropy: Low",
            'case_studies': "Arsene Wenger's Arsenal (2003/04 'Invincibles' - 10 matches), Luciano Spalletti's AS Roma (2015/16 - 9 matches), Levante UD (2015/16 - 10 matches)."
        },
        {
            'id': 2,
            'name': "Dynamic State-Adaptive Buildup",
            'badge_color': "#eab308",
            'philosophy': (
                "Masterful, patient possession football based on positional principles (Juego de Posicion). Teams circulate the ball in all directions "
                "across the pitch to manipulate the opponent's defensive block, using third-man combinations and positional rotations until passing lanes open into Zone 14."
            ),
            'in_possession': "Maximal angular passing entropy (passes distributed across 360 degrees). High Zone 14 entry rate and frequent third-man overloads.",
            'out_of_possession': "Immediate collective counter-press (Gegenpressing) upon losing possession to sustain territorial suffocation.",
            'transition': "Rapid recycling of possession upon defensive recovery; rarely clears the ball blindly.",
            'statistical_signature': "Pass Angular Entropy: ~2.45 (Highest) | Zone 14 Occupancy: High (>22%) | Third-Man Run Frequency: High",
            'case_studies': "Pep Guardiola's FC Barcelona (2010/11 & 2011/12 La Liga - 42 matches), Real Madrid (2015/16 - 19 matches), Lazio (2015/16 - 19 matches)."
        },
        {
            'id': 3,
            'name': "Patient Mid-Block Control",
            'badge_color': "#10b981",
            'philosophy': (
                "Pragmatic, low-volatility tactical structure balancing measured defensive stability with deliberate possession progression. "
                "Teams maintain a medium defensive line, avoiding over-committing numbers high up the pitch while minimizing unforced turnovers in central areas."
            ),
            'in_possession': "Structured, patient build-up through center-backs and central midfielders; low risk tolerance in transition.",
            'out_of_possession': "Disciplined 4-4-2 or 4-2-3-1 mid-block denying space between lines without aggressive high pressing.",
            'transition': "Cautious transition mechanics; prioritizes keeping shape over launching high-risk counter-attacks.",
            'statistical_signature': "Level-State Dominance Ratio: High | Verticality Velocity: Moderate (1.7-1.9 m/s) | PPDA Gradient: Balanced",
            'case_studies': "Ernesto Valverde's FC Barcelona (2018/19 - 7 matches), Tito Vilanova's FC Barcelona (2012/13 - 6 matches), Bengaluru FC (2021/22 - 6 matches)."
        },
        {
            'id': 4,
            'name': "Low-Block Compact Defense",
            'badge_color': "#06b6d4",
            'philosophy': (
                "Deep defensive fortress designed to protect the penalty area. Teams deliberately concede territorial possession (Field Tilt < 40%) "
                "and allow opponents to circulate the ball harmlessly in non-threatening areas, while compressing vertical lines to eliminate space in Zone 14."
            ),
            'in_possession': "Minimal sustained possession sequences; rapid clearances or direct long balls to an isolated target forward.",
            'out_of_possession': "Deep line of confrontation near the edge of the 18-yard box. High PPDA (rarely presses opponent defenders).",
            'transition': "Direct long-ball transitions into the channels to relieve pressure and win set pieces.",
            'statistical_signature': "PPDA: Highest in dataset | Convex Hull Area: Compact (<800m²) | Field Tilt: Low (~38%)",
            'case_studies': "Claudio Ranieri's Leicester City (2015/16 Premier League Champions - 8 matches), SM Caen (2015/16 - 15 matches), Carpi (2015/16 - 10 matches)."
        },
        {
            'id': 5,
            'name': "High-Pressing Positional Play",
            'badge_color': "#8b5cf6",
            'philosophy': (
                "Aggressive, front-foot football characterized by suffocating high pressing and territorial pinning. When the ball is lost, "
                "multiple players immediately swarm the carrier within 5 seconds to win the ball back in the attacking third, maintaining suffocating territorial dominance."
            ),
            'in_possession': "Wide, expansive structure stretching the pitch across both flanks to create isolation opportunities for wingers.",
            'out_of_possession': "Aggressive high defensive line with high rest-defense positioning to compress the opponent into their own half.",
            'transition': "Immediate 5-second counter-press (Gegenpressing); recovers the ball on average within 22.5m of the turnover point.",
            'statistical_signature': "Turnover Displacement: Shortest (~22.5m) | 5s Pressure Density: Highest (>0.85) | Field Tilt: Dominant (>58%)",
            'case_studies': "Olympique de Marseille (2015/16 Ligue 1 - 24 matches), AC Milan (2015/16 Serie A - 21 matches), Crystal Palace (2015/16 - 22 matches)."
        }
    ]

    for arch in archetype_deep_dive:
        st.markdown(f"""
        <div class='archetype-card' style='border-left: 4px solid {arch['badge_color']};'>
            <div style='display:flex; justify-content:space-between; align-items:center;'>
                <h4 style='color:{arch['badge_color']}; margin:0;'>Archetype {arch['id']}: {arch['name']}</h4>
            </div>
            <p style='color:#c9d1d9; font-size:14px; margin-top:8px; line-height:1.6;'><b>Tactical Philosophy:</b> {arch['philosophy']}</p>
            <div style='display:grid; grid-template-columns: 1fr 1fr 1fr; gap: 12px; margin-top:10px; font-size:13px;'>
                <div><b style='color:#58a6ff;'>In Possession:</b><br><span style='color:#8b949e;'>{arch['in_possession']}</span></div>
                <div><b style='color:#10b981;'>Out of Possession:</b><br><span style='color:#8b949e;'>{arch['out_of_possession']}</span></div>
                <div><b style='color:#f97316;'>Transitional Mechanics:</b><br><span style='color:#8b949e;'>{arch['transition']}</span></div>
            </div>
            <div style='margin-top:12px; padding-top:8px; border-top:1px solid #30363d; font-size:12.5px;'>
                <b style='color:#c9d1d9;'>Statistical Signature:</b> <span style='color:#58a6ff;'>{arch['statistical_signature']}</span><br>
                <b style='color:#c9d1d9;'>Observed Team Examples:</b> <span style='color:#8b949e;'>{arch['case_studies']}</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

# =============================================================
# TAB 6: METHODOLOGICAL PILLARS & METRICS DICTIONARY
# =============================================================
with tabs[5]:
    st.subheader("Methodological Pillars & Metrics Dictionary")
    st.markdown(
        "Technical definitions and domain interpretations for the 12 core spatio-temporal features and target dominance metrics. "
        "Formulated across four behavioral pillars of modern football analytics."
    )

    st.markdown("#### The Four Behavioral Pillars")
    pcol1, pcol2 = st.columns(2)
    with pcol1:
        st.markdown("""
        <div class='metric-card' style='text-align:left; margin-bottom:12px;'>
            <h5 style='color:#58a6ff; margin:0 0 6px 0;'>Pillar 1: Pressing & Counter-Pressing Dynamics</h5>
            <p style='font-size:13px; color:#8b949e; line-height:1.5; margin:0;'>
                Quantifies immediate defensive reactions to losing possession. Captures whether a team executes an immediate Gegenpress 
                or retreats into structured defensive lines, measured via Euclidean recovery distances, rapid pressure counts, and pitch-wide pressing slopes.
            </p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class='metric-card' style='text-align:left; margin-bottom:12px;'>
            <h5 style='color:#10b981; margin:0 0 6px 0;'>Pillar 2: Spatial Dispersion & Geometric Footprint</h5>
            <p style='font-size:13px; color:#8b949e; line-height:1.5; margin:0;'>
                Measures the physical geometry and spatial organization of players on the pitch during possession sequences, 
                evaluating dynamic surface area dispersion and lateral flank overloads.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with pcol2:
        st.markdown("""
        <div class='metric-card' style='text-align:left; margin-bottom:12px;'>
            <h5 style='color:#f97316; margin:0 0 6px 0;'>Pillar 3: Possession Architecture & Directional Progression</h5>
            <p style='font-size:13px; color:#8b949e; line-height:1.5; margin:0;'>
                Deconstructs on-ball progression mechanics: passing angular diversity, forward velocity, penetration into critical attacking zones 
                (Zone 14), and rapid off-ball third-man combinations.
            </p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class='metric-card' style='text-align:left; margin-bottom:12px;'>
            <h5 style='color:#8b5cf6; margin:0 0 6px 0;'>Pillar 4: Game-State Normalization & Tactical Composure</h5>
            <p style='font-size:13px; color:#8b949e; line-height:1.5; margin:0;'>
                Isolates baseline tactical intent from scoreline bias by measuring neutral-state performance and tracking behavioral deltas 
                when a team is leading versus trailing.
            </p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("#### Comprehensive Tactical Metrics Dictionary")

    metric_definitions = [
        {
            'name': "Turnover Spatial Displacement Vector (Delta D_turnover)",
            'pillar': "Pressing & Counter-Pressing Dynamics",
            'units': "Meters (m)",
            'plain_meaning': "How far a team scrambles between losing the ball and making their first tackle or pressure.",
            'math_def': "Euclidean distance ||(X2, Y2) - (X1, Y1)||_2 where (X1, Y1) is the turnover loss point and (X2, Y2) is the location of the first subsequent defensive intervention (Pressure, Duel, Interception, Foul Committed).",
            'significance': "Low displacement (~20-22m) signifies aggressive, proactive counter-pressing (Gegenpressing). High displacement (>26m) indicates a retreat into defensive shape."
        },
        {
            'name': "5-Second Pressure Density (P_5s)",
            'pillar': "Pressing & Counter-Pressing Dynamics",
            'units': "Count of Unique Pressing Players",
            'plain_meaning': "How many defending players swarm the ball within 5 seconds of losing possession.",
            'math_def': "Mean count of distinct defending players registering a Pressure or Tackle within time delta t <= 5.0 seconds of a turnover event.",
            'significance': "Directly measures the intensity of a team's counter-pressing pack. High values reflect coordinated immediate swarming."
        },
        {
            'name': "PPDA Spatial Decay Gradient (nabla PPDA)",
            'pillar': "Pressing & Counter-Pressing Dynamics",
            'units': "Slope (Passes / Action / Meter)",
            'plain_meaning': "How pressing intensity changes from the opponent's defensive third down to your own penalty box.",
            'math_def': "Ordinary Least Squares (OLS) linear slope of Passes Per Defensive Action (PPDA) evaluated across 10-meter vertical pitch zones from X=120 to X=0.",
            'significance': "A steep negative gradient indicates a team that presses aggressively high up the pitch but allows little circulation deep."
        },
        {
            'name': "Dynamic Convex Hull Volume (A_hull)",
            'pillar': "Spatial Dispersion & Geometric Footprint",
            'units': "Square Meters (m²)",
            'plain_meaning': "The pitch area covered by the active passing unit during sustained possession sequences.",
            'math_def': "Surface area computed via 2D Monotone Chain convex hull of the 5 most recent distinct teammates' event coordinates during possessions with >= 5 passes.",
            'significance': "High hull area (>900m²) reflects expansive, pitch-stretching positional play. Low hull area (<800m²) reflects compact relational combination play."
        },
        {
            'name': "Pass Vector Angular Entropy (H_theta)",
            'pillar': "Possession Architecture",
            'units': "Nats (Information Entropy)",
            'plain_meaning': "How unpredictable and multi-directional a team's passing distribution is.",
            'math_def': "Shannon entropy H_theta = -sum(p_i * ln(p_i)) over 16 directional angle bins theta in [-pi, pi] for all completed passes.",
            'significance': "High entropy reflects multi-directional circulation and patient build-up. Low entropy indicates rigid, purely forward-oriented passing."
        },
        {
            'name': "Horizontal Flank Asymmetry Index (sigma_Y)",
            'pillar': "Spatial Dispersion & Geometric Footprint",
            'units': "Meters (m)",
            'plain_meaning': "Whether a team attacks symmetrically or overloads one side of the pitch.",
            'math_def': "Standard deviation of team event lateral Y-coordinates relative to the pitch central axis at Y=40.",
            'significance': "Elevated asymmetry identifies intentional tactical flank overloads (e.g., overloading the left side to isolate a right winger in 1v1 space)."
        },
        {
            'name': "Verticality Velocity (V_v)",
            'pillar': "Possession Architecture",
            'units': "Meters per Second (m/s)",
            'plain_meaning': "The speed at which a team advances the ball toward the opponent's goal.",
            'math_def': "Net forward pitch distance gained (Delta X > 0) via completed passes and progressive carries divided by possession chain duration in seconds.",
            'significance': "Primary indicator of direct counter-attacking speed. Distinguishes fast vertical transitions from slow, circulating build-up."
        },
        {
            'name': "Zone 14 Occupancy Rate (Z_14)",
            'pillar': "Possession Architecture",
            'units': "Proportion (0.0 to 1.0)",
            'plain_meaning': "The percentage of final-third entries directed into the central 'golden zone' right outside the penalty box.",
            'math_def': "Proportion of successful final-third entry actions terminating within pitch coordinates X in [80, 102] and Y in [28, 52].",
            'significance': "Zone 14 is the highest-value non-penalty attacking zone in football. High occupancy correlates strongly with high non-shot threat generation."
        },
        {
            'name': "Third-Man Run Frequency (R_3rd)",
            'pillar': "Possession Architecture",
            'units': "Rate per 100 Possession Sequences",
            'plain_meaning': "How often a team uses rapid 'up-back-and-through' passing combinations to release a running teammate.",
            'math_def': "Frequency of Pass(A->B) -> One-Touch Pass(B->C) sequences (dwell time < 1.5 seconds) where Player C receives progressive distance X_C > X_B + 5m.",
            'significance': "Key tactical indicator of advanced positional play designed to unlock deep, compact low blocks."
        },
        {
            'name': "Level-State Dominance Ratio",
            'pillar': "Game-State Normalization",
            'units': "Ratio (0.0 to 1.0)",
            'plain_meaning': "How much of a team's tactical identity is exhibited when the score is tied (0-0, 1-1, etc.).",
            'math_def': "Proportion of total match active duration spent in level-score game states (Delta G == 0).",
            'significance': "Isolates true tactical baseline style from game-state desperation (e.g. trailing late) or time-wasting preservation (leading)."
        },
        {
            'name': "Defensive Composure Delta (Delta C_def)",
            'pillar': "Game-State Normalization",
            'units': "Meters (m)",
            'plain_meaning': "How much more or less defensive ground a team covers when trailing compared to when leading.",
            'math_def': "Difference in Turnover Spatial Displacement between trailing states (Delta G < 0) and leading states (Delta G > 0).",
            'significance': "Measures tactical discipline under adversity. Teams with near-zero deltas maintain composure regardless of the scoreline."
        },
        {
            'name': "Structural Entropy Delta (Delta C_ent)",
            'pillar': "Game-State Normalization",
            'units': "Nats",
            'plain_meaning': "How much passing rhythm and organization breaks down when chasing a deficit.",
            'math_def': "Difference in Pass Vector Angular Entropy between trailing game states and leading game states.",
            'significance': "Identifies teams that panic when trailing (erratic passes and low composure) versus teams that systematically adhere to their build-up principles."
        },
        {
            'name': "Delta nsxG (Non-Shot Expected Goal Differential)",
            'pillar': "Target Metric (Structural Dominance)",
            'units': "Expected Goal Differential per Match",
            'plain_meaning': "The net threat created through progressive passes, crosses, and carries into dangerous areas minus the threat conceded.",
            'math_def': "Computed across an empirical 12x8 Expected Threat (xT) transition matrix mapping pitch locations to forward danger probabilities.",
            'significance': "Provides a more stable, less noisy evaluation of tactical superiority than raw goals or single shot outcomes."
        },
        {
            'name': "Field Tilt (%)",
            'pillar': "Target Metric (Territorial Dominance)",
            'units': "Percentage (%)",
            'plain_meaning': "The percentage of final-third passes belonging to this team compared to their opponent.",
            'math_def': "Team Final Third Passes / (Team Final Third Passes + Opponent Final Third Passes) * 100.",
            'significance': "Quantifies territorial dominance and spatial compression, identifying which team controls where the game is played."
        }
    ]

    for m in metric_definitions:
        st.markdown(f"""
        <div class='metric-card' style='text-align:left; margin-bottom:12px; padding:14px;'>
            <div style='display:flex; justify-content:space-between; align-items:center;'>
                <b style='color:#58a6ff; font-size:15px;'>{m['name']}</b>
                <span style='background:#21262d; border:1px solid #30363d; border-radius:4px; padding:2px 8px; font-size:11px; color:#8b949e;'>{m['pillar']}</span>
            </div>
            <div style='margin-top:6px; font-size:13px; color:#c9d1d9;'>
                <b>Football Meaning:</b> {m['plain_meaning']}
            </div>
            <div style='margin-top:4px; font-size:12.5px; color:#8b949e;'>
                <b>Mathematical Formulation:</b> <code>{m['math_def']}</code> (Units: {m['units']})
            </div>
            <div style='margin-top:4px; font-size:12.5px; color:#10b981;'>
                <b>Tactical Significance:</b> {m['significance']}
            </div>
        </div>
        """, unsafe_allow_html=True)

# -------------------------------------------------------------
# APPLICATION FOOTER
# -------------------------------------------------------------
st.markdown("---")
st.caption("Tactico | Unsupervised Football Tactical Discovery & Game-Theoretic Engine | Data provided by StatsBomb Open Data (ODC-By v1.0) & Python Scientific Stack")
