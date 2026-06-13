"""
IPL Match Win Predictor — Streamlit App
Author: Gowthami Kamatam
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go
import plotly.express as px

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="IPL Win Predictor",
    page_icon="🏏",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #0e1117; }
    .metric-card {
        background: linear-gradient(135deg, #1e3a5f, #0d2137);
        border: 1px solid #1f6feb;
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        margin: 8px 0;
    }
    .win-prob {
        font-size: 3.5rem;
        font-weight: 800;
        background: linear-gradient(90deg, #3fb950, #58a6ff);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .team-name {
        font-size: 1.2rem;
        font-weight: 600;
        color: #e6edf3;
    }
    .stButton > button {
        width: 100%;
        background: linear-gradient(90deg, #238636, #1f6feb);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 12px;
        font-size: 1.1rem;
        font-weight: 600;
        cursor: pointer;
    }
</style>
""", unsafe_allow_html=True)

# ── Load model and encoders ───────────────────────────────────────────────────
@st.cache_resource
def load_model():
    model = joblib.load("model/ipl_win_predictor.pkl")
    team_encoder = joblib.load("model/team_encoder.pkl")
    venue_encoder = joblib.load("model/venue_encoder.pkl")
    teams = joblib.load("model/teams.pkl")
    venues = joblib.load("model/venues.pkl")
    features = joblib.load("model/features.pkl")
    return model, team_encoder, venue_encoder, teams, venues, features

try:
    model, team_encoder, venue_encoder, teams, venues, features = load_model()
    model_loaded = True
except Exception as e:
    model_loaded = False
    st.error(f"Model not found. Run train_model.py first. Error: {e}")

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("# 🏏 IPL Match Win Predictor")
st.markdown("*Predict the probability of winning based on current match situation*")
st.divider()

if model_loaded:

    # ── Sidebar inputs ────────────────────────────────────────────────────────
    with st.sidebar:
        st.markdown("## ⚙️ Match Situation")
        st.markdown("Enter the current match state:")

        batting_team = st.selectbox(
            "🏏 Batting Team (Chasing)",
            options=sorted(teams),
            index=0
        )

        bowling_teams = [t for t in sorted(teams) if t != batting_team]
        bowling_team = st.selectbox(
            "🎯 Bowling Team (Defending)",
            options=bowling_teams,
            index=0
        )

        venue = st.selectbox(
            "🏟️ Venue",
            options=sorted(venues),
            index=0
        )

        st.divider()
        st.markdown("### 📊 Current Score")

        target = st.number_input(
            "🎯 Target Score",
            min_value=50, max_value=280,
            value=180, step=1
        )

        current_score = st.number_input(
            "🏏 Current Score",
            min_value=0, max_value=target - 1,
            value=100, step=1
        )

        wickets_fallen = st.slider(
            "❌ Wickets Fallen",
            min_value=0, max_value=9,
            value=3
        )

        overs_completed = st.slider(
            "⏱️ Overs Completed",
            min_value=5, max_value=19,
            value=12
        )

        predict_btn = st.button("🔮 Predict Win Probability", type="primary")

    # ── Main area ─────────────────────────────────────────────────────────────
    col1, col2, col3 = st.columns(3)

    # Derived values
    balls_bowled = overs_completed * 6
    balls_remaining = 120 - balls_bowled
    runs_remaining = target - current_score
    current_rr = current_score / (balls_bowled / 6) if balls_bowled > 0 else 0
    required_rr = runs_remaining / (balls_remaining / 6) if balls_remaining > 0 else 999

    with col1:
        st.metric("🎯 Target", target)
        st.metric("🏏 Current Score", f"{current_score}/{wickets_fallen}")

    with col2:
        st.metric("📊 Runs Needed", runs_remaining)
        st.metric("🏃 Balls Remaining", balls_remaining)

    with col3:
        st.metric("📈 Current RR", f"{current_rr:.2f}")
        st.metric("📉 Required RR", f"{required_rr:.2f}")

    st.divider()

    if predict_btn:
        # ── Prediction ────────────────────────────────────────────────────────
        batting_enc = team_encoder.transform([batting_team])[0]
        bowling_enc = team_encoder.transform([bowling_team])[0]
        venue_clean = venue if venue in venues else venues[0]
        venue_enc = venue_encoder.transform([venue_clean])[0]

        input_data = pd.DataFrame([[
            batting_enc,
            bowling_enc,
            venue_enc,
            current_score,
            wickets_fallen,
            overs_completed,
            runs_remaining,
            balls_remaining,
            current_rr,
            required_rr,
            target
        ]], columns=features)

        prob = model.predict_proba(input_data)[0]
        batting_win_prob = prob[1] * 100
        bowling_win_prob = prob[0] * 100

        # ── Win probability display ───────────────────────────────────────────
        st.markdown("## 🎯 Win Probability")

        pcol1, pcol2 = st.columns(2)

        with pcol1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="team-name">🏏 {batting_team}</div>
                <div class="win-prob">{batting_win_prob:.1f}%</div>
                <div style="color:#8b949e">Chasing</div>
            </div>
            """, unsafe_allow_html=True)

        with pcol2:
            st.markdown(f"""
            <div class="metric-card">
                <div class="team-name">🎯 {bowling_team}</div>
                <div class="win-prob" style="background:linear-gradient(90deg,#f85149,#a371f7);-webkit-background-clip:text">{bowling_win_prob:.1f}%</div>
                <div style="color:#8b949e">Defending</div>
            </div>
            """, unsafe_allow_html=True)

        # ── Probability gauge ─────────────────────────────────────────────────
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=batting_win_prob,
            domain={"x": [0, 1], "y": [0, 1]},
            title={"text": f"{batting_team} Win Probability", "font": {"size": 16, "color": "#e6edf3"}},
            number={"suffix": "%", "font": {"size": 40, "color": "#3fb950"}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": "#8b949e"},
                "bar": {"color": "#3fb950"},
                "bgcolor": "#161b22",
                "bordercolor": "#30363d",
                "steps": [
                    {"range": [0, 30], "color": "#3d1a1a"},
                    {"range": [30, 50], "color": "#2d2a1a"},
                    {"range": [50, 70], "color": "#1a2d1a"},
                    {"range": [70, 100], "color": "#0d3a1a"},
                ],
                "threshold": {
                    "line": {"color": "#58a6ff", "width": 3},
                    "thickness": 0.75,
                    "value": 50
                }
            }
        ))

        fig_gauge.update_layout(
            paper_bgcolor="#0e1117",
            font_color="#e6edf3",
            height=300,
            margin=dict(t=60, b=20, l=20, r=20)
        )

        st.plotly_chart(fig_gauge, use_container_width=True)

        # ── Match situation analysis ──────────────────────────────────────────
        st.markdown("## 📊 Match Situation Analysis")

        acol1, acol2 = st.columns(2)

        with acol1:
            # Run rate comparison
            fig_rr = go.Figure()
            fig_rr.add_trace(go.Bar(
                x=["Current Run Rate", "Required Run Rate"],
                y=[current_rr, required_rr],
                marker_color=["#3fb950" if current_rr >= required_rr else "#f85149", "#58a6ff"],
                text=[f"{current_rr:.2f}", f"{required_rr:.2f}"],
                textposition="auto"
            ))
            fig_rr.update_layout(
                title="Run Rate Analysis",
                paper_bgcolor="#0e1117",
                plot_bgcolor="#161b22",
                font_color="#e6edf3",
                height=280,
                margin=dict(t=40, b=20, l=20, r=20),
                showlegend=False
            )
            st.plotly_chart(fig_rr, use_container_width=True)

        with acol2:
            # Resources remaining
            wickets_remaining = 10 - wickets_fallen
            balls_used = balls_bowled
            balls_left = balls_remaining

            fig_res = go.Figure()
            fig_res.add_trace(go.Bar(
                name="Used",
                x=["Wickets", "Balls"],
                y=[wickets_fallen, balls_used],
                marker_color="#f85149"
            ))
            fig_res.add_trace(go.Bar(
                name="Remaining",
                x=["Wickets", "Balls"],
                y=[wickets_remaining, balls_left],
                marker_color="#3fb950"
            ))
            fig_res.update_layout(
                barmode="stack",
                title="Resources Remaining",
                paper_bgcolor="#0e1117",
                plot_bgcolor="#161b22",
                font_color="#e6edf3",
                height=280,
                margin=dict(t=40, b=20, l=20, r=20),
                legend=dict(bgcolor="#161b22", bordercolor="#30363d")
            )
            st.plotly_chart(fig_res, use_container_width=True)

        # ── Situation verdict ─────────────────────────────────────────────────
        st.markdown("### 🎯 Situation Verdict")

        if batting_win_prob >= 70:
            verdict = f"✅ **{batting_team}** are in a commanding position. Chasing team is well ahead of the required rate."
            color = "#1a3a1a"
            border = "#3fb950"
        elif batting_win_prob >= 55:
            verdict = f"📈 **{batting_team}** have a slight edge but the match is still competitive."
            color = "#1a2d1a"
            border = "#d29922"
        elif batting_win_prob >= 45:
            verdict = f"⚔️ **Neck and neck!** Both teams have almost equal chances. Any over can change the game."
            color = "#2d2a1a"
            border = "#d29922"
        elif batting_win_prob >= 30:
            verdict = f"📉 **{bowling_team}** have the upper hand. {batting_team} need a big partnership urgently."
            color = "#2d1a1a"
            border = "#f85149"
        else:
            verdict = f"❌ **{bowling_team}** are in complete control. {batting_team} need a miracle finish."
            color = "#3a0d0d"
            border = "#f85149"

        st.markdown(f"""
        <div style="background:{color};border:1px solid {border};border-radius:10px;padding:16px;margin-top:10px">
            {verdict}
        </div>
        """, unsafe_allow_html=True)

else:
    st.info("👆 Run `python train_model.py` first to train the model, then restart the app.")
