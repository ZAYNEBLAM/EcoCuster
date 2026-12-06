
import os
from contextlib import contextmanager

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import psycopg2
import streamlit as st


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="EcoCluster | FinOps Command Center",
    page_icon="☁️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("☁️ EcoCluster FinOps Command Center")
st.caption("Cloud Cost Optimization • Monitoring • Forecasting")

# ============================================================
# 2. DATABASE CONNECTION
# ============================================================

def get_connection():
    database_url = os.environ.get("DATABASE_URL")

    if database_url:
        return psycopg2.connect(database_url)

    return psycopg2.connect(
        host=os.environ.get("POSTGRES_HOST", "postgres"),
        port=os.environ.get("POSTGRES_PORT", "5432"),
        dbname=os.environ.get("POSTGRES_DB", "finops_db"),
        user=os.environ.get("POSTGRES_USER", "finops"),
        password=os.environ.get("POSTGRES_PASSWORD", "finops123"),
    )


# ============================================================
# 3. CACHED SUMMARY DATA
#    Only SELECT queries. No writes to PostgreSQL.
# ============================================================

@st.cache_data(ttl=300)
def load_summary_tables():
    queries = {
        "findings": "SELECT * FROM vm_findings",
        "summary": "SELECT * FROM savings_summary",
        "spikes": "SELECT * FROM spike_alerts",
        "qa": "SELECT * FROM qa_validation_metrics",
        "forecast": "SELECT * FROM cost_forecast",
    }

    data = {}

    with get_connection() as conn:
        for name, query in queries.items():
            data[name] = pd.read_sql_query(query, conn)

    return data


# ============================================================
# 4. LAZY-LOADED VM TIME SERIES
#    Only one VM is loaded when selected.
# ============================================================

@st.cache_data(ttl=300)
def load_vm_timeseries(vm_id):
    query = """
        SELECT *
        FROM vm_hourly
        WHERE vm_id = %s
        ORDER BY hour_timestamp
    """

    with get_connection() as conn:
        return pd.read_sql_query(
            query,
            conn,
            params=(vm_id,),
        )


# ============================================================
# 5. LOAD DATA
# ============================================================

try:
    data = load_summary_tables()

    df_findings = data["findings"]
    df_summary = data["summary"]
    df_spikes = data["spikes"]
    df_qa = data["qa"]
    df_forecast = data["forecast"]

except Exception as error:
    st.error(f"Database connection failed: {error}")
    st.info(
        "Verify that EcoCluster_postgres is running "
        "and that the database tables exist."
    )
    st.stop()


if df_findings.empty:
    st.warning("No VM findings are available in PostgreSQL.")
    st.stop()


# ============================================================
# 6. SIDEBAR FILTERS
# ============================================================

st.sidebar.title("⚙️ Dashboard Controls")

if st.sidebar.button("🔄 Refresh Database Cache", use_container_width=True):
    st.cache_data.clear()
    st.rerun()

st.sidebar.divider()
st.sidebar.subheader("Global Filters")


def get_options(column):
    return sorted(
        df_findings[column].dropna().unique().tolist()
    )


sel_owners = st.sidebar.multiselect(
    "Owner / Team",
    options=get_options("owner"),
    default=get_options("owner"),
)

sel_envs = st.sidebar.multiselect(
    "Environment",
    options=get_options("env"),
    default=get_options("env"),
)

sel_roles = st.sidebar.multiselect(
    "Role",
    options=get_options("role"),
    default=get_options("role"),
)

sel_findings = st.sidebar.multiselect(
    "Finding Type",
    options=get_options("finding_type"),
    default=get_options("finding_type"),
)

# Apply all filters to the VM findings table.
f_df = df_findings[
    df_findings["owner"].isin(sel_owners)
    & df_findings["env"].isin(sel_envs)
    & df_findings["role"].isin(sel_roles)
    & df_findings["finding_type"].isin(sel_findings)
].copy()

# Keep alerts belonging to the filtered VMs.
selected_vm_ids = f_df["vm_id"].unique()

s_df = df_spikes[
    df_spikes["vm_id"].isin(selected_vm_ids)
].copy()

summary_df = df_summary[
    df_summary["owner"].isin(sel_owners)
    & df_summary["env"].isin(sel_envs)
    & df_summary["role"].isin(sel_roles)
].copy()


# ============================================================
# 7. GLOBAL KPI BANNER
# ============================================================

st.divider()
st.subheader("📊 Global FinOps KPIs")

total_spend = f_df["total_spend_usd"].sum()
total_savings = f_df["potential_savings_usd"].sum()

savings_pct = (
    total_savings / total_spend * 100
    if total_spend > 0 else 0
)

zombie_df = f_df[f_df["finding_type"] == "ZOMBIE"]
rightsize_df = f_df[f_df["finding_type"] == "RIGHT_SIZING"]

zombie_savings = zombie_df["potential_savings_usd"].sum()
rightsize_savings = rightsize_df["potential_savings_usd"].sum()

critical_count = (s_df["severity"] == "CRITICAL").sum()
high_count = (s_df["severity"] == "HIGH").sum()

k1, k2, k3, k4, k5 = st.columns(5)

k1.metric(
    "Total Monthly Spend",
    f"${total_spend:,.2f}",
    f"{len(f_df)} Active VMs",
)

k2.metric(
    "Potential Savings",
    f"${total_savings:,.2f}",
    f"-{savings_pct:.1f}% cost reduction",
)

k3.metric(
    "Zombie VM Waste",
    f"${zombie_savings:,.2f}",
    f"{len(zombie_df)} VMs to terminate",
)

k4.metric(
    "Right-Sizing Savings",
    f"${rightsize_savings:,.2f}",
    f"{len(rightsize_df)} VMs to downsize",
)

k5.metric(
    "Z-Score Spike Alerts",
    f"{len(s_df)} Alerts",
    f"{critical_count} CRITICAL / {high_count} HIGH",
)

st.caption(
    "All financial values are based on the project's estimated "
    "cloud pricing model. Filters apply to the global VM KPIs."
)

# ============================================================
# 8. FOUR DASHBOARD TABS
# ============================================================

tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Executive Cost & Savings",
    "🎯 Action Plan",
    "🔍 Telemetry & Spike Explorer",
    "📈 Forecast & QA",
])


# ============================================================
# TAB 1 — EXECUTIVE COST & SAVINGS
# ============================================================

with tab1:
    st.header("Executive Cost & Savings Cube")

    if f_df.empty:
        st.warning("No VMs match the selected filters.")
    else:
        owner_df = (
            f_df.groupby("owner", as_index=False)
            .agg(
                total_spend=("total_spend_usd", "sum"),
                potential_savings=("potential_savings_usd", "sum"),
            )
        )

        owner_df["net_optimized"] = (
            owner_df["total_spend"]
            - owner_df["potential_savings"]
        )

        st.subheader("Spend vs. Potential Savings by Owner")

        bar_df = owner_df.melt(
            id_vars="owner",
            value_vars=["net_optimized", "potential_savings"],
            var_name="cost_type",
            value_name="amount_usd",
        )

        fig_owner = px.bar(
            bar_df,
            x="owner",
            y="amount_usd",
            color="cost_type",
            barmode="stack",
            labels={
                "owner": "Owner",
                "amount_usd": "Amount (USD)",
                "cost_type": "Cost category",
            },
            color_discrete_map={
                "net_optimized": "#00CC96",
                "potential_savings": "#EF553B",
            },
        )

        fig_owner.update_layout(
            xaxis_tickangle=-30,
            legend_title="Cost Category",
        )

        st.plotly_chart(fig_owner, use_container_width=True)

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Spend Distribution by Finding")

            finding_spend = (
                f_df.groupby("finding_type", as_index=False)
                ["total_spend_usd"].sum()
            )

            fig_donut = px.pie(
                finding_spend,
                names="finding_type",
                values="total_spend_usd",
                hole=0.55,
                color="finding_type",
                color_discrete_map={
                    "ZOMBIE": "#EF553B",
                    "RIGHT_SIZING": "#FFA15A",
                    "OPTIMIZED": "#00CC96",
                },
            )

            st.plotly_chart(
                fig_donut,
                use_container_width=True,
            )

        with col2:
            st.subheader("Optimization Overview")

            st.metric(
                "Net Optimized Spend",
                f"${(total_spend - total_savings):,.2f}",
            )

            st.metric(
                "Total Potential Savings",
                f"${total_savings:,.2f}",
            )

            st.metric(
                "VMs Analyzed",
                len(f_df),
            )

        st.subheader("Team Savings Summary")

        st.dataframe(
            summary_df,
            use_container_width=True,
            hide_index=True,
        )


# ============================================================
# TAB 2 — ZOMBIE & RIGHT-SIZING ACTION PLAN
# ============================================================

with tab2:
    st.header("Zombie & Right-Sizing Action Plan")

    if f_df.empty:
        st.warning("No VM findings match the selected filters.")
    else:
        st.subheader("CPU vs. Memory Utilization")

        fig_scatter = px.scatter(
            f_df,
            x="cpu_p95",
            y="mem_p95",
            size="total_spend_usd",
            size_max=60,
            color="finding_type",
            hover_data=[
                "vm_id",
                "instance_type",
                "owner",
                "env",
                "total_spend_usd",
                "potential_savings_usd",
            ],
            color_discrete_map={
                "ZOMBIE": "#EF553B",
                "RIGHT_SIZING": "#FFA15A",
                "OPTIMIZED": "#00CC96",
            },
            labels={
                "cpu_p95": "CPU P95 (%)",
                "mem_p95": "Memory P95 (%)",
                "total_spend_usd": "Monthly Spend (USD)",
            },
        )

        fig_scatter.add_vline(
            x=5,
            line_dash="dot",
            line_color="red",
            annotation_text="Zombie CPU gate (5%)",
        )

        fig_scatter.add_vline(
            x=40,
            line_dash="dash",
            line_color="orange",
            annotation_text="Right-Sizing CPU gate (40%)",
        )

        fig_scatter.add_hline(
            y=45,
            line_dash="dash",
            line_color="orange",
            annotation_text="Right-Sizing RAM gate (45%)",
        )

        st.plotly_chart(
            fig_scatter,
            use_container_width=True,
        )

        st.subheader("VM Recommendations")

        display_columns = [
            "vm_id",
            "owner",
            "env",
            "role",
            "instance_type",
            "finding_type",
            "recommended_instance",
            "recommendation",
            "total_spend_usd",
            "potential_savings_usd",
            "confidence",
        ]

        st.dataframe(
            f_df[display_columns],
            use_container_width=True,
            hide_index=True,
        )

        csv_data = f_df.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="⬇️ Download FinOps Action Plan (CSV)",
            data=csv_data,
            file_name="ecocluster_finops_action_plan.csv",
            mime="text/csv",
            use_container_width=True,
        )


# ============================================================
# TAB 3 — TELEMETRY & Z-SCORE SPIKE EXPLORER
# ============================================================

with tab3:
    st.header("Telemetry & Z-Score Spike Explorer")

    if f_df.empty:
        st.warning("No VMs match the selected filters.")
    else:
        available_vms = sorted(f_df["vm_id"].unique())

        selected_vm = st.selectbox(
            "Select a Virtual Machine",
            options=available_vms,
        )

        vm_info = f_df[
            f_df["vm_id"] == selected_vm
        ].iloc[0]

        # Five metadata cards.
        m1, m2, m3, m4, m5 = st.columns(5)

        m1.metric(
            "Finding",
            str(vm_info["finding_type"]),
        )

        m2.metric(
            "Instance Type",
            str(vm_info["instance_type"]),
        )

        m3.metric(
            "Role / Environment",
            f"{vm_info['role']} / {vm_info['env']}",
        )

        m4.metric(
            "Idle Percentage",
            f"{vm_info['idle_pct']:.2f}%",
        )

        m5.metric(
            "Monthly Spend",
            f"${vm_info['total_spend_usd']:,.2f}",
        )

        st.caption(
            f"Recommended action: {vm_info['recommendation']} | "
            f"Potential savings: "
            f"${vm_info['potential_savings_usd']:,.2f}"
        )

        # Load only the selected VM's hourly rows.
        try:
            vm_ts = load_vm_timeseries(selected_vm)

        except Exception as error:
            st.error(f"Could not load VM telemetry: {error}")
            vm_ts = pd.DataFrame()

        if vm_ts.empty:
            st.warning("No hourly telemetry found for this VM.")
        else:
            st.subheader("Hourly CPU Timeline")

            vm_ts["hour_timestamp"] = pd.to_datetime(
                vm_ts["hour_timestamp"]
            )

            fig_cpu = go.Figure()

            fig_cpu.add_trace(
                go.Scatter(
                    x=vm_ts["hour_timestamp"],
                    y=vm_ts["cpu_max"],
                    mode="lines",
                    name="CPU Maximum",
                    line=dict(width=2),
                )
            )

            fig_cpu.add_trace(
                go.Scatter(
                    x=vm_ts["hour_timestamp"],
                    y=vm_ts["cpu_avg"],
                    mode="lines",
                    name="CPU Average",
                    line=dict(dash="dot", width=2),
                )
            )

            spikes_vm = df_spikes[
                df_spikes["vm_id"] == selected_vm
            ].copy()

            if not spikes_vm.empty:
                fig_cpu.add_trace(
                    go.Scatter(
                        x=spikes_vm["hour_timestamp"],
                        y=spikes_vm["cpu_max"],
                        mode="markers",
                        name="Spike Alert",
                        marker=dict(
                            symbol="diamond",
                            size=10,
                            color="red",
                        ),
                        text=spikes_vm["severity"],
                        customdata=spikes_vm[["z_score"]],
                        hovertemplate=(
                            "<b>%{text}</b><br>"
                            "Z-score: %{customdata[0]:.2f}"
                            "<extra></extra>"
                        ),
                    )
                )

            fig_cpu.update_layout(
                xaxis_title="Hour",
                yaxis_title="CPU Usage (%)",
                hovermode="x unified",
                legend_title="Telemetry",
            )

            st.plotly_chart(
                fig_cpu,
                use_container_width=True,
            )

            st.caption(
                f"{len(vm_ts)} hourly telemetry rows loaded "
                f"for {selected_vm}."
            )

        st.subheader("Spike Alert Records")

        filtered_alerts = s_df.copy()

        if not filtered_alerts.empty:
            filtered_alerts = filtered_alerts.sort_values(
                "hour_timestamp",
                ascending=False,
            )

        st.dataframe(
            filtered_alerts,
            use_container_width=True,
            hide_index=True,
        )


# ============================================================
# TAB 4 — SPEND FORECAST & QA VALIDATION
# ============================================================

with tab4:
    st.header("Spend Forecast & QA Validation")

    if df_forecast.empty:
        st.warning("No forecast records are available.")
    else:
        forecast = df_forecast.copy()

        forecast["forecast_date"] = pd.to_datetime(
            forecast["forecast_date"]
        )

        forecast["period_type"] = (
            forecast["period_type"].str.upper()
        )

        historical = forecast[
            forecast["period_type"] == "HISTORICAL"
        ]

        future = forecast[
            forecast["period_type"] == "FORECAST"
        ]

        march_spend = historical[
            historical["forecast_date"].dt.month == 3
        ]["baseline_spend_usd"].sum()

        april_future = future[
            (future["forecast_date"].dt.month == 4)
            & (future["forecast_date"].dt.day <= 14)
        ]

        april_baseline = april_future[
            "baseline_spend_usd"
        ].sum()

        april_savings = april_future[
            "daily_savings_usd"
        ].sum()

        st.subheader("Forecast KPIs")

        f1, f2, f3 = st.columns(3)

        f1.metric(
            "March Historical Spend",
            f"${march_spend:,.2f}",
        )

        f2.metric(
            "April Forecast Baseline",
            f"${april_baseline:,.2f}",
        )

        f3.metric(
            "April Potential Savings",
            f"${april_savings:,.2f}",
        )

        st.subheader("44-Day Baseline vs. Optimized Forecast")

        fig_forecast = go.Figure()

        fig_forecast.add_trace(
            go.Scatter(
                x=forecast["forecast_date"],
                y=forecast["baseline_spend_usd"],
                mode="lines",
                name="Baseline Spend",
                line=dict(color="#EF553B", width=2),
            )
        )

        fig_forecast.add_trace(
            go.Scatter(
                x=forecast["forecast_date"],
                y=forecast["optimized_spend_usd"],
                mode="lines",
                name="Optimized Spend",
                line=dict(color="#00CC96", width=2),
                fill="tonexty",
                fillcolor="rgba(0,204,150,0.15)",
            )
        )

        if not future.empty:
            transition_date = future["forecast_date"].min()

            fig_forecast.add_vline(
                x=transition_date,
                line_dash="dash",
                line_color="gray",
                annotation_text="Forecast starts",
            )

        fig_forecast.update_layout(
            xaxis_title="Date",
            yaxis_title="Daily Spend (USD)",
            hovermode="x unified",
            legend_title="Cost Scenario",
        )

        st.plotly_chart(
            fig_forecast,
            use_container_width=True,
        )

    st.divider()
    st.subheader("QA Validation Scorecard")

    if df_qa.empty:
        st.warning("No QA validation metrics available.")
    else:
        st.dataframe(
            df_qa,
            use_container_width=True,
            hide_index=True,
        )

        qa_chart = df_qa.melt(
            id_vars="finding_class",
            value_vars=[
                "precision_pct",
                "recall_pct",
                "f1_score",
            ],
            var_name="metric",
            value_name="score",
        )

        fig_qa = px.bar(
            qa_chart,
            x="finding_class",
            y="score",
            color="metric",
            barmode="group",
            labels={
                "finding_class": "Finding Class",
                "score": "Score (%)",
                "metric": "QA Metric",
            },
            color_discrete_sequence=[
                "#636EFA",
                "#00CC96",
                "#FFA15A",
            ],
        )

        fig_qa.update_yaxes(range=[0, 105])

        st.plotly_chart(
            fig_qa,
            use_container_width=True,
        )


# ============================================================
# 9. FOOTER
# ============================================================

st.divider()

st.caption(
    "EcoCluster | Cloud FinOps Platform | Phase 6 "
    "— Read-only dashboard | PostgreSQL + PySpark + Streamlit"
)
