
from pathlib import Path
import json
import warnings

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import networkx as nx


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="FraudGraph-AI | Fraud Intelligence",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent
REPORTS = ROOT / "reports"
PROCESSED = ROOT / "data" / "processed"


# ============================================================
# 2. CUSTOM CSS
# ============================================================

st.markdown("""
<style>
    .stApp {
        background-color: #0e1525;
        color: #e8edf5;
    }

    [data-testid="stSidebar"] {
        background-color: #111c2e;
        border-right: 1px solid #263449;
    }

    [data-testid="stSidebar"] h1 {
        color: #42d4a5;
        font-size: 25px;
    }

    [data-testid="stSidebar"] p {
        color: #aab8ca;
    }

    h1, h2, h3 {
        color: #e8edf5;
    }

    div[data-testid="stMetric"] {
        background-color: #18263a;
        border: 1px solid #263b52;
        padding: 18px;
        border-radius: 12px;
    }

    div[data-testid="stMetric"] label {
        color: #aab8ca;
    }

    div[data-testid="stMetricValue"] {
        color: #42d4a5;
    }

    div[data-testid="stDataFrame"] {
        border: 1px solid #263b52;
        border-radius: 8px;
    }

    div[role="radiogroup"] input[type="radio"] {
        display: none !important;
    }

    div[role="radiogroup"] label > div:first-child {
        display: none !important;
    }

    div[role="radiogroup"] label {
        background-color: transparent;
        border-radius: 8px;
        padding: 12px 14px;
        margin-bottom: 6px;
        cursor: pointer;
        transition: background-color 0.2s ease;
    }

    div[role="radiogroup"] label:hover {
        background-color: #263449;
    }

    div[role="radiogroup"] label:has(input:checked) {
        background-color: #174b45;
        border-left: 4px solid #42d4a5;
    }

    div[role="radiogroup"] label p {
        color: #e8edf5;
        font-size: 15px;
        font-weight: 500;
    }

    hr {
        border-color: #263449;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================
# 3. DATA LOADING FUNCTIONS
# ============================================================

@st.cache_data
def load_csv(filename, folder="reports"):
    if folder == "processed":
        path = PROCESSED / filename
    else:
        path = REPORTS / filename

    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()

    try:
        return pd.read_csv(path)
    except (
        pd.errors.EmptyDataError,
        pd.errors.ParserError,
        OSError
    ):
        return pd.DataFrame()


@st.cache_data
def load_json(filename):
    path = REPORTS / filename

    if not path.exists() or path.stat().st_size == 0:
        return {}

    try:
        with open(path, "r", encoding="utf-8") as file:
            return json.load(file)
    except (json.JSONDecodeError, OSError):
        return {}


def first_existing_column(df, candidates):
    for column in candidates:
        if column in df.columns:
            return column
    return None


def show_download(df, filename):
    if not df.empty:
        st.download_button(
            label=f"⬇️ Download {filename}",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name=filename,
            mime="text/csv"
        )


def show_empty_message(message="No data available yet."):
    st.info(message)


def safe_number(value, default=0):
    try:
        if value is None:
            return default
        return float(value)
    except (ValueError, TypeError):
        return default


def format_percentage(value):
    return f"{safe_number(value) * 100:.2f}%"


def display_table(df, message="No records available."):
    if df.empty:
        show_empty_message(message)
    else:
        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True
        )


# ============================================================
# 4. LOAD PROJECT DATA
# ============================================================

metrics = load_json("graph_enhanced_metrics.json")

predictions = load_csv("graph_enhanced_predictions.csv")
feature_importance = load_csv("graph_enhanced_feature_importance.csv")

account_graph = load_csv(
    "account_graph_features.csv",
    folder="processed"
)

edge_graph = load_csv(
    "edge_graph_features.csv",
    folder="processed"
)

fraud_accounts = load_csv("fraud_ring_account_report.csv")
fraud_components = load_csv("fraud_ring_component_report.csv")
suspicious_groups = load_csv("suspicious_fraud_groups.csv")
cycles = load_csv("circular_transaction_patterns.csv")
centrality = load_csv("account_network_centrality.csv")


# ============================================================
# 5. SIDEBAR NAVIGATION
# ============================================================

st.sidebar.title("🛡️ FraudGraph-AI")
st.sidebar.caption("Fraud Intelligence Platform")

st.sidebar.divider()

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Fraud Predictions",
        "Graph Analytics",
        "Fraud Ring Investigation",
        "Network Analysis",
        "Reports"
    ],
    label_visibility="collapsed"
)

st.sidebar.divider()

st.sidebar.markdown("""
**AI-Powered Financial Fraud Intelligence**

- Machine Learning
- Graph Analytics
- Fraud Ring Detection
- Network Investigation
""")

st.sidebar.caption("FraudGraph-AI | Project Dashboard")


# ============================================================
# 6. OVERVIEW PAGE
# ============================================================

if page == "Overview":

    st.title("🛡️ FraudGraph-AI")

    st.subheader(
        "AI-Powered Financial Fraud Detection and Network Intelligence"
    )

    st.markdown("""
    FraudGraph-AI combines machine learning and graph analytics
    to identify suspicious financial transactions, detect
    potentially fraudulent account groups, and investigate
    transaction networks.
    """)

    st.divider()

    total_transactions = len(predictions)

    fraud_count = 0

    if not predictions.empty and "Predicted" in predictions.columns:
        fraud_count = int(
            (
                pd.to_numeric(
                    predictions["Predicted"],
                    errors="coerce"
                ) == 1
            ).sum()
        )

    total_accounts = len(fraud_accounts)

    if not fraud_accounts.empty:
        account_id_col = first_existing_column(
            fraud_accounts,
            ["account", "account_id", "nameOrig", "node", "Account"]
        )

        if account_id_col:
            total_accounts = fraud_accounts[account_id_col].nunique()

    total_groups = len(suspicious_groups)
    total_nodes = len(account_graph)
    total_edges = len(edge_graph)

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Transactions Analyzed",
        f"{total_transactions:,}"
    )

    col2.metric(
        "Predicted Fraud Transactions",
        f"{fraud_count:,}"
    )

    col3.metric(
        "Fraud-Associated Accounts",
        f"{total_accounts:,}"
    )

    col4, col5, col6 = st.columns(3)

    col4.metric(
        "Potential Suspicious Groups",
        f"{total_groups:,}"
    )

    col5.metric(
        "Graph Nodes",
        f"{total_nodes:,}"
    )

    col6.metric(
        "Graph Edges",
        f"{total_edges:,}"
    )

    st.divider()

    st.subheader("Graph-Enhanced XGBoost Performance")

    if metrics:

        precision = safe_number(metrics.get("Precision"))
        recall = safe_number(metrics.get("Recall"))
        f1 = safe_number(metrics.get("F1 Score"))
        pr_auc = safe_number(metrics.get("PR-AUC"))
        roc_auc = safe_number(metrics.get("ROC-AUC"))

        c1, c2, c3, c4, c5 = st.columns(5)

        c1.metric("Precision", format_percentage(precision))
        c2.metric("Recall", format_percentage(recall))
        c3.metric("F1 Score", format_percentage(f1))
        c4.metric("PR-AUC", format_percentage(pr_auc))
        c5.metric("ROC-AUC", format_percentage(roc_auc))

        st.caption(
            f"Decision Threshold: {safe_number(metrics.get('Threshold')):.4f}"
        )

    else:
        show_empty_message(
            "Model metrics file not found. "
            "Expected: reports/graph_enhanced_metrics.json"
        )

    st.divider()

    st.subheader("Project Architecture")

    architecture = [
        "Transaction Dataset",
        "Data Preprocessing",
        "Temporal XGBoost Model",
        "Graph Feature Engineering",
        "Graph-Enhanced XGBoost",
        "Fraud Ring Detection",
        "Streamlit Dashboard"
    ]

    for index, step in enumerate(architecture):
        st.markdown(f"**{index + 1}.** {step}")

    st.caption(
        "Dashboard statistics are calculated from available project output files."
    )


# ============================================================
# 7. FRAUD PREDICTIONS PAGE
# ============================================================

elif page == "Fraud Predictions":

    st.title("🚨 Fraud Predictions")

    st.markdown("""
    Explore the predictions generated by the
    Graph-Enhanced XGBoost model.
    """)

    if predictions.empty:

        show_empty_message(
            "Prediction data not found. "
            "Expected: reports/graph_enhanced_predictions.csv"
        )

    else:

        required_columns = [
            "Actual",
            "Fraud_Probability",
            "Predicted"
        ]

        missing_columns = [
            col for col in required_columns
            if col not in predictions.columns
        ]

        if missing_columns:

            st.warning(
                f"Missing prediction columns: {', '.join(missing_columns)}"
            )

            st.write("Available columns:", list(predictions.columns))

        else:

            df = predictions.copy()

            for column in required_columns:
                df[column] = pd.to_numeric(
                    df[column],
                    errors="coerce"
                )

            df = df.dropna(subset=required_columns)

            total = len(df)

            predicted_fraud = int((df["Predicted"] == 1).sum())
            predicted_normal = int((df["Predicted"] == 0).sum())

            col1, col2, col3 = st.columns(3)

            col1.metric("Total Predictions", f"{total:,}")
            col2.metric("Predicted Fraud", f"{predicted_fraud:,}")
            col3.metric("Predicted Normal", f"{predicted_normal:,}")

            st.divider()

            st.subheader("Prediction Distribution")

            distribution = pd.DataFrame({
                "Transaction Type": ["Fraud", "Normal"],
                "Count": [predicted_fraud, predicted_normal]
            })

            fig = px.pie(
                distribution,
                names="Transaction Type",
                values="Count",
                hole=0.55,
                title="Fraud vs Normal Predictions",
                template="plotly_dark"
            )

            st.plotly_chart(fig, use_container_width=True)

            st.divider()

            st.subheader("Fraud Probability Distribution")

            fig = px.histogram(
                df,
                x="Fraud_Probability",
                nbins=40,
                title="Distribution of Predicted Fraud Probabilities",
                template="plotly_dark"
            )

            st.plotly_chart(fig, use_container_width=True)

            st.divider()

            st.subheader("Transaction Prediction Records")

            prediction_filter = st.selectbox(
                "Filter Transactions",
                [
                    "All Transactions",
                    "Predicted Fraud",
                    "Predicted Normal"
                ]
            )

            if prediction_filter == "Predicted Fraud":
                filtered = df[df["Predicted"] == 1]

            elif prediction_filter == "Predicted Normal":
                filtered = df[df["Predicted"] == 0]

            else:
                filtered = df

            st.write(f"Showing {len(filtered):,} records")

            st.dataframe(
                filtered,
                use_container_width=True,
                hide_index=True
            )

            show_download(
                filtered,
                "filtered_fraud_predictions.csv"
            )

            st.divider()

            st.subheader("Actual vs Predicted Fraud")

            comparison = pd.crosstab(
                df["Actual"],
                df["Predicted"],
                rownames=["Actual"],
                colnames=["Predicted"]
            )

            st.dataframe(
                comparison,
                use_container_width=True
            )


# ============================================================
# 8. GRAPH ANALYTICS PAGE
# ============================================================

elif page == "Graph Analytics":

    st.title("🔗 Graph Analytics")

    st.markdown("""
    Analyze transaction relationships, account activity,
    and graph-based features used by the fraud detection model.
    """)

    # --------------------------------------------------------
    # ACCOUNT GRAPH FEATURES
    # --------------------------------------------------------

    st.subheader("Account Graph Features")

    if account_graph.empty:

        show_empty_message(
            "Account graph feature data is not available."
        )

    else:

        st.metric(
            "Total Accounts",
            f"{len(account_graph):,}"
        )

        feature_descriptions = {
            "account": "Unique account identifier",
            "sender_transaction_count":
                "Total transactions initiated by the account",
            "sender_unique_receivers":
                "Number of unique receiving accounts",
            "sender_total_amount":
                "Total amount sent by the account",
            "sender_avg_amount":
                "Average amount sent per transaction",
            "sender_max_amount":
                "Maximum amount sent in a transaction",
            "receiver_transaction_count":
                "Total transactions received by the account",
            "receiver_unique_senders":
                "Number of unique sending accounts",
            "receiver_total_amount":
                "Total amount received by the account",
            "receiver_avg_amount":
                "Average amount received per transaction",
            "receiver_max_amount":
                "Maximum amount received in a transaction",
            "graph_in_degree":
                "Number of incoming account connections",
            "graph_out_degree":
                "Number of outgoing account connections",
            "graph_total_degree":
                "Total incoming and outgoing connections"
        }

        feature_table = pd.DataFrame({
            "Feature Name": account_graph.columns,
            "Description": [
                feature_descriptions.get(
                    column,
                    "Graph-based account feature"
                )
                for column in account_graph.columns
            ],
            "Data Type": [
                str(account_graph[column].dtype)
                for column in account_graph.columns
            ]
        })

        st.markdown("#### Available Graph Features")

        st.dataframe(
            feature_table,
            use_container_width=True,
            hide_index=True
        )

        st.markdown("#### Account Feature Data")

        st.dataframe(
            account_graph.head(20),
            use_container_width=True,
            hide_index=True
        )

        show_download(
            account_graph,
            "account_graph_features.csv"
        )

    st.divider()

    # --------------------------------------------------------
    # EDGE GRAPH FEATURES
    # --------------------------------------------------------

    st.subheader("Transaction Relationship Features")

    if edge_graph.empty:

        show_empty_message(
            "Edge graph feature data is not available."
        )

    else:

        col1, col2 = st.columns(2)

        col1.metric(
            "Transaction Relationships",
            f"{len(edge_graph):,}"
        )

        col2.metric(
            "Relationship Features",
            f"{len(edge_graph.columns):,}"
        )

        st.markdown("#### Available Edge Features")

        edge_feature_table = pd.DataFrame({
            "Feature Name": edge_graph.columns,
            "Data Type": [
                str(edge_graph[column].dtype)
                for column in edge_graph.columns
            ]
        })

        st.dataframe(
            edge_feature_table,
            use_container_width=True,
            hide_index=True
        )

        st.markdown("#### Relationship Data")

        st.dataframe(
            edge_graph.head(20),
            use_container_width=True,
            hide_index=True
        )

        show_download(
            edge_graph,
            "edge_graph_features.csv"
        )

    st.divider()

    # --------------------------------------------------------
    # FEATURE IMPORTANCE
    # --------------------------------------------------------

    st.subheader("Model Feature Importance")

    if feature_importance.empty:

        show_empty_message(
            "Feature importance report is not available."
        )

    else:

        feature_col = first_existing_column(
            feature_importance,
            ["Feature", "feature", "Feature_Name", "feature_name"]
        )

        importance_col = first_existing_column(
            feature_importance,
            ["Importance", "importance", "Weight", "weight"]
        )

        if feature_col and importance_col:

            importance_df = feature_importance.copy()

            importance_df[importance_col] = pd.to_numeric(
                importance_df[importance_col],
                errors="coerce"
            )

            importance_df = importance_df.dropna(
                subset=[importance_col]
            ).sort_values(
                importance_col,
                ascending=False
            ).head(20)

            fig = px.bar(
                importance_df,
                x=importance_col,
                y=feature_col,
                orientation="h",
                title="Top 20 Important Features",
                template="plotly_dark"
            )

            fig.update_layout(
                yaxis={"categoryorder": "total ascending"}
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        else:

            st.warning(
                "Could not identify feature and importance columns."
            )

            st.dataframe(
                feature_importance,
                use_container_width=True
            )

        show_download(
            feature_importance,
            "graph_enhanced_feature_importance.csv"
        )

    st.divider()

    # --------------------------------------------------------
    # CIRCULAR TRANSACTION PATTERNS
    # --------------------------------------------------------

    st.subheader("Circular Transaction Patterns")

    if cycles.empty:

        st.metric("Circular Patterns Detected", 0)

        st.info(
            "No circular transaction patterns were detected "
            "in the selected network analysis."
        )

        st.caption(
            "Only a subset of accounts was analyzed; "
            "other cycles may exist elsewhere in the full network."
        )

    else:

        st.metric(
            "Circular Patterns Detected",
            f"{len(cycles):,}"
        )

        if "cycle_length" in cycles.columns:

            cycle_counts = (
                cycles["cycle_length"]
                .value_counts()
                .sort_index()
                .reset_index()
            )

            cycle_counts.columns = [
                "Cycle Length",
                "Count"
            ]

            fig = px.bar(
                cycle_counts,
                x="Cycle Length",
                y="Count",
                title="Cycle Length Distribution",
                template="plotly_dark"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        st.subheader("Detected Cycles")

        display_table(cycles)

        show_download(
            cycles,
            "circular_transaction_patterns.csv"
        )


# ============================================================
# 9. FRAUD RING INVESTIGATION PAGE
# ============================================================

elif page == "Fraud Ring Investigation":

    st.title("🕵️ Fraud Ring Investigation")

    st.markdown("""
    Investigate potentially suspicious account groups
    identified through transaction network analysis.
    """)

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Fraud-Associated Accounts",
        f"{len(fraud_accounts):,}"
    )

    col2.metric(
        "Connected Components",
        f"{len(fraud_components):,}"
    )

    col3.metric(
        "Potential Suspicious Groups",
        f"{len(suspicious_groups):,}"
    )

    st.divider()

    st.subheader("Fraud-Associated Accounts")

    if fraud_accounts.empty:

        show_empty_message(
            "Fraud-associated account report is not available."
        )

    else:

        st.dataframe(
            fraud_accounts,
            use_container_width=True,
            hide_index=True
        )

        show_download(
            fraud_accounts,
            "fraud_ring_account_report.csv"
        )

    st.divider()

    st.subheader("Potential Suspicious Groups")

    if suspicious_groups.empty:

        show_empty_message(
            "No suspicious group records are available."
        )

    else:

        st.dataframe(
            suspicious_groups,
            use_container_width=True,
            hide_index=True
        )

        show_download(
            suspicious_groups,
            "suspicious_fraud_groups.csv"
        )

    st.divider()

    st.subheader("Connected Component Analysis")

    if fraud_components.empty:

        show_empty_message(
            "Fraud component report is not available."
        )

    else:

        st.dataframe(
            fraud_components,
            use_container_width=True,
            hide_index=True
        )

        show_download(
            fraud_components,
            "fraud_ring_component_report.csv"
        )

    st.warning(
        "Investigation note: These groups are potential candidates "
        "for further review, not confirmed criminal fraud rings. "
        "The analysis uses historical fraud-associated accounts."
    )


# ============================================================
# 10. NETWORK ANALYSIS PAGE
# ============================================================

elif page == "Network Analysis":

    st.title("🌐 Transaction Network Analysis")

    st.markdown("""
    Explore relationships between sender and receiver accounts
    using transaction network data.
    """)

    if edge_graph.empty:

        show_empty_message(
            "Transaction edge data is not available. "
            "Expected: data/processed/edge_graph_features.csv"
        )

    else:

        source_col = first_existing_column(
            edge_graph,
            [
                "nameOrig",
                "source",
                "Source",
                "sender",
                "sender_id",
                "origin"
            ]
        )

        target_col = first_existing_column(
            edge_graph,
            [
                "nameDest",
                "target",
                "Target",
                "receiver",
                "receiver_id",
                "destination"
            ]
        )

        if not source_col or not target_col:

            st.warning(
                "Could not identify sender and receiver columns "
                "in edge_graph_features.csv."
            )

            st.write(
                "Available columns:",
                list(edge_graph.columns)
            )

            st.dataframe(
                edge_graph.head(100),
                use_container_width=True
            )

        else:

            network_df = edge_graph[
                [source_col, target_col]
            ].dropna().copy()

            network_df[source_col] = (
                network_df[source_col].astype(str)
            )

            network_df[target_col] = (
                network_df[target_col].astype(str)
            )

            network_df = network_df[
                network_df[source_col] != network_df[target_col]
            ]

            total_relationships = len(network_df)

            unique_accounts = pd.unique(
                pd.concat([
                    network_df[source_col],
                    network_df[target_col]
                ])
            )

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Transaction Relationships",
                f"{total_relationships:,}"
            )

            col2.metric(
                "Unique Accounts",
                f"{len(unique_accounts):,}"
            )

            col3.metric(
                "Network Data Rows",
                f"{len(edge_graph):,}"
            )

            st.divider()

            st.subheader("Account Relationship Visualization")

            st.caption(
                "For readability, the visualization displays a limited "
                "sample of the available transaction relationships."
            )

            max_edges = st.slider(
                "Number of relationships to visualize",
                min_value=10,
                max_value=min(500, max(10, len(network_df))),
                value=min(100, max(10, len(network_df))),
                step=10
            )

            graph_sample = network_df.head(max_edges)

            G = nx.from_pandas_edgelist(
                graph_sample,
                source=source_col,
                target=target_col,
                create_using=nx.DiGraph()
            )

            if G.number_of_nodes() > 0:

                positions = nx.spring_layout(
                    G,
                    seed=42,
                    k=0.5,
                    iterations=30
                )

                edge_x = []
                edge_y = []

                for source, target in G.edges():

                    x0, y0 = positions[source]
                    x1, y1 = positions[target]

                    edge_x.extend([x0, x1, None])
                    edge_y.extend([y0, y1, None])

                edge_trace = go.Scatter(
                    x=edge_x,
                    y=edge_y,
                    mode="lines",
                    line=dict(
                        width=0.7,
                        color="#55708f"
                    ),
                    hoverinfo="none"
                )

                node_x = []
                node_y = []
                node_text = []
                node_degree = []

                for node in G.nodes():

                    x, y = positions[node]

                    node_x.append(x)
                    node_y.append(y)
                    node_text.append(str(node))
                    node_degree.append(G.degree(node))

                node_trace = go.Scatter(
                    x=node_x,
                    y=node_y,
                    mode="markers",
                    hoverinfo="text",
                    text=node_text,
                    marker=dict(
                        size=[
                            8 + min(degree * 2, 15)
                            for degree in node_degree
                        ],
                        color=node_degree,
                        colorscale="Viridis",
                        showscale=True,
                        colorbar=dict(title="Connections"),
                        line=dict(
                            width=1,
                            color="#e8edf5"
                        )
                    )
                )

                fig = go.Figure(
                    data=[edge_trace, node_trace]
                )

                fig.update_layout(
                    title="Account Transaction Network",
                    template="plotly_dark",
                    showlegend=False,
                    height=650,
                    margin=dict(
                        l=10,
                        r=10,
                        t=50,
                        b=10
                    ),
                    xaxis=dict(
                        showgrid=False,
                        zeroline=False,
                        visible=False
                    ),
                    yaxis=dict(
                        showgrid=False,
                        zeroline=False,
                        visible=False
                    )
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            else:

                show_empty_message(
                    "No account relationships available for visualization."
                )

    st.divider()

    st.subheader("Account Network Centrality")

    if centrality.empty:

        show_empty_message(
            "Account network centrality report is not available."
        )

    else:

        st.dataframe(
            centrality.head(100),
            use_container_width=True,
            hide_index=True
        )

        show_download(
            centrality,
            "account_network_centrality.csv"
        )


# ============================================================
# 11. REPORTS PAGE
# ============================================================

elif page == "Reports":

    st.title("📊 Project Reports")

    st.markdown("""
    Access and download the CSV reports generated
    by the FraudGraph-AI pipeline.
    """)

    report_files = {
        "Fraud Predictions": predictions,
        "Feature Importance": feature_importance,
        "Fraud Ring Accounts": fraud_accounts,
        "Fraud Ring Components": fraud_components,
        "Suspicious Fraud Groups": suspicious_groups,
        "Circular Transaction Patterns": cycles,
        "Account Network Centrality": centrality,
        "Account Graph Features": account_graph,
        "Edge Graph Features": edge_graph
    }

    st.subheader("Report Availability")

    availability = []

    for name, df in report_files.items():

        availability.append({
            "Report": name,
            "Records": len(df),
            "Status": (
                "Available"
                if not df.empty
                else "Empty / Missing"
            )
        })

    availability_df = pd.DataFrame(availability)

    st.dataframe(
        availability_df,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    st.subheader("Download Reports")

    for name, df in report_files.items():

        if not df.empty:

            filename = (
                name.lower().replace(" ", "_") + ".csv"
            )

            with st.expander(
                f"📄 {name} ({len(df):,} records)"
            ):

                st.dataframe(
                    df.head(20),
                    use_container_width=True,
                    hide_index=True
                )

                show_download(
                    df,
                    filename
                )

        else:

            with st.expander(f"📄 {name}"):

                st.info(
                    "This report is currently empty or unavailable."
                )

    st.divider()

    st.subheader("Model Performance Report")

    if metrics:

        metrics_display = {
            "Model": metrics.get(
                "Model",
                "Graph-Enhanced XGBoost"
            ),
            "Threshold": metrics.get("Threshold"),
            "Precision": metrics.get("Precision"),
            "Recall": metrics.get("Recall"),
            "F1 Score": metrics.get("F1 Score"),
            "PR-AUC": metrics.get("PR-AUC"),
            "ROC-AUC": metrics.get("ROC-AUC")
        }

        metrics_df = pd.DataFrame(
            list(metrics_display.items()),
            columns=["Metric", "Value"]
        )

        st.dataframe(
            metrics_df,
            use_container_width=True,
            hide_index=True
        )

        confusion_matrix = metrics.get("Confusion Matrix")

        if confusion_matrix is not None:

            st.subheader("Confusion Matrix")

            cm = np.array(confusion_matrix)

            if cm.shape == (2, 2):

                cm_df = pd.DataFrame(
                    cm,
                    index=["Actual Normal", "Actual Fraud"],
                    columns=[
                        "Predicted Normal",
                        "Predicted Fraud"
                    ]
                )

                fig = px.imshow(
                    cm_df,
                    text_auto=True,
                    title="Model Confusion Matrix",
                    color_continuous_scale="Blues",
                    template="plotly_dark"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

    else:

        show_empty_message(
            "Model metrics report is not available."
        )


# ============================================================
# 12. FOOTER
# ============================================================

st.divider()

st.markdown("""
<div style="text-align:center; color:#8293a8; padding:15px;">
    <h4 style="color:#42d4a5;">🛡️ FraudGraph-AI</h4>
    AI-Powered Financial Fraud Detection and Network Intelligence
    <br>
    <small>
        Machine Learning • Graph Analytics • Fraud Investigation
    </small>
</div>
""", unsafe_allow_html=True)
