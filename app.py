import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import numpy as np
from scipy import stats
from io import BytesIO
import random
from datetime import datetime, timedelta

st.set_page_config(
    page_title="Business Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

def generate_demo_data():
    np.random.seed(42)
    random.seed(42)
    n = 200
    start_date = datetime(2023, 1, 1)
    dates = [start_date + timedelta(days=i * 1.8) for i in range(n)]

    regions = ["North America", "Europe", "Asia Pacific", "Latin America", "Middle East"]
    products = ["Software Pro", "Hardware Kit", "Support Plan", "Consulting", "Training"]
    reps = ["Alice Chen", "Bob Martinez", "Carol Smith", "David Kim", "Eva Johnson"]

    # Create a realistic trend: revenue grows over time with some noise
    base_revenue = 8000
    revenue = []
    for i in range(n):
        trend = base_revenue + i * 40
        seasonal = 2000 * np.sin(2 * np.pi * i / 60)
        noise = np.random.normal(0, 1500)
        revenue.append(max(1000, trend + seasonal + noise))

    units = [max(1, int(r / np.random.uniform(80, 120))) for r in revenue]
    costs = [r * np.random.uniform(0.35, 0.55) for r in revenue]
    profit = [r - c for r, c in zip(revenue, costs)]
    customer_satisfaction = [min(5.0, max(2.5, np.random.normal(4.1, 0.5))) for _ in range(n)]

    # Inject some anomalies
    revenue[40] *= 3.5
    revenue[120] *= 0.15
    profit[40] = revenue[40] * 0.6
    profit[120] = revenue[120] * 0.1

    df = pd.DataFrame({
        "Date": dates,
        "Revenue": [round(r, 2) for r in revenue],
        "Units_Sold": units,
        "Cost": [round(c, 2) for c in costs],
        "Profit": [round(p, 2) for p in profit],
        "Region": [random.choice(regions) for _ in range(n)],
        "Product": [random.choice(products) for _ in range(n)],
        "Sales_Rep": [random.choice(reps) for _ in range(n)],
        "Customer_Satisfaction": [round(s, 2) for s in customer_satisfaction],
    })
    return df


def load_data(uploaded_file):
    try:
        if uploaded_file.name.endswith('.csv'):
            df = pd.read_csv(uploaded_file)
        elif uploaded_file.name.endswith(('.xlsx', '.xls')):
            df = pd.read_excel(uploaded_file)
        else:
            st.error("Unsupported file format. Please upload a CSV or Excel file.")
            return None
        return df
    except Exception as e:
        st.error(f"Error loading file: {str(e)}")
        return None


def detect_column_types(df):
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()

    date_cols = []
    for col in df.columns:
        if df[col].dtype in ['datetime64[ns]', 'datetime64']:
            date_cols.append(col)
        elif col not in numeric_cols:
            try:
                parsed = pd.to_datetime(df[col], infer_datetime_format=True, errors='coerce')
                if parsed.notna().sum() > len(df) * 0.5:
                    date_cols.append(col)
                    df[col] = parsed
                    if col in categorical_cols:
                        categorical_cols.remove(col)
            except Exception:
                pass

    return numeric_cols, categorical_cols, date_cols


def handle_missing_values(df):
    missing_report = df.isnull().sum()
    missing_report = missing_report[missing_report > 0]
    missing_pct = (missing_report / len(df) * 100).round(2)

    for col in df.select_dtypes(include=[np.number]).columns:
        if df[col].isnull().any():
            df[col].fillna(df[col].median(), inplace=True)

    for col in df.select_dtypes(include=['object', 'category']).columns:
        if df[col].isnull().any():
            df[col].fillna(df[col].mode()[0] if not df[col].mode().empty else "Unknown", inplace=True)

    return df, missing_report, missing_pct


def detect_anomalies_iqr(df, numeric_cols):
    anomalies = {}
    for col in numeric_cols:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        outlier_mask = (df[col] < lower) | (df[col] > upper)
        if outlier_mask.any():
            anomalies[col] = {
                'count': int(outlier_mask.sum()),
                'percentage': round(outlier_mask.sum() / len(df) * 100, 2),
                'lower_bound': round(lower, 2),
                'upper_bound': round(upper, 2),
                'indices': df[outlier_mask].index.tolist()
            }
    return anomalies


def detect_trends(df, date_col, numeric_cols):
    trends = {}
    df_sorted = df.sort_values(by=date_col)
    for col in numeric_cols:
        grouped = df_sorted.groupby(pd.Grouper(key=date_col, freq='ME'))[col].mean().dropna()
        if len(grouped) >= 2:
            first_val = grouped.iloc[0]
            last_val = grouped.iloc[-1]
            growth_pct = round(((last_val - first_val) / abs(first_val)) * 100, 2) if first_val != 0 else 0.0
            direction = "increasing" if growth_pct > 5 else ("decreasing" if growth_pct < -5 else "stable")
            trends[col] = {
                'direction': direction,
                'growth_pct': growth_pct,
                'start_value': round(first_val, 2),
                'end_value': round(last_val, 2),
                'series': grouped
            }
    return trends


def generate_insights(df, numeric_cols, categorical_cols, anomalies, trends, corr_matrix):
    insights = []

    for col, trend_info in trends.items():
        if trend_info['direction'] == 'decreasing':
            insights.append({
                'type': 'warning',
                'title': f'{col} is Declining',
                'detail': f"{col} has decreased by {abs(trend_info['growth_pct'])}% over the period. Consider investigating the root cause and reviewing marketing or operational strategies to reverse this trend."
            })
        elif trend_info['direction'] == 'increasing':
            insights.append({
                'type': 'success',
                'title': f'{col} is Growing',
                'detail': f"{col} has increased by {trend_info['growth_pct']}% over the period — a strong positive trend worth sustaining and capitalizing on."
            })

    for col in categorical_cols:
        value_counts = df[col].value_counts(normalize=True)
        if len(value_counts) > 0 and value_counts.iloc[0] > 0.5:
            dominant = value_counts.index[0]
            pct = round(value_counts.iloc[0] * 100, 1)
            insights.append({
                'type': 'warning',
                'title': f'High Dependency on "{dominant}" in {col}',
                'detail': f'"{dominant}" accounts for {pct}% of all values in {col}. This concentration creates risk — consider diversifying across more categories.'
            })

    for col, anom_info in anomalies.items():
        insights.append({
            'type': 'alert',
            'title': f'Anomalies Detected in {col}',
            'detail': f"{anom_info['count']} outlier(s) found ({anom_info['percentage']}% of data). Values outside [{anom_info['lower_bound']:,}, {anom_info['upper_bound']:,}] were flagged. Investigate these data points for errors or meaningful business events."
        })

    if corr_matrix is not None and len(numeric_cols) > 1:
        for i in range(len(numeric_cols)):
            for j in range(i+1, len(numeric_cols)):
                corr_val = corr_matrix.iloc[i, j]
                if abs(corr_val) > 0.7:
                    direction = "positive" if corr_val > 0 else "negative"
                    insights.append({
                        'type': 'info',
                        'title': f'Strong {direction.title()} Correlation',
                        'detail': f'Strong {direction} correlation ({round(corr_val, 2)}) between {numeric_cols[i]} and {numeric_cols[j]}. Changes in one closely predict changes in the other.'
                    })

    if not insights:
        insights.append({
            'type': 'info',
            'title': 'Dataset Looks Stable',
            'detail': 'No significant anomalies, strong correlations, or notable trends were detected. The data appears consistent and healthy.'
        })

    return insights


def generate_recommendations(insights, df, numeric_cols, categorical_cols):
    recs = []
    for insight in insights:
        if insight['type'] == 'warning' and 'Declining' in insight['title']:
            col = insight['title'].split(' is')[0]
            recs.append(f"Investigate what's driving the decline in {col}. Review recent strategy, market changes, or operational issues contributing to the drop.")
        if insight['type'] == 'warning' and 'Dependency' in insight['title']:
            recs.append("Reduce category concentration risk by exploring new segments or customers to diversify revenue streams.")
        if insight['type'] == 'alert':
            col = insight['title'].replace('Anomalies Detected in ', '')
            recs.append(f"Audit the outlier records in {col}. Determine if they represent data entry errors, exceptional business events, or early warning signals.")
        if insight['type'] == 'info' and 'Correlation' in insight['title']:
            recs.append(f"Leverage the identified correlation: {insight['detail']}")
        if insight['type'] == 'success':
            recs.append(f"Sustain and scale what's driving the growth in {insight['title'].split(' is')[0]}. Double down on the strategies contributing to this positive trend.")
    if len(numeric_cols) >= 3:
        recs.append("Consider building a predictive model using the numeric variables to forecast future performance.")
    if len(categorical_cols) >= 2:
        recs.append("Perform cross-tabulation on categorical variables to uncover hidden segment-level patterns and opportunities.")
    return recs


def generate_report_text(df, numeric_cols, categorical_cols, anomalies, trends, insights, recommendations):
    lines = []
    lines.append("BUSINESS ANALYTICS REPORT")
    lines.append("=" * 50)
    lines.append("")
    lines.append("EXECUTIVE SUMMARY")
    lines.append("-" * 30)
    lines.append(f"Dataset contains {len(df):,} records with {len(df.columns)} variables.")
    lines.append(f"  Numeric columns: {len(numeric_cols)}")
    lines.append(f"  Categorical columns: {len(categorical_cols)}")
    lines.append(f"  Trends detected: {len(trends)}")
    lines.append(f"  Anomalies detected: {len(anomalies)}")
    lines.append("")
    lines.append("KEY INSIGHTS")
    lines.append("-" * 30)
    for i, ins in enumerate(insights, 1):
        lines.append(f"  {i}. [{ins['type'].upper()}] {ins['title']}")
        lines.append(f"     {ins['detail']}")
        lines.append("")
    if anomalies:
        lines.append("DETECTED ANOMALIES")
        lines.append("-" * 30)
        for col, info in anomalies.items():
            lines.append(f"  {col}: {info['count']} outliers ({info['percentage']}%)")
            lines.append(f"    Normal range: [{info['lower_bound']}, {info['upper_bound']}]")
        lines.append("")
    if trends:
        lines.append("TREND ANALYSIS")
        lines.append("-" * 30)
        for col, info in trends.items():
            lines.append(f"  {col}: {info['direction']} ({info['growth_pct']:+.1f}%)")
            lines.append(f"    From {info['start_value']} to {info['end_value']}")
        lines.append("")
    lines.append("RECOMMENDATIONS")
    lines.append("-" * 30)
    for i, r in enumerate(recommendations, 1):
        lines.append(f"  {i}. {r}")
    return "\n".join(lines)


def main():
    st.title("Intelligent Business Analytics")
    st.markdown("Upload your dataset or explore the live demo to get automated insights, trends, anomaly detection, and actionable recommendations.")

    with st.sidebar:
        st.header("Data Source")
        use_demo = st.toggle("Use Demo Dataset", value=True, help="Pre-loaded sales dataset with 200 records")
        st.markdown("---")
        if not use_demo:
            uploaded_file = st.file_uploader("Upload CSV or Excel", type=['csv', 'xlsx', 'xls'])
        else:
            uploaded_file = None
            st.info("Showing live demo: 200 rows of sales data with trends, anomalies, and correlations built in.")

    # Load the data
    if use_demo:
        df = generate_demo_data()
        st.caption("Demo data loaded — toggle off 'Use Demo Dataset' in the sidebar to upload your own file.")
        run_analysis(df)
    elif uploaded_file is not None:
        df = load_data(uploaded_file)
        if df is not None:
            run_analysis(df)
    else:
        st.info("Enable the demo toggle in the sidebar or upload a CSV/Excel file to get started.")


def run_analysis(df):
    numeric_cols, categorical_cols, date_cols = detect_column_types(df)
    df, missing_report, missing_pct = handle_missing_values(df)

    anomalies = detect_anomalies_iqr(df, numeric_cols)
    trends = {}
    if date_cols:
        trends = detect_trends(df, date_cols[0], numeric_cols)

    corr_matrix = df[numeric_cols].corr() if len(numeric_cols) > 1 else None
    insights = generate_insights(df, numeric_cols, categorical_cols, anomalies, trends, corr_matrix)
    recommendations = generate_recommendations(insights, df, numeric_cols, categorical_cols)

    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "Overview", "Trends", "Categories", "Correlations", "Anomalies", "Insights & Report"
    ])

    with tab1:
        render_overview(df, numeric_cols, categorical_cols, date_cols, missing_report, missing_pct)
    with tab2:
        render_trends(df, date_cols, numeric_cols, trends)
    with tab3:
        render_categories(df, categorical_cols, numeric_cols)
    with tab4:
        render_correlations(df, numeric_cols, corr_matrix)
    with tab5:
        render_anomalies(df, numeric_cols, anomalies)
    with tab6:
        render_insights_report(df, numeric_cols, categorical_cols, anomalies, trends, insights, recommendations)


def render_overview(df, numeric_cols, categorical_cols, date_cols, missing_report, missing_pct):
    st.subheader("Dataset Overview")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Records", f"{len(df):,}")
    m2.metric("Variables", f"{len(df.columns)}")
    m3.metric("Numeric Columns", f"{len(numeric_cols)}")
    m4.metric("Categorical Columns", f"{len(categorical_cols)}")

    if numeric_cols:
        st.subheader("Key Performance Indicators")
        kpi_cols = st.columns(min(len(numeric_cols), 4))
        for i, col in enumerate(numeric_cols[:4]):
            with kpi_cols[i]:
                total = df[col].sum()
                avg = df[col].mean()
                st.metric(label=col, value=f"{total:,.0f}", delta=f"Avg: {avg:,.1f}")

    st.subheader("Data Preview")
    st.dataframe(df.head(20), use_container_width=True)

    if len(missing_report) > 0:
        st.subheader("Missing Values Report")
        miss_df = pd.DataFrame({'Column': missing_report.index, 'Missing Count': missing_report.values, 'Missing %': missing_pct.values})
        st.dataframe(miss_df, use_container_width=True)
    else:
        st.success("No missing values detected.")

    if numeric_cols:
        st.subheader("Summary Statistics")
        st.dataframe(df[numeric_cols].describe().round(2), use_container_width=True)


def render_trends(df, date_cols, numeric_cols, trends):
    st.subheader("Trend Analysis")

    if not date_cols:
        st.warning("No date column detected. Showing distribution over row index.")
        if numeric_cols:
            sel = st.selectbox("Select column", numeric_cols)
            fig = px.line(df.reset_index(), x='index', y=sel, title=f"{sel} Over Row Index")
            st.plotly_chart(fig, use_container_width=True)
        return

    date_col = date_cols[0]
    st.info(f"Date column: **{date_col}**")

    if trends:
        tcols = st.columns(min(len(trends), 4))
        for i, (col, info) in enumerate(trends.items()):
            with tcols[i % len(tcols)]:
                st.metric(
                    label=f"{col} Trend",
                    value=info['direction'].title(),
                    delta=f"{info['growth_pct']:+.1f}%",
                    delta_color="normal" if info['growth_pct'] >= 0 else "inverse"
                )

    if numeric_cols:
        selected_cols = st.multiselect("Select columns to plot", numeric_cols, default=numeric_cols[:2])
        if selected_cols:
            df_sorted = df.sort_values(by=date_col)
            fig = px.line(df_sorted, x=date_col, y=selected_cols, title="Trend Over Time")
            st.plotly_chart(fig, use_container_width=True)

        for col in (selected_cols if selected_cols else []):
            if col in trends:
                series = trends[col]['series']
                fig2 = go.Figure()
                fig2.add_trace(go.Scatter(x=series.index, y=series.values, name="Monthly Avg", mode='lines+markers'))
                if len(series) >= 3:
                    ma = series.rolling(3).mean()
                    fig2.add_trace(go.Scatter(x=ma.index, y=ma.values, name="3-Month Moving Avg", line=dict(dash='dash')))
                fig2.update_layout(title=f"{col} — Monthly Trend", xaxis_title="Date", yaxis_title=col)
                st.plotly_chart(fig2, use_container_width=True)


def render_categories(df, categorical_cols, numeric_cols):
    st.subheader("Category Analysis")

    if not categorical_cols:
        st.warning("No categorical columns detected.")
        return

    sel_cat = st.selectbox("Select a categorical column", categorical_cols)
    val_counts = df[sel_cat].value_counts().head(15)

    c1, c2 = st.columns(2)
    with c1:
        fig = px.bar(x=val_counts.index.astype(str), y=val_counts.values,
                     title=f"Top Categories in {sel_cat}", labels={'x': sel_cat, 'y': 'Count'})
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        fig2 = px.pie(names=val_counts.index.astype(str), values=val_counts.values,
                      title=f"Distribution of {sel_cat}")
        st.plotly_chart(fig2, use_container_width=True)

    if numeric_cols:
        sel_num = st.selectbox("Numeric column to compare", numeric_cols)
        agg = df.groupby(sel_cat)[sel_num].mean().sort_values(ascending=False).head(15).reset_index()
        fig3 = px.bar(agg, x=sel_cat, y=sel_num, title=f"Average {sel_num} by {sel_cat}",
                      color=sel_num, color_continuous_scale="Blues")
        st.plotly_chart(fig3, use_container_width=True)


def render_correlations(df, numeric_cols, corr_matrix):
    st.subheader("Correlation Analysis")

    if corr_matrix is None or len(numeric_cols) < 2:
        st.warning("Need at least 2 numeric columns for correlation analysis.")
        return

    fig = px.imshow(corr_matrix.round(2), text_auto=True, color_continuous_scale='RdBu_r',
                    zmin=-1, zmax=1, title="Correlation Heatmap")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Strongest Correlations")
    pairs = []
    for i in range(len(numeric_cols)):
        for j in range(i+1, len(numeric_cols)):
            pairs.append({'Variable 1': numeric_cols[i], 'Variable 2': numeric_cols[j],
                          'Correlation': round(corr_matrix.iloc[i, j], 3)})
    st.dataframe(pd.DataFrame(pairs).sort_values('Correlation', key=abs, ascending=False), use_container_width=True)

    st.subheader("Scatter Plot Explorer")
    c1, c2 = st.columns(2)
    x_var = c1.selectbox("X-axis", numeric_cols, index=0)
    y_opts = [c for c in numeric_cols if c != x_var]
    y_var = c2.selectbox("Y-axis", y_opts if y_opts else numeric_cols, index=0)
    fig2 = px.scatter(df, x=x_var, y=y_var, title=f"{x_var} vs {y_var}",
                      color_discrete_sequence=["#2563eb"])
    st.plotly_chart(fig2, use_container_width=True)


def render_anomalies(df, numeric_cols, anomalies):
    st.subheader("Anomaly Detection")
    st.caption("Anomalies detected using IQR (Interquartile Range) method.")

    if not anomalies:
        st.success("No significant anomalies detected.")
        return

    for col, info in anomalies.items():
        with st.expander(f"{col} — {info['count']} anomalies ({info['percentage']}%)", expanded=True):
            c1, c2, c3 = st.columns(3)
            c1.metric("Outlier Count", info['count'])
            c2.metric("Lower Bound", f"{info['lower_bound']:,.2f}")
            c3.metric("Upper Bound", f"{info['upper_bound']:,.2f}")

            fig = go.Figure()
            fig.add_trace(go.Box(y=df[col], name=col, boxpoints='outliers', marker_color='#ef4444'))
            fig.update_layout(title=f"{col} — Box Plot with Outliers")
            st.plotly_chart(fig, use_container_width=True)

            st.markdown(f"**Outlier Records (up to 20 shown):**")
            st.dataframe(df.loc[info['indices']].head(20), use_container_width=True)


def render_insights_report(df, numeric_cols, categorical_cols, anomalies, trends, insights, recommendations):
    st.subheader("AI Insights Engine")

    for ins in insights:
        if ins['type'] == 'success':
            st.success(f"**{ins['title']}**: {ins['detail']}")
        elif ins['type'] == 'warning':
            st.warning(f"**{ins['title']}**: {ins['detail']}")
        elif ins['type'] == 'alert':
            st.error(f"**{ins['title']}**: {ins['detail']}")
        else:
            st.info(f"**{ins['title']}**: {ins['detail']}")

    st.subheader("Business Recommendations")
    for i, rec in enumerate(recommendations, 1):
        st.markdown(f"**{i}.** {rec}")

    st.markdown("---")
    st.subheader("Download Report")

    report_text = generate_report_text(df, numeric_cols, categorical_cols, anomalies, trends, insights, recommendations)
    col1, col2 = st.columns(2)

    with col1:
        st.download_button("Download Report (TXT)", data=report_text,
                           file_name="business_analytics_report.txt", mime="text/plain", use_container_width=True)

    with col2:
        output = BytesIO()
        with pd.ExcelWriter(output, engine='xlsxwriter') as writer:
            df.describe().round(2).to_excel(writer, sheet_name='Summary Statistics')
            if anomalies:
                anom_data = [{'Column': c, 'Outlier Count': i['count'], 'Percentage': i['percentage'],
                              'Lower Bound': i['lower_bound'], 'Upper Bound': i['upper_bound']}
                             for c, i in anomalies.items()]
                pd.DataFrame(anom_data).to_excel(writer, sheet_name='Anomalies', index=False)
            pd.DataFrame([{'Type': i['type'], 'Title': i['title'], 'Detail': i['detail']} for i in insights]).to_excel(
                writer, sheet_name='Insights', index=False)
            if recommendations:
                pd.DataFrame({'Recommendation': recommendations}).to_excel(writer, sheet_name='Recommendations', index=False)
        output.seek(0)
        st.download_button("Download Report (Excel)", data=output,
                           file_name="business_analytics_report.xlsx",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                           use_container_width=True)


if __name__ == "__main__":
    main()
