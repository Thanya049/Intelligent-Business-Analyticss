import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import numpy as np
from scipy import stats
from io import BytesIO
import json

st.set_page_config(
    page_title="Business Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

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
            if first_val != 0:
                growth_pct = round(((last_val - first_val) / abs(first_val)) * 100, 2)
            else:
                growth_pct = 0.0
            if growth_pct > 5:
                direction = "increasing"
            elif growth_pct < -5:
                direction = "decreasing"
            else:
                direction = "stable"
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
                'detail': f"{col} has decreased by {abs(trend_info['growth_pct'])}% over the period. Consider investigating the root cause and exploring strategies to reverse this trend."
            })
        elif trend_info['direction'] == 'increasing':
            insights.append({
                'type': 'success',
                'title': f'{col} is Growing',
                'detail': f"{col} has increased by {trend_info['growth_pct']}% over the period. This is a positive trend worth sustaining."
            })

    for col in categorical_cols:
        value_counts = df[col].value_counts(normalize=True)
        if len(value_counts) > 0 and value_counts.iloc[0] > 0.5:
            dominant = value_counts.index[0]
            pct = round(value_counts.iloc[0] * 100, 1)
            insights.append({
                'type': 'warning',
                'title': f'High Dependency on "{dominant}" in {col}',
                'detail': f'"{dominant}" accounts for {pct}% of all values in {col}. This concentration creates risk. Consider diversifying to reduce dependency on a single category.'
            })

    for col, anom_info in anomalies.items():
        insights.append({
            'type': 'alert',
            'title': f'Anomalies Detected in {col}',
            'detail': f"{anom_info['count']} outlier(s) found ({anom_info['percentage']}% of data). Values outside [{anom_info['lower_bound']}, {anom_info['upper_bound']}] detected. Investigate these unusual data points for potential errors or meaningful signals."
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
                        'detail': f'Strong {direction} correlation ({round(corr_val, 2)}) detected between {numeric_cols[i]} and {numeric_cols[j]}. Changes in one variable are closely linked to changes in the other.'
                    })

    if not insights:
        insights.append({
            'type': 'info',
            'title': 'Dataset Looks Stable',
            'detail': 'No significant anomalies, strong correlations, or notable trends were detected. The data appears consistent.'
        })

    return insights


def generate_recommendations(insights, df, numeric_cols, categorical_cols):
    recommendations = []

    for insight in insights:
        if insight['type'] == 'warning' and 'Declining' in insight['title']:
            recommendations.append(f"Investigate the decline in {insight['title'].split(' is')[0]}. Review recent changes in strategy, market conditions, or operations that may be contributing factors.")
        if insight['type'] == 'warning' and 'Dependency' in insight['title']:
            recommendations.append(f"Reduce concentration risk: {insight['detail'].split('. Consider')[1] if '. Consider' in insight['detail'] else 'diversify across more categories.'}")
        if insight['type'] == 'alert':
            recommendations.append(f"Review the anomalies in {insight['title'].split(' in ')[-1]}. Determine if they represent data quality issues or genuine business events.")
        if insight['type'] == 'info' and 'Correlation' in insight['title']:
            recommendations.append(f"Leverage the relationship: {insight['detail']}")

    if len(numeric_cols) >= 3:
        recommendations.append("Consider building a predictive model using the numeric variables to forecast future performance.")
    if len(categorical_cols) >= 2:
        recommendations.append("Perform cross-tabulation analysis on categorical variables to uncover hidden segment-level patterns.")

    return recommendations


def generate_report_text(df, numeric_cols, categorical_cols, anomalies, trends, insights, recommendations):
    report = []
    report.append("BUSINESS ANALYTICS REPORT")
    report.append("=" * 50)
    report.append("")

    report.append("EXECUTIVE SUMMARY")
    report.append("-" * 30)
    report.append(f"Dataset contains {len(df):,} records with {len(df.columns)} variables.")
    report.append(f"  - Numeric columns: {len(numeric_cols)}")
    report.append(f"  - Categorical columns: {len(categorical_cols)}")
    report.append(f"  - Trends detected: {len(trends)}")
    report.append(f"  - Anomalies detected: {len(anomalies)}")
    report.append("")

    report.append("KEY INSIGHTS")
    report.append("-" * 30)
    for i, insight in enumerate(insights, 1):
        report.append(f"  {i}. [{insight['type'].upper()}] {insight['title']}")
        report.append(f"     {insight['detail']}")
        report.append("")

    if anomalies:
        report.append("DETECTED ANOMALIES")
        report.append("-" * 30)
        for col, info in anomalies.items():
            report.append(f"  - {col}: {info['count']} outliers ({info['percentage']}%)")
            report.append(f"    Normal range: [{info['lower_bound']}, {info['upper_bound']}]")
        report.append("")

    if trends:
        report.append("TREND ANALYSIS")
        report.append("-" * 30)
        for col, info in trends.items():
            report.append(f"  - {col}: {info['direction']} ({info['growth_pct']:+.1f}%)")
            report.append(f"    From {info['start_value']} to {info['end_value']}")
        report.append("")

    report.append("RECOMMENDATIONS")
    report.append("-" * 30)
    for i, rec in enumerate(recommendations, 1):
        report.append(f"  {i}. {rec}")
    report.append("")

    return "\n".join(report)


def main():
    st.title("Intelligent Business Analytics")
    st.markdown("Upload a dataset and get automated insights, trend analysis, anomaly detection, and actionable recommendations.")

    with st.sidebar:
        st.header("Upload Dataset")
        uploaded_file = st.file_uploader(
            "Choose a CSV or Excel file",
            type=['csv', 'xlsx', 'xls'],
            help="Upload your business data to get started"
        )

        if uploaded_file:
            st.success(f"Loaded: {uploaded_file.name}")
            analyze_btn = st.button("Analyze Dataset", type="primary", use_container_width=True)
        else:
            analyze_btn = False
            st.info("Upload a file to begin analysis.")

    if not uploaded_file:
        st.markdown("---")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown("**Upload** your CSV or Excel dataset")
        with col2:
            st.markdown("**Analyze** trends, anomalies, and correlations")
        with col3:
            st.markdown("**Download** a full business report")
        return

    df = load_data(uploaded_file)
    if df is None:
        return

    if analyze_btn or 'analyzed' in st.session_state:
        st.session_state['analyzed'] = True
        run_analysis(df)


def run_analysis(df):
    numeric_cols, categorical_cols, date_cols = detect_column_types(df)
    df, missing_report, missing_pct = handle_missing_values(df)

    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "Overview", "Trends", "Categories", "Correlations", "Anomalies", "Insights & Report"
    ])

    anomalies = detect_anomalies_iqr(df, numeric_cols)
    trends = {}
    if date_cols:
        trends = detect_trends(df, date_cols[0], numeric_cols)

    corr_matrix = None
    if len(numeric_cols) > 1:
        corr_matrix = df[numeric_cols].corr()

    insights = generate_insights(df, numeric_cols, categorical_cols, anomalies, trends, corr_matrix)
    recommendations = generate_recommendations(insights, df, numeric_cols, categorical_cols)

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
                st.metric(
                    label=f"{col}",
                    value=f"{df[col].sum():,.2f}",
                    delta=f"Avg: {df[col].mean():,.2f}"
                )

    st.subheader("Data Preview")
    st.dataframe(df.head(20), use_container_width=True)

    if len(missing_report) > 0:
        st.subheader("Missing Values Report")
        miss_df = pd.DataFrame({
            'Column': missing_report.index,
            'Missing Count': missing_report.values,
            'Missing %': missing_pct.values
        })
        st.dataframe(miss_df, use_container_width=True)
        st.caption("Missing numeric values were filled with the median; categorical values with the mode.")
    else:
        st.success("No missing values detected in the dataset.")

    if numeric_cols:
        st.subheader("Summary Statistics")
        st.dataframe(df[numeric_cols].describe().round(2), use_container_width=True)


def render_trends(df, date_cols, numeric_cols, trends):
    st.subheader("Trend Analysis")

    if not date_cols:
        st.warning("No date column detected. Trend analysis requires a date/time column.")
        if numeric_cols:
            st.subheader("Numeric Distribution Over Index")
            selected = st.selectbox("Select a numeric column", numeric_cols, key="trend_nodates")
            fig = px.line(df.reset_index(), x='index', y=selected, title=f"{selected} Over Row Index")
            fig.update_layout(xaxis_title="Row Index", yaxis_title=selected)
            st.plotly_chart(fig, use_container_width=True)
        return

    date_col = date_cols[0]
    st.info(f"Using '{date_col}' as the date column for trend analysis.")

    if trends:
        trend_cols = st.columns(min(len(trends), 3))
        for i, (col, info) in enumerate(trends.items()):
            with trend_cols[i % len(trend_cols)]:
                delta_color = "normal" if info['growth_pct'] >= 0 else "inverse"
                st.metric(
                    label=f"{col} Trend",
                    value=info['direction'].title(),
                    delta=f"{info['growth_pct']:+.1f}%",
                    delta_color=delta_color
                )

    if numeric_cols:
        selected_cols = st.multiselect(
            "Select columns to plot",
            numeric_cols,
            default=numeric_cols[:2],
            key="trend_select"
        )
        if selected_cols:
            df_sorted = df.sort_values(by=date_col)
            fig = px.line(df_sorted, x=date_col, y=selected_cols, title="Trend Over Time")
            fig.update_layout(xaxis_title="Date", yaxis_title="Value", legend_title="Metric")
            st.plotly_chart(fig, use_container_width=True)

            for col in selected_cols:
                if col in trends:
                    series = trends[col]['series']
                    fig_ma = go.Figure()
                    fig_ma.add_trace(go.Scatter(x=series.index, y=series.values, name="Monthly Average", mode='lines+markers'))
                    if len(series) >= 3:
                        ma = series.rolling(3).mean()
                        fig_ma.add_trace(go.Scatter(x=ma.index, y=ma.values, name="3-Month Moving Avg", line=dict(dash='dash')))
                    fig_ma.update_layout(title=f"{col} - Monthly Trend with Moving Average", xaxis_title="Date", yaxis_title=col)
                    st.plotly_chart(fig_ma, use_container_width=True)


def render_categories(df, categorical_cols, numeric_cols):
    st.subheader("Category Analysis")

    if not categorical_cols:
        st.warning("No categorical columns detected in the dataset.")
        return

    selected_cat = st.selectbox("Select a categorical column", categorical_cols, key="cat_select")

    value_counts = df[selected_cat].value_counts().head(15)
    fig_bar = px.bar(
        x=value_counts.index.astype(str),
        y=value_counts.values,
        title=f"Top Categories in {selected_cat}",
        labels={'x': selected_cat, 'y': 'Count'}
    )
    fig_bar.update_layout(xaxis_title=selected_cat, yaxis_title="Count")
    st.plotly_chart(fig_bar, use_container_width=True)

    fig_pie = px.pie(
        names=value_counts.index.astype(str),
        values=value_counts.values,
        title=f"Distribution of {selected_cat}"
    )
    st.plotly_chart(fig_pie, use_container_width=True)

    if numeric_cols:
        st.subheader("Category vs Numeric Comparison")
        selected_num = st.selectbox("Select a numeric column to compare", numeric_cols, key="cat_num_select")
        agg_df = df.groupby(selected_cat)[selected_num].mean().sort_values(ascending=False).head(15).reset_index()
        fig_comp = px.bar(
            agg_df,
            x=selected_cat,
            y=selected_num,
            title=f"Average {selected_num} by {selected_cat}"
        )
        st.plotly_chart(fig_comp, use_container_width=True)


def render_correlations(df, numeric_cols, corr_matrix):
    st.subheader("Correlation Analysis")

    if corr_matrix is None or len(numeric_cols) < 2:
        st.warning("Need at least 2 numeric columns for correlation analysis.")
        return

    fig_heatmap = px.imshow(
        corr_matrix.round(2),
        text_auto=True,
        color_continuous_scale='RdBu_r',
        zmin=-1,
        zmax=1,
        title="Correlation Heatmap"
    )
    fig_heatmap.update_layout(width=800, height=600)
    st.plotly_chart(fig_heatmap, use_container_width=True)

    st.subheader("Strongest Correlations")
    corr_pairs = []
    for i in range(len(numeric_cols)):
        for j in range(i+1, len(numeric_cols)):
            corr_pairs.append({
                'Variable 1': numeric_cols[i],
                'Variable 2': numeric_cols[j],
                'Correlation': round(corr_matrix.iloc[i, j], 3)
            })
    corr_df = pd.DataFrame(corr_pairs).sort_values(by='Correlation', key=abs, ascending=False)
    st.dataframe(corr_df, use_container_width=True)

    st.subheader("Scatter Plot Explorer")
    col_a, col_b = st.columns(2)
    with col_a:
        x_var = st.selectbox("X-axis", numeric_cols, index=0, key="scatter_x")
    with col_b:
        y_options = [c for c in numeric_cols if c != x_var]
        y_var = st.selectbox("Y-axis", y_options if y_options else numeric_cols, index=0, key="scatter_y")

    fig_scatter = px.scatter(df, x=x_var, y=y_var, title=f"{x_var} vs {y_var}", trendline="ols")
    st.plotly_chart(fig_scatter, use_container_width=True)


def render_anomalies(df, numeric_cols, anomalies):
    st.subheader("Anomaly Detection")
    st.caption("Anomalies are detected using the IQR (Interquartile Range) method.")

    if not anomalies:
        st.success("No significant anomalies detected in the numeric columns.")
        return

    for col, info in anomalies.items():
        with st.expander(f"{col} - {info['count']} anomalies ({info['percentage']}%)", expanded=True):
            c1, c2, c3 = st.columns(3)
            c1.metric("Outlier Count", info['count'])
            c2.metric("Lower Bound", f"{info['lower_bound']:,.2f}")
            c3.metric("Upper Bound", f"{info['upper_bound']:,.2f}")

            fig = go.Figure()
            fig.add_trace(go.Box(y=df[col], name=col, boxpoints='outliers'))
            fig.update_layout(title=f"{col} - Box Plot with Outliers", yaxis_title=col)
            st.plotly_chart(fig, use_container_width=True)

            outlier_rows = df.loc[info['indices']]
            st.markdown(f"**Outlier Records ({min(len(outlier_rows), 20)} shown):**")
            st.dataframe(outlier_rows.head(20), use_container_width=True)


def render_insights_report(df, numeric_cols, categorical_cols, anomalies, trends, insights, recommendations):
    st.subheader("AI Insights Engine")

    for insight in insights:
        if insight['type'] == 'success':
            st.success(f"**{insight['title']}**: {insight['detail']}")
        elif insight['type'] == 'warning':
            st.warning(f"**{insight['title']}**: {insight['detail']}")
        elif insight['type'] == 'alert':
            st.error(f"**{insight['title']}**: {insight['detail']}")
        else:
            st.info(f"**{insight['title']}**: {insight['detail']}")

    st.subheader("Business Recommendations")
    if recommendations:
        for i, rec in enumerate(recommendations, 1):
            st.markdown(f"**{i}.** {rec}")
    else:
        st.info("No specific recommendations at this time.")

    st.markdown("---")
    st.subheader("Download Report")

    report_text = generate_report_text(df, numeric_cols, categorical_cols, anomalies, trends, insights, recommendations)

    st.download_button(
        label="Download Report (TXT)",
        data=report_text,
        file_name="business_analytics_report.txt",
        mime="text/plain",
        use_container_width=True
    )

    output = BytesIO()
    with pd.ExcelWriter(output, engine='xlsxwriter') as writer:
        df.describe().round(2).to_excel(writer, sheet_name='Summary Statistics')
        if anomalies:
            anom_data = []
            for col, info in anomalies.items():
                anom_data.append({
                    'Column': col,
                    'Outlier Count': info['count'],
                    'Percentage': info['percentage'],
                    'Lower Bound': info['lower_bound'],
                    'Upper Bound': info['upper_bound']
                })
            pd.DataFrame(anom_data).to_excel(writer, sheet_name='Anomalies', index=False)
        insight_data = [{'Type': i['type'], 'Title': i['title'], 'Detail': i['detail']} for i in insights]
        pd.DataFrame(insight_data).to_excel(writer, sheet_name='Insights', index=False)
        if recommendations:
            pd.DataFrame({'Recommendation': recommendations}).to_excel(writer, sheet_name='Recommendations', index=False)
    output.seek(0)

    st.download_button(
        label="Download Report (Excel)",
        data=output,
        file_name="business_analytics_report.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        use_container_width=True
    )


if __name__ == "__main__":
    main()
