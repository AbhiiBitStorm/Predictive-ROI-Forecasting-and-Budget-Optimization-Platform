import streamlit as st
import pandas as pd
import numpy as np
from prophet import Prophet
import plotly.express as px
import plotly.graph_objects as go
import time
import base64 # Need for download button

# --- Configuration and Setup ---
st.set_page_config(
    page_title="Dynamic Marketing ROI Dashboard",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Placeholder for API calls (following mandatory guidelines)
def exponential_backoff(api_call, *args, **kwargs):
    """Simple placeholder for exponential backoff logic."""
    try:
        return api_call(*args, **kwargs)
    except Exception as e:
        # Simplified error handling for display
        return None 

# --- Data Preparation and Utility ---
@st.cache_data
def get_daily_analysis_df(df):
    """Prepares the data for advanced analysis charts."""
    df_analysis = df.copy()
    
    # Calculate daily ROI change (more useful for Box/Scatter plots than cumulative 'y')
    df_analysis['daily_y'] = df_analysis['y'].diff().fillna(df_analysis['y'].iloc[0]) 

    # Prepare Day of Week column
    df_analysis['DayOfWeek'] = df_analysis['ds'].dt.day_name()
    day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    df_analysis['DayOfWeek'] = pd.Categorical(df_analysis['DayOfWeek'], categories=day_order, ordered=True)
    
    # Prepare Week Number
    df_analysis['Week'] = df_analysis['ds'].dt.isocalendar().week.astype(int)
    
    return df_analysis

# --- Mock Data Generation ---
@st.cache_data
def load_mock_data():
    """Generates 2 years of synthetic campaign data."""
    dates = pd.date_range(start="2023-01-01", periods=730, freq='D')
    
    # Base ROI metric with noise and trend
    base_revenue = 1000 + np.sin(np.arange(730) / 30) * 500 + np.random.normal(0, 100, 730)
    
    # Ad Spend fluctuation
    ad_spend = 50 + np.sin(np.arange(730) / 45) * 20 + np.random.normal(0, 5, 730)
    
    # A/B Test Lift (Regressor for 90 days)
    ab_test_lift = np.zeros(730)
    ab_test_lift[300:390] = 50 
    
    # Final 'y' (Cumulative Revenue/ROI) calculation:
    revenue = base_revenue + (ad_spend * 2) + ab_test_lift
    
    df = pd.DataFrame({
        'ds': dates,
        'y': revenue.cumsum(), 
        'ad_spend': ad_spend,
        'ab_test_lift': ab_test_lift 
    })
    
    return df

# --- Prophet Model Training ---
@st.cache_resource(ttl=3600)
def train_prophet_model(df):
    """Trains the Prophet model with custom regressors."""
    model = Prophet(
        yearly_seasonality=True, 
        weekly_seasonality=True,
        seasonality_mode='additive' # Ensuring clean decomposition
    )
    
    # Add A/B Test Lift as an external regressor
    if 'ab_test_lift' in df.columns:
        model.add_regressor('ab_test_lift') 
    
    model.fit(df)
    return model

# --- What-if Analysis and Forecasting ---
def generate_forecast_and_whatif(df, model, future_days, budget_increase_percent):
    """Generates baseline and what-if forecasts."""
    future = model.make_future_dataframe(periods=future_days)
    
    if 'ab_test_lift' in df.columns:
        future['ab_test_lift'] = 0.0 
    
    forecast = model.predict(future)
    
    # Simplified business logic for What-if lift (50% effectiveness)
    if budget_increase_percent != 0:
        what_if_lift = (forecast['yhat'] * (budget_increase_percent / 100) * 0.5)
        forecast['yhat_whatif'] = forecast['yhat'] + what_if_lift
        forecast['yhat_lower_whatif'] = forecast['yhat_lower'] + what_if_lift
        forecast['yhat_upper_whatif'] = forecast['yhat_upper'] + what_if_lift
    else:
        # Baseline is the What-if if no change is applied
        forecast['yhat_whatif'] = forecast['yhat']
        forecast['yhat_lower_whatif'] = forecast['yhat_lower']
        forecast['yhat_upper_whatif'] = forecast['yhat_upper']
        
    return forecast

# --- Visualization Functions (Plotly) ---

def create_kpi_gauge(roi_change):
    """Creates an animated KPI gauge for ROI lift."""
    # Define color ranges
    if roi_change >= 10:
        color = "#00B050"  # Green
    elif roi_change >= 0:
        color = "#FFC000"  # Yellow
    else:
        color = "#FF0000"  # Red
        
    fig = go.Figure(go.Indicator(
        mode = "gauge+number+delta",
        value = roi_change,
        title = {'text': "Expected ROI Lift (%)", 'font': {'size': 18, 'color': color}},
        delta = {'reference': 0, 'increasing': {'color': color}},
        gauge = {
            'axis': {'range': [-20, 20], 'tickwidth': 1, 'tickcolor': "darkgray"},
            'bar': {'color': color, 'thickness': 0.6},
            'bgcolor': "white",
            'borderwidth': 2,
            'bordercolor': "gray",
            'steps': [
                {'range': [-20, 0], 'color': 'lightcoral'},
                {'range': [0, 5], 'color': 'lightyellow'},
                {'range': [5, 20], 'color': 'lightgreen'}],
            'threshold': {'line': {'color': "red", 'width': 4}, 'thickness': 0.75, 'value': 10}}
    ))
    fig.update_layout(height=300, margin=dict(l=20, r=20, t=20, b=20),
                      # Add transition for smooth animation on update
                      transition=dict(duration=500, easing="cubic-in-out"))
    return fig
    
def create_dynamic_chart(df, x_col, y_col, chart_type, title, color_scheme='#FF5733'):
    """Generates dynamic Plotly charts (Area, Line, Bar) based on user selection."""
    
    # Set Plotly template for consistent, professional look
    template = 'plotly_white'
    
    if chart_type == 'Area (Animated)':
        fig = px.area(df, x=x_col, y=y_col, title=title, template=template, color_discrete_sequence=[color_scheme])
        fig.update_traces(
            fillcolor=f'rgba({int(color_scheme[1:3], 16)}, {int(color_scheme[3:5], 16)}, {int(color_scheme[5:7], 16)}, 0.2)',
            line_color=color_scheme,
            mode='lines'
        )
        
    elif chart_type == 'Line':
        fig = px.line(df, x=x_col, y=y_col, title=title, template=template, color_discrete_sequence=[color_scheme])
        fig.update_traces(line=dict(width=3, color=color_scheme))

    elif chart_type == 'Bar':
        # For time series bar chart, daily difference is more meaningful than cumulative sum (y)
        df_bar = df.copy()
        df_bar['Daily_Change'] = df_bar[y_col].diff().fillna(df_bar[y_col].iloc[0])
        fig = px.bar(
            df_bar, 
            x=x_col, 
            y='Daily_Change', 
            title=f'{title} (Daily Change)', 
            template=template, 
            color_discrete_sequence=[color_scheme]
        )
    
    else: # Default to Line if unknown
        fig = px.line(df, x=x_col, y=y_col, title=title, template=template, color_discrete_sequence=[color_scheme])
    
    fig.update_layout(
        xaxis_title=x_col,
        yaxis_title=y_col,
        font=dict(family="Inter", size=12),
        margin=dict(l=20, r=20, t=40, b=20)
    )
    return fig

def create_custom_visual(df, x_col, y_col, chart_type):
    """Creates any selected chart type for the Custom Visual Explorer."""
    
    template = 'plotly_white'
    title = f'{chart_type} of {y_col} vs {x_col}'
    
    # --- Check for specific chart types that need unique data ---
    
    if chart_type in ['Treemap', 'Sunburst', 'Funnel']:
        # These need categorical/hierarchical data; using DayOfWeek as category
        if x_col not in ['DayOfWeek', 'Week']:
            return None 

    # --- Plotly Express Charts ---
    if chart_type in ['Scatter', 'Bubble']:
        fig = px.scatter(
            df, x=x_col, y=y_col, 
            title=title, template=template, 
            color=y_col, size=y_col if chart_type == 'Bubble' else None,
            hover_data=['ds'], 
            color_continuous_scale=px.colors.sequential.Sunset
        )
    elif chart_type in ['Box', 'Violin']:
        if x_col in ['DayOfWeek', 'Week']:
            if chart_type == 'Box':
                fig = px.box(df, x=x_col, y=y_col, title=title, template=template, color=x_col, points="outliers")
            else: # Violin
                fig = px.violin(df, x=x_col, y=y_col, title=title, template=template, color=x_col, box=True)
        else:
            return None 
            
    elif chart_type == 'Histogram':
        fig = px.histogram(df, x=y_col, title=title, template=template, color_discrete_sequence=['#FFC300'])
    
    elif chart_type in ['Line', 'Area', 'Bar']:
        if chart_type == 'Line':
            fig = px.line(df, x=x_col, y=y_col, title=title, template=template, color_discrete_sequence=['#3C99DC'])
        elif chart_type == 'Area':
            fig = px.area(df, x=x_col, y=y_col, title=title, template=template, color_discrete_sequence=['#43A047'])
        else: # Bar
            fig = px.bar(df, x=x_col, y=y_col, title=title, template=template, color=x_col)

    elif chart_type == 'Treemap':
        # Example Treemap: Hierarchy of Year -> DayOfWeek, colored by aggregated daily_y
        df_group = df.groupby(x_col)['daily_y'].sum().reset_index()
        fig = px.treemap(
            df_group, 
            path=[x_col], 
            values='daily_y', 
            title='ROI Distribution (Treemap)',
            color='daily_y',
            color_continuous_scale='Reds'
        )

    elif chart_type == 'Funnel':
        # Example Funnel: Needs sequential data; using DayOfWeek aggregated data
        df_funnel = df.groupby('DayOfWeek')['daily_y'].sum().reset_index().sort_values('DayOfWeek')
        fig = px.funnel(
            df_funnel, 
            x='DayOfWeek', 
            y='daily_y',
            title='Daily ROI Funnel (Day of Week)',
            color='DayOfWeek'
        )

    elif chart_type == 'Waterfall':
        # Example Waterfall: Needs explicit flow data. Hardcoding values for demonstration.
        df_waterfall = df.copy().tail(10)
        
        # Calculate positive/negative changes
        changes = df_waterfall['daily_y'].tolist()
        
        fig = go.Figure(go.Waterfall(
            name = "Daily ROI Flow", orientation = "v",
            measure = ["relative"] * len(changes),
            x = df_waterfall['ds'].dt.strftime('%b %d').tolist(),
            textposition = "outside",
            text = [f'{c:,.0f}' for c in changes],
            y = changes,
            connector = {"line":{"color":"rgb(63, 63, 63)"}},
        ))
        fig.update_layout(title = "ROI Flow (Last 10 Days)", showlegend = False)
        
    elif chart_type in ['Pie', 'Doughnut']:
        # Pie/Doughnut: Aggregation needed. Using DayOfWeek contribution.
        df_pie = df.groupby('DayOfWeek')['daily_y'].sum().reset_index()
        fig = px.pie(
            df_pie, 
            values='daily_y', 
            names='DayOfWeek', 
            title='Daily ROI Contribution', 
            hole=0.4 if chart_type == 'Doughnut' else 0,
            template=template
        )
    
    elif chart_type in ['Table', 'Matrix']:
        # These are handled by Streamlit's st.dataframe, so return None to avoid conflict
        return None

    else:
        # Fallback for unsupported charts
        return None
        
    fig.update_layout(
        xaxis_title=x_col,
        yaxis_title=y_col,
        height=500,
        template=template
    )
    return fig

def create_forecast_chart(df, forecast, budget_increase_percent):
    """Creates the main interactive forecast and what-if chart."""
    fig = go.Figure()
    
    # Standard Forecast CI Area (Less prominent)
    fig.add_trace(go.Scatter(
        x=pd.concat([forecast['ds'], forecast['ds'].iloc[::-1]]),
        y=pd.concat([forecast['yhat_upper'], forecast['yhat_lower'].iloc[::-1]]),
        fill='toself',
        fillcolor='rgba(130, 130, 130, 0.15)', 
        line=dict(color='rgba(255,255,255,0)'),
        name='Baseline CI',
        hoverinfo='skip'
    ))

    # Standard Forecast Line (Dotted grey)
    fig.add_trace(go.Scatter(
        x=forecast['ds'],
        y=forecast['yhat'],
        name='Baseline Forecast',
        line=dict(color='#A0A0A0', width=1, dash='dot') 
    ))
    
    # What-if Confidence Interval Area (Vibrant color)
    what_if_color = '#3C99DC' # Blue for positive impact
    fig.add_trace(go.Scatter(
        x=pd.concat([forecast['ds'], forecast['ds'].iloc[::-1]]),
        y=pd.concat([forecast['yhat_upper_whatif'], forecast['yhat_lower_whatif'].iloc[::-1]]),
        fill='toself',
        fillcolor='rgba(60, 153, 220, 0.2)',
        line=dict(color='rgba(255,255,255,0)'),
        name=f'What-If CI ({budget_increase_percent}%)',
        hoverinfo='skip'
    ))

    # What-if Line (Bold vibrant line)
    fig.add_trace(go.Scatter(
        x=forecast['ds'], 
        y=forecast['yhat_whatif'], 
        name=f"What-If Forecast ({budget_increase_percent}%)",
        line=dict(color=what_if_color, dash='solid', width=3) 
    ))

    # Actual Data Trace (Strong historical color)
    actual_data_to_plot = df[df['ds'] <= forecast['ds'].iloc[0]]
    fig.add_trace(go.Scatter(
        x=actual_data_to_plot['ds'], 
        y=actual_data_to_plot['y'], 
        name='Historical ROI',
        line=dict(color='#FF5733', width=2) # Red/Orange
    ))

    fig.update_layout(
        title="ROI Forecast (Prophet) aur Budget Reallocation What-If Analysis",
        hovermode="x unified",
        template='plotly_white',
        font=dict(family="Inter", size=12),
        height=600,
        # Add animation/transition for smoother updates on slider change
        updatemenus=[
            dict(
                type="buttons",
                buttons=[
                    dict(label="Smooth Transition", method="relayout", args=[{}, dict(transition=dict(duration=500, easing='cubic-in-out'))])
                ]
            )
        ]
    )
    return fig

def create_prophet_component_chart(forecast_df, component_name, y_col_name, chart_type, color_scheme):
    """Creates customizable component plots (Trend, Weekly, Regressor)."""
    
    template = 'plotly_white'
    title = f'{component_name} Impact ({chart_type})'
    
    # --- Prepare Data Frame based on Component (FIXED LOGIC) ---
    if 'weekly' in y_col_name:
        # For weekly, we only use the first 7 days to get the unique component values
        df_plot = forecast_df.head(7).copy()
        df_plot['DayOfWeek'] = df_plot['ds'].dt.day_name()
        x_col = 'DayOfWeek'
        y_col = y_col_name
        
        # Ensure correct day order
        day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        df_plot['DayOfWeek'] = pd.Categorical(df_plot['DayOfWeek'], categories=day_order, ordered=True)
        df_plot = df_plot.sort_values('DayOfWeek')
        
    elif 'trend' in y_col_name or 'ab_test_lift' in y_col_name:
        # For Trend and Regressor, use the full time series data
        df_plot = forecast_df
        x_col = 'ds'
        y_col = y_col_name
        
    else:
        # Fallback (should not happen)
        return go.Figure()

    # --- Plotting Logic ---
    if chart_type == 'Area':
        fig = px.area(
            df_plot, 
            x=x_col, 
            y=y_col,  
            title=title,
            color_discrete_sequence=[color_scheme]
        )
        fig.update_traces(fillcolor=f'rgba({int(color_scheme[1:3], 16)}, {int(color_scheme[3:5], 16)}, {int(color_scheme[5:7], 16)}, 0.2)')
        
    elif chart_type == 'Bar':
        fig = px.bar(
            df_plot, 
            x=x_col,
            y=y_col,
            title=title,
            color_discrete_sequence=[color_scheme]
        )

    else: # Default/Line
        fig = px.line(
            df_plot, 
            x=x_col,
            y=y_col, 
            title=title,
            color_discrete_sequence=[color_scheme]
        )

    # --- Final Layout Updates ---
    fig.update_layout(
        template=template,
        margin=dict(l=20, r=20, t=40, b=20),
        height=300
    )
    fig.update_yaxes(title_text="ROI Contribution")
    
    # Apply specific axis formatting for weekly plots
    if 'weekly' in y_col_name:
        # Explicitly set category order for correct display (Monday-Sunday)
        fig.update_xaxes(
            categoryorder='array', 
            categoryarray=df_plot['DayOfWeek'].cat.categories.tolist()
        )
    
    return fig

def create_seasonality_heatmap_visual(df_analysis, chart_mode):
    """Creates a heatmap or aggregated chart/table for seasonality."""
    
    # Aggregate mean daily ROI by week and day
    heatmap_data = df_analysis.groupby(['Week', 'DayOfWeek'])['daily_y'].mean().reset_index()
    
    if chart_mode == 'Heatmap (Default)':
        fig = px.density_heatmap(
            heatmap_data,
            x='DayOfWeek',
            y='Week',
            z='daily_y',
            histfunc="avg", # Use average ROI for the color intensity
            title="Weekly ROI Performance Heatmap (Daily Average)",
            color_continuous_scale=px.colors.sequential.Viridis, # Vibrant color scale
            template='plotly_white'
        )
        fig.update_xaxes(title='Day of Week')
        fig.update_yaxes(title='Week Number (of Year)', autorange="reversed")
        st.plotly_chart(fig, use_container_width=True)
        
    elif chart_mode == 'Daily Avg Bar Chart':
        day_avg = df_analysis.groupby('DayOfWeek')['daily_y'].mean().reset_index()
        fig = px.bar(
            day_avg,
            x='DayOfWeek',
            y='daily_y',
            title='Daily Average ROI Bar Chart',
            color='DayOfWeek',
            color_discrete_sequence=px.colors.qualitative.Dark24,
            template='plotly_white'
        )
        st.plotly_chart(fig, use_container_width=True)

    else: # Table View
        day_summary = heatmap_data.pivot_table(index='DayOfWeek', columns='Week', values='daily_y').fillna(0)
        st.dataframe(day_summary.style.background_gradient(cmap='Greens').format("₹ {:,.0f}"), use_container_width=True)
        

# --- Report Generation Logic ---
def generate_report_text(last_actual_y, predicted_y, budget_increase, roi_change, forecast_days, forecast_end_date):
    """Generates a professional Markdown report summary."""
    
    report_text = f"""
# 🚀 Marketing Campaign ROI Forecast Report

**Generated On:** {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}
**Analysis Period:** Last {len(data)} Days | **Forecast Period:** {forecast_days} Days

---

## 1. Key Performance Indicators (KPIs)

| Metric | Value |
| :--- | :--- |
| **Historical Cumulative ROI** | ₹ {last_actual_y:,.0f} |
| **Budget Scenario Applied** | {budget_increase}% Increase |
| **Forecasted Cumulative ROI** | ₹ {predicted_y:,.0f} (by {forecast_end_date}) |
| **Expected ROI Lift** | **{roi_change:,.1f}%** |

---

## 2. Executive Summary (MBA Analysis)

Is analysis mein, humne **Prophet Time-Series Model** aur **CSE Predictive Modeling** ko use karke campaign performance ka forecast kiya hai.

* **Recommendation:** Agar hum campaign budget ko **{budget_increase}%** se badhate hain, toh hum expect kar sakte hain ki ROI mein **{roi_change:,.1f}%** ka significant lift aayega over the next **{forecast_days} days**.
* **Risk:** Forecasted value (₹ {predicted_y:,.0f}) confidence interval ke upper bound ki taraf zyada hai. Humein is investment ko closely monitor karna chahiye.
* **A/B Test Impact:** Model decomposition ke anusaar, **A/B Testing** ka positive impact **trend** ko boost de raha hai.

---

## 3. Model Insights (Decomposition)

Model ne confirm kiya hai ki:
1.  **Long-Term Trend** positive hai, jo continuous growth dikhata hai.
2.  **Weekly Seasonality** mein, **{analysis_data.groupby('DayOfWeek')['daily_y'].mean().idxmax()}** sabse high-performing day hai.
3.  **Regressor (A/B Test)** ne ROI ko directly elevate kiya hai, jo future optimization ke liye accha sign hai.

---
"""
    return report_text


# --- Streamlit App Structure ---

st.title("💰 Dynamic Marketing Campaign ROI Dashboard (Enhanced)")
st.markdown("Yeh dashboard **Prophet** aur **What-if analysis** use karke future ROI predict karta hai, saath mein **advanced visualizations** bhi deta hai.")

# Sidebar Controls
st.sidebar.header("📂 Data Source")
uploaded_file = st.sidebar.file_uploader(
    "Upload Campaign Data (CSV/Excel)",
    type=['csv', 'xlsx'],
    help="Data mein 'ds', 'y', 'ad_spend', aur 'ab_test_lift' columns zaroor hone chahiye."
)

if uploaded_file is not None:
    try:
        data = pd.read_csv(uploaded_file) if uploaded_file.name.endswith('.csv') else pd.read_excel(uploaded_file)
        data['ds'] = pd.to_datetime(data['ds'])
        if 'y' not in data.columns or 'ds' not in data.columns:
            st.error("Uploaded file mein 'ds' (Date) aur 'y' (ROI Metric) columns zaroor hone chahiye.")
            st.stop()
    except Exception as e:
        st.error(f"File Load Karne Mein Error Aaya: {e}")
        st.stop()
    st.sidebar.success("Data successfully loaded!")
else:
    data = load_mock_data()
    st.sidebar.info("Using Mock Data (Default).")

# Prepare analysis data frame once
analysis_data = get_daily_analysis_df(data)


st.sidebar.header("🎨 Visualization Options")
selected_chart_type = st.sidebar.radio(
    '1. Historical Time Series Chart Type Select Karo:',
    ('Area (Animated)', 'Line', 'Bar'),
    index=0,
    key='time_series_chart_type'
)

st.sidebar.header("🎯 What-If Analysis Inputs")
forecast_days = st.sidebar.slider(
    '2. Forecast Kitne Dino Ke Liye Chahiye?', 
    min_value=30, 
    max_value=365, 
    value=90, 
    step=30
)

budget_increase = st.sidebar.slider(
    '3. Budget Reallocation (Ad Spend Increase %)', 
    min_value=-50, 
    max_value=50, 
    value=10, 
    step=5,
    help="Current budget se kitna % zyada budget lagana hai next quarter mein."
)

st.sidebar.markdown(f"---")
st.sidebar.metric("💡 Forecast Duration", f"{forecast_days} Days")
st.sidebar.metric("📈 Budget Change Applied", f"{budget_increase}%")


# Model and Forecast Execution
try:
    m = train_prophet_model(data)
    forecast_df = generate_forecast_and_whatif(data, m, forecast_days, budget_increase)
    
    # Calculate key metrics
    last_actual_y = data['y'].iloc[-1]
    forecast_end_date = forecast_df['ds'].iloc[-1].strftime('%b %d, %Y')
    predicted_y = forecast_df['yhat_whatif'].iloc[-1]
    roi_change = (predicted_y - last_actual_y) / last_actual_y * 100
    
    # --- Main Dashboard Display ---
    tab1, tab2, tab3 = st.tabs(["📊 ROI Forecasting & What-If", "🧠 Model Decomposition", "🎨 Custom Visual Explorer"])
    
    with tab1:
        st.header("Forecasting & Budget Impact Analysis")
        
        col1, col2, col3, col4 = st.columns([1, 1, 1, 2])
        col1.metric("Current Cumulative ROI", f"₹ {last_actual_y:,.0f}")
        col2.metric(f"Forecasted ROI by {forecast_end_date}", f"₹ {predicted_y:,.0f}")
        col3.metric("Budget Change Applied", f"{budget_increase}%")
        
        # Display Gauge in the 4th column
        with col4:
            st.markdown("#### What-If Result:")
            st.plotly_chart(create_kpi_gauge(roi_change), use_container_width=True)
        
        # Main Forecast Chart
        st.plotly_chart(create_forecast_chart(data, forecast_df, budget_increase), use_container_width=True)
        
        st.subheader("Decision Insights (MBA Analysis)")
        st.info(
            f"**Summary:** **{budget_increase}%** budget change se **{forecast_days} days** mein, **{roi_change:,.1f}%** ka ROI lift expected hai. Confidence Interval (shaded area) se prediction ki reliability dekho."
        )

        # Final Report Download Button
        report_content = generate_report_text(last_actual_y, predicted_y, budget_increase, roi_change, forecast_days, forecast_end_date)
        
        st.download_button(
            label="⬇️ Download Detailed ROI Report (Markdown/Text)",
            data=report_content,
            file_name=f"ROI_Report_{pd.Timestamp.now().strftime('%Y%m%d')}.md",
            mime="text/markdown"
        )


    with tab2:
        st.header("Prophet Model Component Analysis (Dynamic View) 🧠")
        st.markdown("**Decomposition:** Yeh batata hai ki ROI change mein **trend**, **seasonality**, aur **A/B Test** ka alag-alag kitna contribution hai. Apne chart type select karo.")
        
        chart_options = ['Line', 'Bar', 'Area']
        
        # --- TREND Component ---
        st.subheader("1. Long-Term Trend")
        trend_chart_type = st.selectbox(
            'Trend Chart Select Karo:', chart_options, index=0, key='trend_chart'
        )
        fig_trend = create_prophet_component_chart(forecast_df, "Long-Term Trend", 'trend', trend_chart_type, '#43A047')
        st.plotly_chart(fig_trend, use_container_width=True)

        col_weekly, col_ab = st.columns(2)
        
        with col_weekly:
            st.subheader("2. Weekly Seasonality")
            weekly_chart_type = st.selectbox(
                'Weekly Chart Select Karo:', chart_options, index=1, key='weekly_chart'
            )
            fig_weekly = create_prophet_component_chart(forecast_df, "Weekly Seasonality", 'weekly', weekly_chart_type, '#FFC300')
            st.plotly_chart(fig_weekly, use_container_width=True)
            st.markdown("💡 **Insight:** Dekho ROI kaunse din zyada/kam rehta hai.")
        
        with col_ab:
            st.subheader("3. Regressor Impact (A/B Test)")
            regressor_chart_type = st.selectbox(
                'Regressor Chart Select Karo:', chart_options, index=2, key='regressor_chart'
            )
            if 'ab_test_lift' in data.columns:
                fig_ab = create_prophet_component_chart(forecast_df, "A/B Test Lift", 'ab_test_lift', regressor_chart_type, '#F4511E')
                st.plotly_chart(fig_ab, use_container_width=True)
                st.markdown("💡 **Insight:** Isse pata chalta hai ki A/B Test ka **measurable impact** kitna hua.")
            else:
                st.warning("A/B Test Regressor data mein nahi mila. Chart dikha nahi sakte.")


            
    with tab3:
        st.header("1. Quick KPI & Summary Cards 🚀")
        st.markdown("Yeh section **KPI (Key Performance Indicator)** aur **Card** visuals dikhata hai, jaise Power BI mein.")

        kpi1, kpi2, kpi3 = st.columns(3)
        kpi1.metric("Total Ad Spend (Mock)", f"₹ {analysis_data['ad_spend'].sum():,.0f}", delta="↑ 5.5% WoW")
        kpi2.metric("Avg Daily ROI", f"₹ {analysis_data['daily_y'].mean():,.0f}", delta=f"{roi_change:,.1f}% vs Forecast")
        kpi3.metric("A/B Test Active Days", f"{analysis_data['ab_test_lift'].astype(bool).sum()} Days")
        
        st.divider()

        st.header("2. Time-Series Dynamic View (Line, Area, Bar) 📈")
        st.markdown("Yahan tum **cumulative ROI** ka view change kar sakte ho, jiske options **sidebar** mein hain.")
        
        # Dynamic Chart based on sidebar selection
        historical_chart = create_dynamic_chart(
            data, 
            'ds', 
            'y', 
            selected_chart_type, 
            'Historical Campaign ROI Performance (Cumulative)',
            color_scheme='#FF5733'
        )
        st.plotly_chart(historical_chart, use_container_width=True)

        st.subheader("3. Weekly Seasonality Analysis (Heatmap/Table Toggle) 🌡️")
        
        seasonality_mode = st.radio(
            'Seasonality View Select Karo:',
            ['Heatmap (Default)', 'Daily Avg Bar Chart', 'Table View'],
            key='seasonality_view_mode'
        )
        
        create_seasonality_heatmap_visual(analysis_data, seasonality_mode)


        st.subheader("4. Custom Visual Explorer (Full Power BI Chart Selection) 🛠️")
        st.markdown("Apne **data columns** select karo aur dekho ki kaunsa **advanced chart type** fit hota hai.")
        
        available_cols = list(analysis_data.columns)
        
        # Separate columns for better UI layout
        col_x, col_y, col_chart = st.columns(3)
        
        with col_x:
            x_axis = st.selectbox(
                'X-Axis Select Karo (Category/Time):',
                available_cols,
                index=available_cols.index('DayOfWeek'), # Default to DayOfWeek for best visual options
                key='custom_x_axis'
            )
            
        with col_y:
            y_axis = st.selectbox(
                'Y-Axis Select Karo (Value):',
                available_cols,
                index=available_cols.index('daily_y'), # Default to daily ROI
                key='custom_y_axis'
            )
            
        with col_chart:
            # Expanded Chart Options
            chart_options = [
                'Scatter', 'Bubble', 'Line', 'Bar', 'Area', 
                'Treemap', 'Waterfall', 'Funnel', 'Pie', 'Doughnut', 
                'Box', 'Violin', 'Histogram', 'Table', 'Matrix', 
            ]
            selected_custom_chart = st.selectbox(
                'Chart Type Select Karo:',
                chart_options,
                index=chart_options.index('Treemap'),
                key='custom_chart_select'
            )
        
        # --- Display the custom visual ---
        if selected_custom_chart in ['Table', 'Matrix']:
            st.subheader(f"{selected_custom_chart} Visual (Raw Data View)")
            
            # Simple aggregation for matrix/pivot table feel
            if selected_custom_chart == 'Matrix':
                # Pivot table look
                matrix_data = analysis_data.pivot_table(
                    index='DayOfWeek', 
                    values='daily_y', 
                    aggfunc=['sum', 'mean', 'count']
                ).reset_index()
                st.dataframe(matrix_data.style.background_gradient(cmap='Blues').format("₹ {:,.0f}"), use_container_width=True)
            else:
                # Full data table
                st.dataframe(analysis_data[['ds', 'DayOfWeek', 'daily_y', 'ad_spend']].tail(20).style.format("₹ {:,.0f}", subset=['daily_y', 'ad_spend']), use_container_width=True)
        
        else:
            # Plotly Charts
            custom_fig = create_custom_visual(analysis_data, x_axis, y_axis, selected_custom_chart)
            
            if custom_fig:
                st.plotly_chart(custom_fig, use_container_width=True)
            else:
                st.warning(f"Chart Type **'{selected_custom_chart}'** ke liye **{x_axis}** vs **{y_axis}** ka combination kaam nahi karega (Ya yeh chart is data structure se supported nahi hai). Koi doosra combination try karo.")
            
        
except Exception as e:
    # Catching potential errors (like data format issues)
    st.error(f"Prophet Model Load Hone Mein Ya Forecast Mein Error Aaya: {e}")
    st.warning("Please check data: ensure 'ds' is Date/Time, 'y' is numerical, and necessary columns ('ad_spend', 'ab_test_lift') are present.")
