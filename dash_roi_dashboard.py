import dash
from dash import dcc
from dash import html
from dash.dependencies import Input, Output, State
from dash import dash_table 
import pandas as pd
import numpy as np
from prophet import Prophet
import plotly.graph_objects as go
import plotly.express as px
import base64
import io
import json # For JSON handling
from sklearn.cluster import KMeans # New: For K-Means Clustering

# --- Utility Functions (Data Loading, Model, Forecast) ---

def load_mock_data():
    """Generates 2 years of synthetic campaign data."""
    dates = pd.date_range(start="2023-01-01", periods=730, freq='D')
    base_revenue = 1000 + np.sin(np.arange(730) / 30) * 500 + np.random.normal(0, 100, 730)
    ad_spend = 50 + np.sin(np.arange(730) / 45) * 20 + np.random.normal(0, 5, 730)
    ab_test_lift = np.zeros(730)
    ab_test_lift[300:390] = 50 
    revenue = base_revenue + (ad_spend * 2) + ab_test_lift
    
    df = pd.DataFrame({
        'ds': dates,
        'y': revenue.cumsum(), 
        'ad_spend': ad_spend,
        'ab_test_lift': ab_test_lift 
    })
    return df

def parse_contents(contents, filename):
    """Parses uploaded file contents (CSV/Excel) into a DataFrame."""
    content_type, content_string = contents.split(',')
    decoded = base64.b64decode(content_string)
    
    try:
        if 'csv' in filename:
            df = pd.read_csv(io.StringIO(decoded.decode('utf-8')))
        elif 'xls' in filename or 'xlsx' in filename:
            df = pd.read_excel(io.BytesIO(decoded))
        
        # Data Cleaning and Preparation for Prophet
        if 'ds' in df.columns and 'y' in df.columns:
            df['ds'] = pd.to_datetime(df['ds'])
            df['y'] = pd.to_numeric(df['y'], errors='coerce')
            if 'ad_spend' in df.columns:
                 df['ad_spend'] = pd.to_numeric(df['ad_spend'], errors='coerce').fillna(0)
            if 'ab_test_lift' in df.columns:
                 df['ab_test_lift'] = pd.to_numeric(df['ab_test_lift'], errors='coerce').fillna(0)
            return df
            
    except Exception as e:
        print(f"Error processing file: {e}")
        return None # Return None on error

def train_prophet_model(df):
    """Trains the Prophet model with custom regressors."""
    model = Prophet(yearly_seasonality=True, weekly_seasonality=True, seasonality_mode='additive')
    if 'ab_test_lift' in df.columns:
        model.add_regressor('ab_test_lift') 
    model.fit(df)
    return model

def generate_forecast_and_whatif(df, model, future_days, budget_increase_percent):
    """Generates baseline and what-if forecasts."""
    future = model.make_future_dataframe(periods=future_days)
    if 'ab_test_lift' in df.columns:
        future['ab_test_lift'] = 0.0 
    forecast = model.predict(future)
    
    if budget_increase_percent != 0:
        what_if_lift = (forecast['yhat'] * (budget_increase_percent / 100) * 0.5)
        forecast['yhat_whatif'] = forecast['yhat'] + what_if_lift
        forecast['yhat_lower_whatif'] = forecast['yhat_lower'] + what_if_lift
        forecast['yhat_upper_whatif'] = forecast['yhat_upper'] + what_if_lift
    else:
        forecast['yhat_whatif'] = forecast['yhat']
        forecast['yhat_lower_whatif'] = forecast['yhat_lower']
        forecast['yhat_upper_whatif'] = forecast['yhat_upper']
        
    return forecast

def create_kpi_gauge(roi_change):
    """Creates the animated KPI gauge for ROI lift."""
    if roi_change >= 10:
        color = "#00B050"
    elif roi_change >= 0:
        color = "#FFC000"
    else:
        color = "#FF0000"
        
    fig = go.Figure(go.Indicator(
        mode = "gauge+number+delta",
        value = roi_change,
        title = {'text': "Expected ROI Lift (%)", 'font': {'size': 18, 'color': color}},
        delta = {'reference': 0, 'increasing': {'color': color}},
        gauge = {
            'axis': {'range': [-20, 20], 'tickwidth': 1, 'tickcolor': "darkgray"},
            'bar': {'color': color, 'thickness': 0.6},
            'steps': [
                {'range': [-20, 0], 'color': 'lightcoral'},
                {'range': [0, 5], 'color': 'lightyellow'},
                {'range': [5, 20], 'color': 'lightgreen'}]
        }
    ))
    fig.update_layout(height=300, margin=dict(l=20, r=20, t=20, b=20), template='plotly_white')
    return fig

def create_forecast_chart(df, forecast, budget_increase_percent):
    """Creates the main interactive forecast and what-if chart."""
    fig = go.Figure()
    # Standard Forecast CI Area
    fig.add_trace(go.Scatter(
        x=pd.concat([forecast['ds'], forecast['ds'].iloc[::-1]]),
        y=pd.concat([forecast['yhat_upper'], forecast['yhat_lower'].iloc[::-1]]),
        fill='toself', fillcolor='rgba(130, 130, 130, 0.15)', line=dict(color='rgba(255,255,255,0)'),
        name='Baseline CI', hoverinfo='skip'
    ))
    # Standard Forecast Line
    fig.add_trace(go.Scatter(
        x=forecast['ds'], y=forecast['yhat'], name='Baseline Forecast',
        line=dict(color='#A0A0A0', width=1, dash='dot') 
    ))
    # What-if Confidence Interval Area
    fig.add_trace(go.Scatter(
        x=pd.concat([forecast['ds'], forecast['ds'].iloc[::-1]]),
        y=pd.concat([forecast['yhat_upper_whatif'], forecast['yhat_lower_whatif'].iloc[::-1]]),
        fill='toself', fillcolor='rgba(60, 153, 220, 0.2)', line=dict(color='rgba(255,255,255,0)'),
        name=f'What-If CI ({budget_increase_percent}%)', hoverinfo='skip'
    ))
    # What-if Line
    fig.add_trace(go.Scatter(
        x=forecast['ds'], y=forecast['yhat_whatif'], name=f"What-If Forecast ({budget_increase_percent}%)",
        line=dict(color='#3C99DC', dash='solid', width=3) 
    ))
    # Actual Data Trace
    actual_data_to_plot = df[df['ds'] <= forecast['ds'].iloc[0]]
    fig.add_trace(go.Scatter(
        x=actual_data_to_plot['ds'], y=actual_data_to_plot['y'], name='Historical ROI',
        line=dict(color='#FF5733', width=2)
    ))

    fig.update_layout(
        title="ROI Forecast (Prophet) & Budget Reallocation What-If Analysis",
        template='plotly_white', height=600,
        margin=dict(l=20, r=20, t=50, b=20),
        transition={'duration': 500, 'easing': 'cubic-in-out'}
    )
    return fig

# --- New Function for Prophet Decomposition Charts ---
def create_prophet_decomposition_chart(df, component_type, chart_type='Line'):
    """Creates individual component charts (Trend, Weekly, Regressor)."""
    
    # Identify the correct column for the component
    if component_type == 'trend':
        col = 'trend'
        title = "Long-Term Trend Component"
    elif component_type == 'weekly':
        col = 'weekly'
        title = "Weekly Seasonality Component"
        # Weekly seasonality needs aggregation to 7 days
        df_plot = df.groupby(df['ds'].dt.day_name())[col].mean().reindex(['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']).reset_index()
        x_col = 'ds'
        y_col = col
    elif component_type == 'ab_test_lift':
        col = 'ab_test_lift'
        title = "A/B Test Regressor Impact"
        df_plot = df.copy()
    else:
        return go.Figure()
        
    
    if component_type == 'trend' or component_type == 'ab_test_lift':
        df_plot = df.copy() # Use the full forecast dataframe for time-series components
        x_col = 'ds'
        y_col = col

        if chart_type == 'Line':
            fig = px.line(df_plot, x=x_col, y=y_col, title=title, template='plotly_white', color_discrete_sequence=['#4CAF50'])
        elif chart_type == 'Area':
            fig = px.area(df_plot, x=x_col, y=y_col, title=title, template='plotly_white', color_discrete_sequence=['#4CAF50'])
        elif chart_type == 'Bar':
            fig = px.bar(df_plot, x=x_col, y=y_col, title=title, template='plotly_white', color_discrete_sequence=['#4CAF50'])
    
    elif component_type == 'weekly':
        # Weekly aggregation is already done above for 'df_plot'
        if chart_type == 'Line':
            fig = px.line(df_plot, x='ds', y=col, title=title, template='plotly_white', color_discrete_sequence=['#FFC107'])
        elif chart_type == 'Area':
            fig = px.area(df_plot, x='ds', y=col, title=title, template='plotly_white', color_discrete_sequence=['#FFC107'])
        elif chart_type == 'Bar':
            fig = px.bar(df_plot, x='ds', y=col, title=title, template='plotly_white', color_discrete_sequence=['#FFC107'])

    else:
        fig = go.Figure()

    fig.update_layout(
        height=300, 
        margin=dict(l=20, r=20, t=50, b=20),
        transition={'duration': 400, 'easing': 'cubic-in-out'}
    )
    return fig

# --- New Function for Correlation Matrix ---
def create_correlation_matrix(df):
    """Creates a professional correlation heatmap for all numeric columns."""
    # Only use numeric columns for correlation
    numeric_cols = ['y', 'daily_y', 'ad_spend', 'ab_test_lift']
    df_corr = df[df.columns.intersection(numeric_cols)].corr()

    fig = px.imshow(
        df_corr,
        text_auto=".2f",
        aspect="auto",
        color_continuous_scale='RdBu_r',
        range_color=[-1, 1]
    )
    fig.update_layout(
        title='Auto-Correlation Matrix (All Metrics)',
        template='plotly_white',
        xaxis_title="",
        yaxis_title="",
        height=600,
        transition={'duration': 500}
    )
    return fig

# --- New Function for K-Means Clustering ---
def create_clustering_visual(df):
    """Performs K-Means clustering and visualizes the clusters."""
    # Ensure all required columns are present and data is sufficient
    required_cols = ['daily_y', 'ad_spend']
    if not all(col in df.columns for col in required_cols) or len(df.dropna(subset=required_cols)) < 5:
        return go.Figure().add_annotation(text="Clustering requires at least 5 rows with 'daily_y' and 'ad_spend' data.", x=0.5, y=0.5, showarrow=False)
        
    X = df[required_cols].dropna().copy()
    
    # K=3 is a good starting point for segmentation (High/Medium/Low performance)
    n_clusters = 3
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    
    # Store results back in the main dataframe slice
    df_clustered = df.loc[X.index].copy()
    df_clustered['Cluster'] = kmeans.fit_predict(X).astype(str)
    
    # Calculate Centroids for better understanding (optional for the chart)
    centroids = df_clustered.groupby('Cluster')[required_cols].mean().reset_index()
    
    fig = px.scatter(
        df_clustered,
        x='ad_spend',
        y='daily_y',
        color='Cluster',
        hover_data={'ds': True, 'daily_y': ':.2f', 'ad_spend': ':.2f'},
        title='K-Means Clustering: Identifying Campaign Segments (K=3)',
        template='plotly_white'
    )
    fig.update_layout(transition={'duration': 500})
    return fig


# --- Dash App Initialization ---
app = dash.Dash(__name__)

# Load mock data; this will be used if no file is uploaded
MOCK_DATA = load_mock_data()
MOCK_DATA['day_of_week'] = MOCK_DATA['ds'].dt.day_name()
MOCK_DATA['daily_y'] = MOCK_DATA['y'].diff().fillna(MOCK_DATA['y'].iloc[0]) 

# --- Define Dash Layout (with Tabs) ---

# Global Style for Professional Look
CARD_STYLE = {
    'backgroundColor': '#ffffff', 
    'padding': '20px', 
    'boxShadow': '0 6px 15px rgba(0,0,0,0.1)', # Deeper Shadow
    'borderRadius': '12px', 
    'marginBottom': '20px',
    'height': 'fit-content'
}

# New Style for Click Details
DETAIL_CARD_STYLE = CARD_STYLE.copy()
DETAIL_CARD_STYLE.update({
    'backgroundColor': '#f0f4f7', 
    'borderLeft': '5px solid #3C99DC',
    'padding': '15px',
    'fontSize': '1.1em'
})


app.layout = html.Div(style={'backgroundColor': '#e8eef2', 'fontFamily': 'Inter', 'padding': '20px'}, children=[
    # UPDATED HEADLINE
    html.H1("💰 Dynamic Marketing ROI Forecasting & Segmentation Platform", style={'textAlign': 'center', 'color': '#333333', 'paddingBottom': '10px'}),
    
    # Hidden Store to save loaded data (JSON format mein)
    dcc.Store(id='uploaded-data-store', data=MOCK_DATA.to_json(date_format='iso', orient='split')),

    dcc.Tabs(id="tabs-graph", value='tab-forecast', style={'fontFamily': 'Inter', 'fontWeight': 'bold'}, children=[
        
        # TAB 1: Forecast & What-If
        dcc.Tab(label='🎯 Forecast & What-If Analysis', value='tab-forecast', className='custom-tab', children=[
            html.Div(style={'display': 'flex', 'flexWrap': 'wrap', 'paddingTop': '20px'}, children=[ # FlexWrap added for mobile responsiveness
                # --- Control/KPI Area (25% on desktop, 100% on mobile) ---
                html.Div(style={'width': '100%', '@media (min-width: 900px)': {'width': '25%'}, 'height': 'fit-content', 'paddingRight': '2%'}, children=[
                    html.Div(style=CARD_STYLE, children=[
                        # Data Upload Feature
                        html.H3("1. 💾 Upload Campaign Data", style={'color': '#555555'}),
                        dcc.Upload(
                            id='upload-data',
                            children=html.Div(['Drag and Drop or ', html.A('Select a File', style={'color': '#3C99DC', 'fontWeight': 'bold'})]),
                            style={
                                'width': '100%', 'height': '60px', 'lineHeight': '60px',
                                'borderWidth': '1px', 'borderStyle': 'dashed', 'borderRadius': '5px',
                                'textAlign': 'center', 'margin': '10px 0', 'cursor': 'pointer', 'borderColor': '#3C99DC'
                            },
                            multiple=False
                        ),
                        html.Div(id='upload-status', style={'marginBottom': '20px', 'color': '#00B050'}),
                    ]),
                    
                    html.Div(style=CARD_STYLE, children=[
                        # What-If Analysis Controls
                        html.H3("2. 🎯 What-If Analysis Inputs", style={'color': '#555555'}),
                        html.Label('Budget Reallocation (%)', style={'marginTop': '10px', 'display': 'block'}),
                        dcc.Slider(
                            id='budget-slider',
                            min=-50, max=50, step=5, value=10,
                            marks={i: f'{i}%' for i in range(-50, 51, 10)},
                        ),
                        html.Div(id='slider-output', style={'textAlign': 'center', 'marginTop': '10px', 'fontSize': '1.1em', 'fontWeight': 'bold', 'color': '#3C99DC'}),
                        
                        html.H3("What-If Result (KPI)", style={'marginTop': '30px', 'color': '#555555'}),
                        dcc.Loading(
                            id="loading-gauge",
                            type="circle",
                            children=dcc.Graph(id='kpi-gauge', config={'displayModeBar': False})
                        )
                    ]),
                    
                    # Data Download Button
                    html.Div(style=CARD_STYLE, children=[
                        html.H3("3. 📄 Data/Report Export", style={'color': '#555555'}),
                        html.A(
                            "⬇️ Download Current Data (CSV)",
                            id="download-data-link",
                            download="roi_dashboard_data.csv",
                            href="",
                            target="_blank",
                            style={'display': 'block', 'textAlign': 'center', 'padding': '10px', 'marginTop': '10px', 'backgroundColor': '#5BC0DE', 'color': 'white', 'borderRadius': '5px', 'fontWeight': 'bold', 'textDecoration': 'none'}
                        )
                    ]),
                ]),
                
                # --- Main Chart Area (73% on desktop, 100% on mobile) ---
                html.Div(style={'width': '100%', '@media (min-width: 900px)': {'width': '73%'}, 'height': 'fit-content'}, children=[
                    html.Div(style=CARD_STYLE, children=[
                        html.H3("ROI Forecast & Budget Impact Analysis", style={'color': '#333333'}),
                        dcc.Loading(
                            id="loading-forecast",
                            type="circle",
                            children=dcc.Graph(id='forecast-chart', style={'height': '600px'})
                        )
                    ])
                ])
            ]),
        ]),
        
        # TAB 2: Prophet Model Decomposition (New Tab)
        dcc.Tab(label='🔍 Model Decomposition Analysis', value='tab-decomposition', children=[
            html.Div(style={'padding': '20px'}, children=[
                html.H3("Prophet Model Component Breakdown", style={'color': '#333333', 'marginBottom': '20px'}),
                
                # Controls for Chart Types
                html.Div(style=CARD_STYLE, children=[
                    html.Div(style={'display': 'flex', 'flexWrap': 'wrap', 'gap': '30px'}, children=[ # FlexWrap added
                        html.Div(style={'width': '100%', '@media (min-width: 900px)': {'width': '30%'}, 'marginBottom': '10px'}, children=[
                            html.Label('Trend Chart Type', style={'fontWeight': 'bold', 'color': '#4CAF50'}),
                            dcc.Dropdown(id='trend-chart-type', options=[{'label': c, 'value': c} for c in ['Line', 'Area', 'Bar']], value='Line', clearable=False)
                        ]),
                        html.Div(style={'width': '100%', '@media (min-width: 900px)': {'width': '30%'}, 'marginBottom': '10px'}, children=[
                            html.Label('Weekly Chart Type', style={'fontWeight': 'bold', 'color': '#FFC107'}),
                            dcc.Dropdown(id='weekly-chart-type', options=[{'label': c, 'value': c} for c in ['Line', 'Area', 'Bar']], value='Bar', clearable=False)
                        ]),
                        html.Div(style={'width': '100%', '@media (min-width: 900px)': {'width': '30%'}, 'marginBottom': '10px'}, children=[
                            html.Label('Regressor Chart Type', style={'fontWeight': 'bold', 'color': '#2196F3'}),
                            dcc.Dropdown(id='regressor-chart-type', options=[{'label': c, 'value': c} for c in ['Line', 'Area', 'Bar']], value='Area', clearable=False)
                        ]),
                    ])
                ]),

                # Component Charts Row 1
                dcc.Loading(
                    id="loading-decomposition",
                    type="circle",
                    children=html.Div([
                        html.Div(style={'width': '100%', '@media (min-width: 900px)': {'width': '49%'}, 'marginRight': '2%'}, children=[html.Div(style=CARD_STYLE, children=[
                            dcc.Graph(id='trend-chart', style={'height': '350px'})
                        ])]),
                        html.Div(style={'width': '100%', '@media (min-width: 900px)': {'width': '49%'}}, children=[html.Div(style=CARD_STYLE, children=[
                            dcc.Graph(id='weekly-chart', style={'height': '350px'})
                        ])]),
                    ], style={'display': 'flex', 'flexWrap': 'wrap', 'marginBottom': '0px'})
                ),

                # Component Charts Row 2
                html.Div([
                    html.Div(style={'width': '100%'}, children=[html.Div(style=CARD_STYLE, children=[
                        dcc.Graph(id='regressor-chart', style={'height': '350px'})
                    ])])
                ], style={'display': 'flex', 'marginBottom': '0px'}),
            ])
        ]),

        # TAB 3: Custom Visual Explorer (Power BI Style) - Renamed from TAB 2
        dcc.Tab(label='🎨 Custom Visual Explorer (Advanced BI Style)', value='tab-explorer', children=[
            html.Div(style={'padding': '20px'}, children=[
                html.H3("Custom Data Visualization & Dynamic Filters", style={'color': '#333333', 'marginBottom': '20px'}),
                
                # Custom Slicers (Controls)
                html.Div(style=CARD_STYLE, children=[
                    html.Div(style={'display': 'flex', 'flexWrap': 'wrap', 'gap': '20px'}, children=[ # FlexWrap added
                        
                        # Timeline Slicer (Range Slider)
                        html.Div(style={'width': '100%', '@media (min-width: 900px)': {'width': '30%'}}, children=[
                            html.Label('Timeline Slicer (Date Range Filter)', style={'fontWeight': 'bold'}),
                            dcc.RangeSlider(
                                id='timeline-slicer',
                                marks={},
                                value=[0, 729], 
                                allowCross=False
                            ),
                            html.Div(id='timeline-slicer-output', style={'fontSize': '0.9em', 'marginTop': '5px'})
                        ]),
                        
                        # Metric Slicer for Ad Spend
                        html.Div(style={'width': '100%', '@media (min-width: 900px)': {'width': '30%'}}, children=[
                            html.Label('Metric Slicer (Ad Spend Minimum)', style={'fontWeight': 'bold', 'color': '#FF5733'}),
                            dcc.Slider(
                                id='metric-slicer-ad-spend',
                                min=0, max=100, step=5, value=0,
                                marks={i: f'₹ {i}' for i in range(0, 101, 20)},
                            ),
                            html.Div(id='metric-slicer-output', style={'fontSize': '0.9em', 'marginTop': '5px'})
                        ]),
                        
                         # NEW: Categorical Slicer (Day of Week Filter)
                        html.Div(style={'width': '100%', '@media (min-width: 900px)': {'width': '30%'}}, children=[
                            html.Label('Categorical Slicer (Day of Week)', style={'fontWeight': 'bold', 'color': '#2196F3'}),
                            dcc.Checklist(
                                id='day-of-week-filter',
                                options=[{'label': day, 'value': day} for day in ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']],
                                value=['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday'],
                                inline=True,
                                style={'marginTop': '5px'}
                            ),
                        ]),
                    ]),
                    
                    # Chart Type and Y-Axis Selection in a separate row for better layout (FIXED SECTION)
                    html.Div(style={'marginTop': '20px', 'display': 'flex', 'flexWrap': 'wrap', 'gap': '20px'}, children=[
                        
                        # Y-Axis Dropdown (30% on desktop) - RE-ADDED
                        html.Div(style={'width': '100%', '@media (min-width: 900px)': {'width': '30%'}}, children=[
                            html.Label('Y-Axis / Value Metric', style={'fontWeight': 'bold'}),
                            dcc.Dropdown(
                                id='y-axis-dropdown',
                                options=[{'label': c.replace('_', ' ').title(), 'value': c} for c in MOCK_DATA.columns if MOCK_DATA[c].dtype in ['int64', 'float64']],
                                value='daily_y',
                                clearable=False
                            )
                        ]),
                        
                         # Chart Type Dropdown (65% on desktop)
                         html.Div(style={'width': '100%', '@media (min-width: 900px)': {'width': '65%'}}, children=[
                            html.Label('Chart Type Selection (Power BI Style)', style={'fontWeight': 'bold'}),
                            dcc.Dropdown(
                                id='chart-type-dropdown',
                                options=[
                                    {'label': 'Line Chart', 'value': 'Line'},
                                    {'label': 'Area Chart (Basic)', 'value': 'Area'},
                                    {'label': 'Bar/Column Chart (Clustered)', 'value': 'Bar'},
                                    {'label': 'Scatter / Bubble Chart', 'value': 'Scatter'},
                                    {'label': 'Pie Chart', 'value': 'Pie'},
                                    {'label': 'Doughnut Chart', 'value': 'Doughnut'},
                                    {'label': 'Treemap', 'value': 'Treemap'},
                                    {'label': 'Waterfall Chart', 'value': 'Waterfall'},
                                    {'label': 'Funnel Chart', 'value': 'Funnel'},
                                    {'label': 'Walkers Pictogram (Volume)', 'value': 'Pictogram'},
                                    {'label': 'Animated Bar Race (Ranking)', 'value': 'BarRace'}, 
                                    {'label': 'Animated Bubble Chart (Inovista)', 'value': 'AnimatedBubble'}, 
                                    {'label': 'Auto-Correlation Matrix 💥', 'value': 'CorrelationMatrix'},
                                    {'label': 'K-Means Clustering 🎯', 'value': 'Clustering'}, # NEW
                                    {'label': 'Table Visual / Matrix', 'value': 'Table'},
                                ],
                                value='Line',
                                clearable=False
                            )
                        ])
                    ])
                ]),
                
                # Dynamic Visual Container
                html.Div(style=CARD_STYLE, children=[
                    # KPI Card Placeholder
                    html.Div(id='kpi-card-output'),
                    # Main Chart/Table Output
                    dcc.Loading(
                        id="loading-custom-visual",
                        type="circle",
                        children=dcc.Graph(id='custom-chart-output', style={'height': '600px'})
                    )
                ]),

                # New: Click Detail Card (Interactivity ka Maza!)
                html.Div(style=DETAIL_CARD_STYLE, id='data-click-details', children=[
                    html.P("📊 Click on any data point in the chart to see details here.", style={'margin': '0'})
                ])
            ])
        ])
    ])
])

# --- Dash Callbacks ---

# CALLBACK 1: Data Upload and Data Store update (Triggers all downstream updates)
@app.callback(
    [Output('uploaded-data-store', 'data'),
     Output('upload-status', 'children'),
     Output('timeline-slicer', 'min'),
     Output('timeline-slicer', 'max'),
     Output('timeline-slicer', 'value'),
     Output('metric-slicer-ad-spend', 'max'), # Update max value dynamically
     Output('metric-slicer-ad-spend', 'value')], # Reset value
    [Input('upload-data', 'contents')],
    [State('upload-data', 'filename'),
     State('uploaded-data-store', 'data')]
)
def update_data_store(contents, filename, stored_data):
    # This logic determines which dataframe to use (uploaded or mock)
    df = MOCK_DATA
    status_text = html.Span("Using Mock Data (Upload CSV/XLSX to replace)", style={'color': '#FFC000', 'fontWeight': 'bold'})
    
    if contents is not None:
        new_df = parse_contents(contents, filename)
        if new_df is not None:
            df = new_df
            df['day_of_week'] = df['ds'].dt.day_name()
            df['daily_y'] = df['y'].diff().fillna(df['y'].iloc[0]) 
            status_text = html.Span(f"✅ File Uploaded: {filename} ({len(df)} days loaded)", style={'color': '#00B050', 'fontWeight': 'bold'})
        else:
            # If upload fails, stick to mock data but show error status
            status_text = html.Span("❌ Error: Invalid File Format or Missing ds/y Columns. Using Mock Data.", style={'color': '#FF0000', 'fontWeight': 'bold'})
    
    # Timeline Slicer properties update
    n_rows = len(df)
    
    # Metric Slicer Max Update (based on the actual max ad_spend in the current data)
    max_ad_spend = df['ad_spend'].max() if 'ad_spend' in df.columns else 100
    max_ad_spend = int(max_ad_spend * 1.1) # Add 10% buffer
    
    return (
        df.to_json(date_format='iso', orient='split'),
        status_text,
        0, 
        n_rows - 1, 
        [0, n_rows - 1], # Reset timeline slider value to full range
        max_ad_spend, # Update max ad spend slider
        0 # Reset ad spend slider to 0
    )


# CALLBACK 2: Forecast Tab update (Triggered by data change and slider change)
@app.callback(
    [Output('forecast-chart', 'figure'),
     Output('kpi-gauge', 'figure'),
     Output('slider-output', 'children')],
    [Input('budget-slider', 'value'),
     Input('uploaded-data-store', 'data')] 
)
def update_forecast_tab(budget_increase, stored_data):
    """Updates the forecast chart and KPI gauge based on user inputs and new data."""
    
    # Load data from store
    df = pd.read_json(stored_data, orient='split', convert_dates=['ds'])
    
    # The model must be retrained on new data
    model = train_prophet_model(df)
    
    # 1. Forecast Calculation
    forecast_days = 90
    forecast_df = generate_forecast_and_whatif(df, model, forecast_days, budget_increase)
    
    # 2. KPI Calculation
    last_actual_y = df['y'].iloc[-1]
    predicted_y = forecast_df['yhat_whatif'].iloc[-1]
    roi_change = (predicted_y - last_actual_y) / last_actual_y * 100
    
    # 3. Chart Generation
    forecast_figure = create_forecast_chart(df, forecast_df, budget_increase)
    gauge_figure = create_kpi_gauge(roi_change)
    
    slider_text = f"Budget Change: {budget_increase}% (What-If Applied)"
    
    return forecast_figure, gauge_figure, slider_text


# CALLBACK 3: Model Decomposition Tab update (Triggered by data change and dropdowns)
@app.callback(
    [Output('trend-chart', 'figure'),
     Output('weekly-chart', 'figure'),
     Output('regressor-chart', 'figure')],
    [Input('trend-chart-type', 'value'),
     Input('weekly-chart-type', 'value'),
     Input('regressor-chart-type', 'value'),
     Input('uploaded-data-store', 'data')] 
)
def update_decomposition_tab(trend_type, weekly_type, regressor_type, stored_data):
    
    df = pd.read_json(stored_data, orient='split', convert_dates=['ds'])
    
    # The model must be retrained for decomposition to work
    model = train_prophet_model(df)
    
    # Generate forecast components
    future = model.make_future_dataframe(periods=0)
    if 'ab_test_lift' in df.columns:
        future['ab_test_lift'] = df['ab_test_lift']
    forecast = model.predict(future)

    # Component Charts
    trend_fig = create_prophet_decomposition_chart(forecast, 'trend', trend_type)
    weekly_fig = create_prophet_decomposition_chart(forecast, 'weekly', weekly_type)
    regressor_fig = create_prophet_decomposition_chart(forecast, 'ab_test_lift', regressor_type)
    
    return trend_fig, weekly_fig, regressor_fig


# CALLBACK 4: Custom Visual Explorer Tab update (Triggered by data change and slicers)
@app.callback(
    [Output('custom-chart-output', 'figure'),
     Output('kpi-card-output', 'children'),
     Output('timeline-slicer-output', 'children'),
     Output('metric-slicer-output', 'children')],
    [Input('chart-type-dropdown', 'value'),
     Input('y-axis-dropdown', 'value'),
     Input('timeline-slicer', 'value'),
     Input('metric-slicer-ad-spend', 'value'),
     Input('day-of-week-filter', 'value'), # Categorical Filter
     Input('uploaded-data-store', 'data')] 
)
def update_custom_visual(chart_type, y_col, date_range_index, min_ad_spend, days_selected, stored_data):
    
    df_raw = pd.read_json(stored_data, orient='split', convert_dates=['ds'])
    
    # 1. Timeline Slicer Filtering
    start_index, end_index = date_range_index
    df = df_raw.iloc[start_index:end_index + 1].copy()

    # 1.5: Metric Slicer Filtering 
    df = df[df['ad_spend'] >= min_ad_spend].copy()
    metric_slicer_text = f"Minimum Daily Ad Spend: ₹ {min_ad_spend:,.2f}"
    
    # 1.6: Categorical Filter (NEW)
    df = df[df['day_of_week'].isin(days_selected)].copy()
    
    # Timeline Slicer Output Text
    start_date = df_raw.iloc[start_index]['ds'].strftime('%b %d, %Y')
    end_date = df_raw.iloc[end_index]['ds'].strftime('%b %d, %Y')
    timeline_text = f"Selected Range: {start_date} to {end_date}"
    
    # 2. KPI Card Logic (Total ROI for the filtered range)
    kpi_value = df['daily_y'].sum() if not df.empty else 0
    kpi_card = html.Div([
        html.H4("Total Daily ROI (Filtered Range KPI)", style={'color': '#555', 'marginBottom': '5px'}),
        html.P(f"₹ {kpi_value:,.2f}", style={'fontSize': '2em', 'fontWeight': 'bold', 'color': '#FF5733'})
    ], style={'padding': '10px 20px', 'backgroundColor': '#f0f0f0', 'borderRadius': '5px', 'marginBottom': '15px', 'boxShadow': '0 2px 4px rgba(0,0,0,0.05)'})
    
    # 3. Chart Generation Logic
    fig = go.Figure()
    fig.update_layout(template='plotly_white', height=600, transition={'duration': 500})
    
    if y_col not in df.columns or df[y_col].dtype not in ['int64', 'float64'] or df.empty:
        # Show an empty graph with a message if filtered data is empty or column is missing
        fig.add_annotation(text="No data to display after filtering.", x=0.5, y=0.5, showarrow=False, font={'size': 20, 'color': '#777'})
        return fig, kpi_card, timeline_text, metric_slicer_text

    title = f'{y_col.title()} by Time'
    
    if chart_type in ['Line', 'Area', 'Bar']:
        
        if chart_type == 'Line':
            fig = px.line(df, x='ds', y=y_col, title=title, template='plotly_white')
        elif chart_type == 'Area':
            fig = px.area(df, x='ds', y=y_col, title=title, template='plotly_white')
        elif chart_type == 'Bar':
            fig = px.bar(df, x='ds', y=y_col, title=title, template='plotly_white')

    elif chart_type == 'Scatter':
        fig = px.scatter(df, x='ad_spend', y=y_col, color='day_of_week', title=f'Correlation: Ad Spend vs {y_col.title()}', template='plotly_white')

    elif chart_type == 'AnimatedBubble':
        # Animated Bubble Chart (Inovista/Animated Bubble style)
        fig = px.scatter(
            df, 
            x='ad_spend', 
            y='daily_y', 
            size=y_col, 
            color='day_of_week',
            animation_frame=df['ds'].astype(str), # Animation frame needs string
            animation_group='day_of_week',
            size_max=55,
            title='Animated Bubble Chart: Ad Spend vs Daily ROI Over Time',
            template='plotly_white'
        )
        # Fast animation for engaging experience
        fig.layout.updatemenus[0].buttons[0].args[1]['frame']['duration'] = 100 

    elif chart_type in ['Pie', 'Doughnut']:
        agg_df = df.groupby('day_of_week')[y_col].sum().reset_index()
        hole_val = 0.5 if chart_type == 'Doughnut' else 0
        fig = px.pie(agg_df, names='day_of_week', values=y_col, title=f'{y_col.title()} Distribution by Day', hole=hole_val, template='plotly_white')

    elif chart_type == 'Treemap':
        df['year'] = df['ds'].dt.year
        df['quarter'] = df['ds'].dt.quarter
        fig = px.treemap(df.dropna(), path=[px.Constant("All"), 'year', 'quarter', 'day_of_week'], values=y_col, title=f'Treemap of {y_col.title()}', template='plotly_white')

    elif chart_type == 'Waterfall':
        summary = df.resample('M', on='ds')['daily_y'].sum().reset_index()
        summary['measure'] = ['relative'] * (len(summary) - 1) + ['total']
        summary['text'] = summary['daily_y'].apply(lambda x: f'{x:,.0f}')
        fig = go.Figure(go.Waterfall(name="Monthly Change", orientation = "v", x = summary['ds'].dt.strftime('%Y-%m'), text = summary['text'], y = summary['daily_y']))
        fig.update_layout(title=f"Monthly Change in {y_col.title()}", template='plotly_white')

    elif chart_type == 'Funnel':
        stages = pd.DataFrame({'stage': ['Stage 1: Awareness', 'Stage 2: Clicks', 'Stage 3: Leads', 'Stage 4: Conversion'], 'value': [df[y_col].sum() / 4, df[y_col].sum() / 8, df[y_col].sum() / 16, df[y_col].sum() / 32]})
        fig = px.funnel(stages, x='value', y='stage', title=f"Funnel Analysis (Values from {y_col.title()})", template='plotly_white')
    
    elif chart_type == 'BarRace':
        df['week'] = df['ds'].dt.isocalendar().week.astype(int)
        df['year'] = df['ds'].dt.year
        agg_df = df.groupby(['year', 'week', 'day_of_week'])[y_col].sum().reset_index()
        agg_df['time_frame'] = agg_df['year'].astype(str) + '-' + agg_df['week'].astype(str).str.zfill(2)
        
        fig = px.bar(
            agg_df, 
            x=y_col, y='day_of_week', color='day_of_week', 
            animation_frame='time_frame', animation_group='day_of-week',
            title=f"Animated Bar Race: Weekly {y_col.title()} by Day of Week",
            orientation='h', template='plotly_white'
        )
        fig.update_layout(showlegend=False, xaxis={'title': y_col.title()})

    elif chart_type == 'Pictogram':
        # NEW Pictogram Visual (Represents volume/scale by number of colored blocks/icons)
        kpi_sum = df['daily_y'].sum() / 1000 # Scaling for visualization
        
        fig = go.Figure(go.Bar(
            y=['Total ROI Volume (k)'],
            x=[kpi_sum],
            marker_color='#5CB85C',
            orientation='h',
            text=[f'{kpi_sum:,.1f}K Blocks'],
            textposition='inside',
            insidetextanchor='start',
        ))
        fig.update_layout(
            title="Walkers Pictogram: Total ROI Volume (Scaled)",
            xaxis={'range': [0, max(kpi_sum * 1.5, 50)], 'title': 'Scaled Units (1 Unit = ₹1000 ROI) '},
            yaxis={'visible': False},
            margin=dict(l=20, r=20, t=50, b=20),
            height=300
        )
    
    elif chart_type == 'CorrelationMatrix':
        # NEW: Correlation Matrix Visual
        fig = create_correlation_matrix(df)
        
    elif chart_type == 'Clustering': # NEW
        fig = create_clustering_visual(df)


    elif chart_type == 'Table':
        table_data = df[['ds', 'daily_y', 'ad_spend', 'ab_test_lift']].tail(20).to_dict('records')
        table = dash_table.DataTable(
            id='table-visual',
            columns=[{"name": i.replace('_', ' ').title(), "id": i} for i in ['ds', 'daily_y', 'ad_spend', 'ab_test_lift']],
            data=table_data,
            style_header={'backgroundColor': '#3C99DC', 'fontWeight': 'bold', 'color': 'white'},
            style_data_conditional=[{'if': {'row_index': 'odd'}, 'backgroundColor': 'rgb(248, 248, 248)'}],
            style_table={'overflowX': 'auto'}
        )
        # For the Table type, return a blank figure and show the table in the KPI card area
        return go.Figure(), html.Div([kpi_card, table]), timeline_text, metric_slicer_text

    
    return fig, kpi_card, timeline_text, metric_slicer_text


# CALLBACK 5: Display Chart Click Data in Detail Card (Interactivity Feature)
@app.callback(
    Output('data-click-details', 'children'),
    [Input('custom-chart-output', 'clickData')],
    [State('chart-type-dropdown', 'value')]
)
def display_click_data(clickData, chart_type):
    if clickData is None:
        return html.P("📊 Click on any data point in the chart to see details here.", style={'margin': '0'})

    point = clickData['points'][0]
    
    # Logic for Pie/Doughnut charts
    if chart_type in ['Pie', 'Doughnut']:
        label = point.get('label', 'N/A')
        value = point.get('value', 'N/A')
        percentage = point.get('percent', 'N/A')
        
        # Check if value is numeric before formatting
        try:
            value_numeric = float(value)
            value_formatted = f"₹ {value_numeric:,.2f}"
        except (ValueError, TypeError):
            value_formatted = str(value)
        
        return html.Div([
            html.H5("Clicked Data Point (Category Analysis)", style={'color': '#111'}),
            html.P(f"Category (Day/Group): {label}"),
            html.P(f"Total Value (Y-Axis): {value_formatted}"),
            html.P(f"Percentage of Total: {percentage}"),
        ])

    # General X/Y/Extra data
    x_val = point.get('x', 'N/A')
    y_val = point.get('y', 'N/A')
    
    # Ensure y_val is numeric before applying float formatting
    try:
        y_val_numeric = float(y_val)
        y_val_formatted = f"₹ {y_val_numeric:,.2f}"
    except (ValueError, TypeError):
        y_val_formatted = str(y_val) # If not a number, show as string
        
    curve_name = point.get('curveNumber', 'N/A') 

    return html.Div([
        html.H5("Clicked Data Point (Time Series / Correlation)", style={'color': '#111'}),
        html.P(f"X-Axis Value (Date/Spend): {x_val}"),
        html.P(f"Y-Axis Value (ROI/Revenue): {y_val_formatted}"),
        html.P(f"Point Index: {point.get('pointIndex', 'N/A')}"),
        html.P("Use the Table visual for more data related to this point."),
    ])


# CALLBACK 6: Download CSV button functionality
@app.callback(
    Output('download-data-link', 'href'),
    [Input('download-data-link', 'n_clicks')],
    [State('uploaded-data-store', 'data')]
)
def generate_csv_download(n_clicks, stored_data):
    if n_clicks is None or n_clicks == 0:
        return ''
    
    # Read the data from the store
    df = pd.read_json(stored_data, orient='split', convert_dates=['ds'])
    
    # Convert DataFrame to CSV string
    csv_string = df.to_csv(index=False, encoding='utf-8')
    
    # Encode to base64 for download link
    csv_b64 = base64.b64encode(csv_string.encode()).decode()
    return f'data:text/csv;base64,{csv_b64}'


if __name__ == '__main__':
    # Dependencies required: pip install dash pandas prophet plotly numpy scikit-learn
    # Run this command: python dash_roi_dashboard.py
    app.run(debug=True)
