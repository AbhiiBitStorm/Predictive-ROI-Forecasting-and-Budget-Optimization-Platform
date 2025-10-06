💎 Strategic Campaign Performance Suite (SCPS)
Predictive ROI Forecasting and Budget Optimization Platform
The Strategic Campaign Performance Suite (SCPS) is a high-fidelity, interactive Business Intelligence (BI) dashboard developed using Plotly Dash. It transforms raw marketing spend data into actionable financial intelligence by leveraging time-series forecasting (Prophet) and advanced data segmentation (K-Means Clustering).

This project is built to enable data-driven budget reallocation, providing clear visibility into campaign ROI, trend decomposition, and future performance scenarios.

🚀 Key Features & Analytical Depth
Feature Category

Description

Technical Implementation

Predictive Forecasting

What-If Analysis: Dynamically forecast campaign ROI for the next 90 days and simulate the financial impact of various budget reallocation strategies via interactive sliders.

Prophet Time-Series Model, Custom What-If Regression Logic.

Advanced Segmentation

K-Means Clustering: Automatically segment campaign days based on ROI and Ad Spend metrics (e.g., separating 'High Value' days from 'Inefficient' days).

scikit-learn K-Means, Scatter Plot Visualization.

Model Explainability

Prophet Decomposition: Visualize the independent impact of long-term trends, weekly seasonality, and external factors (like A/B testing) on the final forecast.

Dynamic Plotly charts with component breakdown.

High-Fidelity Visuals

Includes Power BI-style custom charts like Animated Bar Races, Animated Bubble Charts, Waterfall Analysis, Treemaps, and Correlation Matrices.

Plotly Express Animation Frames and Go objects.

Interactivity & UX

Dynamic Slicers (Date Range, Metric Range, Categorical Filters), Click-to-Detail feature for deep data inspection, and seamless CSV Upload/Export.

Dash Callbacks, State Management, and Responsive CSS.

🛠️ Technology Stack
Core Framework: Python

Web Framework: Dash (for high-performance, responsive UI)

Forecasting: Prophet (Meta)

Data Analysis: Pandas, NumPy

Visualization: Plotly (for interactive and animated charts)

Machine Learning: scikit-learn (for K-Means Clustering)

⚙️ Installation and Setup
Prerequisites
You need Python 3.8+ installed on your system.

Steps
Clone the Repository:

git clone [YOUR-REPO-URL-HERE]
cd strategic_campaign_performance_suite

Install Dependencies:
This project requires several analytical and web libraries.

pip install dash pandas prophet plotly numpy scikit-learn

(Note: If Prophet installation fails, check the official documentation for platform-specific dependencies.)

Run the Application:
Execute the main Python file.

python dash_roi_dashboard.py

Access Dashboard:
Open your browser and navigate to http://127.0.0.1:8050/.

💾 Data Format
To use the custom upload feature in Tab 1, your CSV or Excel file must contain the following columns:

Column Name

Type

Description

ds

Date/DateTime

The time stamp required by Prophet.

y

Numerical

The cumulative ROI or Revenue metric.

ad_spend

Numerical

Daily ad budget spent. Used for Correlation/Clustering.

ab_test_lift

Numerical

A binary or value-based regressor for A/B test impact.

🤝 Contribution
Feel free to open issues or submit pull requests to enhance the visual library or optimize the forecasting model!