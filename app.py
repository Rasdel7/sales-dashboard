import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(
    page_title="Sales Dashboard",
    page_icon="💼",
    layout="wide"
)

st.title("💼 Sales Dashboard & Revenue Predictor")
st.markdown("Analyze sales performance and "
            "predict future revenue using ML.")
st.markdown("---")

# Generate realistic sales dataset
@st.cache_data
def generate_sales_data():
    np.random.seed(42)
    dates      = pd.date_range(
        start='2022-01-01',
        end='2024-12-31',
        freq='D'
    )
    products   = [
        'Smartphone', 'Laptop', 'Earphones',
        'Smartwatch', 'Tablet'
    ]
    regions    = [
        'North', 'South', 'East',
        'West', 'Central'
    ]
    categories = [
        'Electronics', 'Electronics',
        'Accessories', 'Wearables', 'Electronics'
    ]
    rows = []
    for date in dates:
        n_sales = np.random.randint(5, 20)
        for _ in range(n_sales):
            prod_idx  = np.random.randint(
                0, len(products))
            product   = products[prod_idx]
            category  = categories[prod_idx]
            region    = np.random.choice(regions)

            base_prices = {
                'Smartphone': 15000,
                'Laptop':     55000,
                'Earphones':  2500,
                'Smartwatch': 8000,
                'Tablet':     25000
            }
            base   = base_prices[product]
            price  = base * np.random.uniform(
                0.85, 1.15)
            qty    = np.random.randint(1, 5)

            # Seasonal boost
            month = date.month
            if month in [10, 11, 12]:
                qty = int(qty * 1.4)

            revenue = price * qty
            rows.append({
                'date':     date,
                'product':  product,
                'category': category,
                'region':   region,
                'price':    round(price, 2),
                'quantity': qty,
                'revenue':  round(revenue, 2)
            })

    df             = pd.DataFrame(rows)
    df['month']    = df['date'].dt.month
    df['year']     = df['date'].dt.year
    df['quarter']  = df['date'].dt.quarter
    df['day_name'] = df['date'].dt.day_name()
    return df

df = generate_sales_data()

# Sidebar filters
st.sidebar.header("🔍 Filters")

year_filter = st.sidebar.multiselect(
    "Year:",
    sorted(df['year'].unique()),
    default=sorted(df['year'].unique())
)
product_filter = st.sidebar.multiselect(
    "Product:",
    df['product'].unique(),
    default=df['product'].unique()
)
region_filter = st.sidebar.multiselect(
    "Region:",
    df['region'].unique(),
    default=df['region'].unique()
)

# Apply filters
filtered = df[
    (df['year'].isin(year_filter)) &
    (df['product'].isin(product_filter)) &
    (df['region'].isin(region_filter))
].copy()

# Tabs
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Overview",
    "📈 Trends",
    "🗺️ Regional",
    "🏆 Products",
    "🔮 Predict"
])

# Tab 1 — Overview
with tab1:
    st.markdown("### 📊 Business Overview")

    total_rev  = filtered['revenue'].sum()
    total_qty  = filtered['quantity'].sum()
    avg_order  = filtered['revenue'].mean()
    total_days = filtered['date'].nunique()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Revenue",
              f"₹{total_rev/1e7:.2f} Cr")
    c2.metric("Total Units Sold",
              f"{total_qty:,}")
    c3.metric("Avg Order Value",
              f"₹{avg_order:,.0f}")
    c4.metric("Active Days",
              f"{total_days:,}")

    st.markdown("---")
    left, right = st.columns(2)

    with left:
        # Monthly revenue
        monthly = filtered.groupby(
            ['year', 'month']
        )['revenue'].sum().reset_index()
        monthly['date'] = pd.to_datetime(
            monthly[['year', 'month']].assign(
                day=1))

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=monthly['date'],
            y=monthly['revenue'] / 1e5,
            mode='lines+markers',
            name='Revenue',
            line=dict(color='#3498db', width=2),
            fill='tozeroy',
            fillcolor='rgba(52,152,219,0.1)'
        ))
        fig.update_layout(
            title='Monthly Revenue (₹ Lakhs)',
            xaxis_title='Month',
            yaxis_title='Revenue (₹ Lakhs)',
            height=350,
            template='plotly_white'
        )
        st.plotly_chart(fig,
                        use_container_width=True)

    with right:
        # Revenue by category
        cat_rev = filtered.groupby(
            'category')['revenue'].sum()

        fig2 = px.pie(
            values=cat_rev.values,
            names=cat_rev.index,
            title='Revenue by Category',
            color_discrete_sequence=px.colors
                .qualitative.Set3
        )
        fig2.update_layout(height=350)
        st.plotly_chart(fig2,
                        use_container_width=True)

# Tab 2 — Trends
with tab2:
    st.markdown("### 📈 Sales Trends")

    col1, col2 = st.columns(2)

    with col1:
        # Quarterly revenue
        q_rev = filtered.groupby(
            ['year', 'quarter']
        )['revenue'].sum().reset_index()
        q_rev['period'] = (
            'Q' + q_rev['quarter'].astype(str)
            + ' ' +
            q_rev['year'].astype(str)
        )

        fig3 = px.bar(
            q_rev,
            x='period', y='revenue',
            title='Quarterly Revenue',
            color='revenue',
            color_continuous_scale='Blues'
        )
        fig3.update_layout(
            height=350,
            template='plotly_white',
            yaxis_title='Revenue (₹)',
            xaxis_title='Quarter'
        )
        st.plotly_chart(fig3,
                        use_container_width=True)

    with col2:
        # Day of week
        dow_rev = filtered.groupby(
            'day_name')['revenue'].mean()
        day_order = [
            'Monday', 'Tuesday', 'Wednesday',
            'Thursday', 'Friday',
            'Saturday', 'Sunday'
        ]
        dow_rev = dow_rev.reindex(
            [d for d in day_order
             if d in dow_rev.index])

        fig4 = px.bar(
            x=dow_rev.index,
            y=dow_rev.values,
            title='Avg Revenue by Day of Week',
            color=dow_rev.values,
            color_continuous_scale='Greens'
        )
        fig4.update_layout(
            height=350,
            template='plotly_white',
            yaxis_title='Avg Revenue (₹)',
            xaxis_title='Day'
        )
        st.plotly_chart(fig4,
                        use_container_width=True)

    # YoY comparison
    st.markdown("#### 📊 Year-over-Year")
    yoy = filtered.groupby(
        ['year', 'month']
    )['revenue'].sum().reset_index()

    fig5 = go.Figure()
    colors_yoy = ['#3498db',
                  '#2ecc71', '#e74c3c']
    for i, year in enumerate(
        sorted(yoy['year'].unique())
    ):
        yr_data = yoy[yoy['year'] == year]
        fig5.add_trace(go.Scatter(
            x=yr_data['month'],
            y=yr_data['revenue'] / 1e5,
            mode='lines+markers',
            name=str(year),
            line=dict(
                color=colors_yoy[
                    i % len(colors_yoy)],
                width=2)
        ))
    fig5.update_layout(
        title='Year-over-Year Revenue (₹ Lakhs)',
        xaxis_title='Month',
        yaxis_title='Revenue (₹ Lakhs)',
        xaxis=dict(tickvals=list(range(1, 13)),
                   ticktext=['Jan', 'Feb', 'Mar',
                             'Apr', 'May', 'Jun',
                             'Jul', 'Aug', 'Sep',
                             'Oct', 'Nov', 'Dec']),
        height=400,
        template='plotly_white'
    )
    st.plotly_chart(fig5,
                    use_container_width=True)

# Tab 3 — Regional
with tab3:
    st.markdown("### 🗺️ Regional Analysis")

    col1, col2 = st.columns(2)

    with col1:
        region_rev = filtered.groupby(
            'region')['revenue'].sum()\
            .sort_values(ascending=False)

        fig6 = px.bar(
            x=region_rev.index,
            y=region_rev.values / 1e5,
            title='Revenue by Region (₹ Lakhs)',
            color=region_rev.values,
            color_continuous_scale='Reds'
        )
        fig6.update_layout(
            height=350,
            template='plotly_white',
            yaxis_title='Revenue (₹ Lakhs)',
            xaxis_title='Region'
        )
        st.plotly_chart(fig6,
                        use_container_width=True)

    with col2:
        region_qty = filtered.groupby(
            'region')['quantity'].sum()\
            .sort_values(ascending=False)

        fig7 = px.pie(
            values=region_qty.values,
            names=region_qty.index,
            title='Units Sold by Region',
            color_discrete_sequence=
                px.colors.qualitative.Pastel
        )
        fig7.update_layout(height=350)
        st.plotly_chart(fig7,
                        use_container_width=True)

    # Region product heatmap
    st.markdown(
        "#### 🔥 Region × Product Heatmap")
    heatmap_data = filtered.groupby(
        ['region', 'product']
    )['revenue'].sum().unstack(fill_value=0)

    fig8 = px.imshow(
        heatmap_data / 1e5,
        title='Revenue Heatmap: Region × Product',
        color_continuous_scale='Blues',
        labels=dict(color='Revenue (₹L)')
    )
    fig8.update_layout(
        height=350,
        template='plotly_white'
    )
    st.plotly_chart(fig8,
                    use_container_width=True)

# Tab 4 — Products
with tab4:
    st.markdown("### 🏆 Product Performance")

    prod_stats = filtered.groupby('product').agg(
        Revenue=('revenue', 'sum'),
        Units=('quantity', 'sum'),
        Avg_Price=('price', 'mean'),
        Orders=('revenue', 'count')
    ).reset_index()
    prod_stats['Revenue_L'] = (
        prod_stats['Revenue'] / 1e5).round(2)
    prod_stats = prod_stats.sort_values(
        'Revenue', ascending=False)

    col1, col2 = st.columns(2)

    with col1:
        fig9 = px.bar(
            prod_stats,
            x='product',
            y='Revenue_L',
            title='Revenue by Product (₹ Lakhs)',
            color='Revenue_L',
            color_continuous_scale='Viridis'
        )
        fig9.update_layout(
            height=350,
            template='plotly_white'
        )
        st.plotly_chart(fig9,
                        use_container_width=True)

    with col2:
        fig10 = px.scatter(
            prod_stats,
            x='Units', y='Revenue_L',
            size='Avg_Price',
            color='product',
            title='Units vs Revenue vs Price',
            labels={
                'Revenue_L': 'Revenue (₹L)',
                'Units': 'Units Sold'
            }
        )
        fig10.update_layout(
            height=350,
            template='plotly_white'
        )
        st.plotly_chart(fig10,
                        use_container_width=True)

    st.markdown("#### 📋 Product Summary")
    display = prod_stats[[
        'product', 'Revenue_L',
        'Units', 'Avg_Price', 'Orders'
    ]].copy()
    display.columns = [
        'Product', 'Revenue (₹L)',
        'Units Sold', 'Avg Price (₹)',
        'Total Orders'
    ]
    display['Avg Price (₹)'] = \
        display['Avg Price (₹)'].round(0)
    st.dataframe(display,
                 use_container_width=True,
                 hide_index=True)

# Tab 5 — Predict
with tab5:
    st.markdown("### 🔮 Revenue Prediction")

    # Prepare data
    monthly_rev = filtered.groupby(
        ['year', 'month']
    )['revenue'].sum().reset_index()
    monthly_rev['time_idx'] = range(
        len(monthly_rev))
    monthly_rev['month_sin'] = np.sin(
        2 * np.pi *
        monthly_rev['month'] / 12)
    monthly_rev['month_cos'] = np.cos(
        2 * np.pi *
        monthly_rev['month'] / 12)

    X = monthly_rev[[
        'time_idx', 'month_sin', 'month_cos'
    ]]
    y = monthly_rev['revenue']

    # Train
    model_gb = GradientBoostingRegressor(
        n_estimators=100, random_state=42)
    model_gb.fit(X, y)

    train_preds = model_gb.predict(X)
    mae = mean_absolute_error(y, train_preds)
    r2  = r2_score(y, train_preds)

    col1, col2 = st.columns(2)
    col1.metric("Model R² Score",
                f"{r2:.3f}")
    col2.metric("MAE",
                f"₹{mae/1e5:.2f} Lakhs")

    # Forecast next N months
    forecast_months = st.slider(
        "Forecast months ahead:",
        1, 24, 6
    )

    last_idx   = monthly_rev['time_idx'].max()
    last_year  = monthly_rev['year'].max()
    last_month = monthly_rev[
        monthly_rev['year'] == last_year
    ]['month'].max()

    future_rows = []
    for i in range(1, forecast_months + 1):
        new_month = (last_month + i - 1) % 12 + 1
        new_year  = last_year + (
            last_month + i - 1) // 12
        new_idx   = last_idx + i
        future_rows.append({
            'time_idx':  new_idx,
            'month':     new_month,
            'year':      new_year,
            'month_sin': np.sin(
                2 * np.pi * new_month / 12),
            'month_cos': np.cos(
                2 * np.pi * new_month / 12)
        })

    future_df = pd.DataFrame(future_rows)
    future_preds = model_gb.predict(
        future_df[['time_idx',
                   'month_sin',
                   'month_cos']]
    )

    # Chart
    fig11 = go.Figure()
    fig11.add_trace(go.Scatter(
        x=list(range(len(y))),
        y=y.values / 1e5,
        mode='lines',
        name='Historical',
        line=dict(color='#3498db', width=2)
    ))
    fig11.add_trace(go.Scatter(
        x=list(range(
            len(y),
            len(y) + forecast_months)),
        y=future_preds / 1e5,
        mode='lines+markers',
        name='Predicted',
        line=dict(color='#e74c3c',
                  width=2,
                  dash='dash'),
        marker=dict(size=8)
    ))
    fig11.update_layout(
        title=f'Revenue Forecast — '
              f'Next {forecast_months} Months',
        xaxis_title='Month Index',
        yaxis_title='Revenue (₹ Lakhs)',
        height=450,
        template='plotly_white'
    )
    st.plotly_chart(fig11,
                    use_container_width=True)

    # Forecast table
    future_df['Revenue_Predicted'] = \
        future_preds.round(2)
    future_df['Month_Name'] = \
        pd.to_datetime(
            future_df[['year', 'month']]
            .assign(day=1)
        ).dt.strftime('%b %Y')

    display_fc = future_df[[
        'Month_Name', 'Revenue_Predicted'
    ]].copy()
    display_fc.columns = [
        'Month', 'Predicted Revenue (₹)']
    display_fc['Predicted Revenue (₹)'] = \
        display_fc[
            'Predicted Revenue (₹)'
        ].apply(lambda x: f"₹{x:,.0f}")

    st.dataframe(display_fc,
                 use_container_width=True,
                 hide_index=True)

    total_predicted = future_preds.sum()
    st.success(
        f"💰 Total predicted revenue for "
        f"next {forecast_months} months: "
        f"**₹{total_predicted/1e7:.2f} Crores**"
    )

st.markdown("---")
st.markdown(
    "Built by **Jyotiraditya** | "
    "Sales Dashboard & Revenue Predictor | "
    "Powered by Gradient Boosting + Plotly"
)