import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from io import StringIO

# Page configuration
st.set_page_config(page_title="Distribution Fitting Tool", layout="wide", initial_sidebar_state="expanded")

# Custom CSS for better aesthetics
st.markdown("""
    <style>
    .main {
        padding: 0rem 1rem;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 2px;
    }
    .stTabs [data-baseweb="tab"] {
        padding: 10px 20px;
    }
    </style>
    """, unsafe_allow_html=True)

# Title
st.title("📊 Statistical Distribution Fitting Tool")
st.markdown("*Fit various statistical distributions to your data with automatic or manual parameter tuning*")

# Available distributions with their parameter names
DISTRIBUTIONS = {
    'Normal': (stats.norm, ['loc (mean)', 'scale (std)']),
    'Gamma': (stats.gamma, ['a (shape)', 'loc', 'scale']),
    'Weibull': (stats.weibull_min, ['c (shape)', 'loc', 'scale']),
    'Exponential': (stats.expon, ['loc', 'scale']),
    'Beta': (stats.beta, ['a', 'b', 'loc', 'scale']),
    'Log-Normal': (stats.lognorm, ['s (shape)', 'loc', 'scale']),
    'Chi-Square': (stats.chi2, ['df', 'loc', 'scale']),
    'Uniform': (stats.uniform, ['loc', 'scale']),
    'Rayleigh': (stats.rayleigh, ['loc', 'scale']),
    'Pareto': (stats.pareto, ['b (shape)', 'loc', 'scale']),
    'Cauchy': (stats.cauchy, ['loc', 'scale']),
    'Laplace': (stats.laplace, ['loc', 'scale'])
}

# Initialize session state
if 'data' not in st.session_state:
    st.session_state.data = None
if 'fitted_params' not in st.session_state:
    st.session_state.fitted_params = None

# Sidebar for data input
st.sidebar.header("📥 Data Input")

data_input_method = st.sidebar.radio("Choose input method:", ["Manual Entry", "CSV Upload"])

if data_input_method == "Manual Entry":
    st.sidebar.markdown("**Enter data (comma or space-separated):**")
    data_text = st.sidebar.text_area("Data values:", height=150, 
                                     placeholder="e.g., 1.2, 3.4, 5.6, 7.8\nor one value per line")
    
    if st.sidebar.button("Load Data", type="primary"):
        try:
            # Parse the data
            data_text = data_text.replace(',', ' ').replace('\n', ' ')
            data = np.array([float(x) for x in data_text.split() if x.strip()])
            
            if len(data) > 0:
                st.session_state.data = data
                st.sidebar.success(f"✅ Loaded {len(data)} data points")
            else:
                st.sidebar.error("No valid data entered")
        except:
            st.sidebar.error("Invalid data format. Please enter numeric values.")

else:  # CSV Upload
    uploaded_file = st.sidebar.file_uploader("Upload CSV file:", type=['csv'])
    
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            st.sidebar.markdown("**Select column:**")
            column = st.sidebar.selectbox("Data column:", df.columns)
            
            if st.sidebar.button("Load Data", type="primary"):
                data = df[column].dropna().values
                st.session_state.data = data
                st.sidebar.success(f"✅ Loaded {len(data)} data points from '{column}'")
        except Exception as e:
            st.sidebar.error(f"Error reading file: {e}")

# Sample data option
if st.sidebar.button("Load Sample Data (Gamma)"):
    st.session_state.data = stats.gamma.rvs(5, 1, 1, size=500, random_state=42)
    st.sidebar.success("✅ Loaded 500 sample data points")

# Main content area
if st.session_state.data is not None:
    data = st.session_state.data
    
    # Display data statistics
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Data Points", len(data))
    col2.metric("Mean", f"{np.mean(data):.3f}")
    col3.metric("Std Dev", f"{np.std(data):.3f}")
    col4.metric("Range", f"[{np.min(data):.2f}, {np.max(data):.2f}]")
    
    st.markdown("---")
    
    # Tabs for automatic and manual fitting
    tab1, tab2 = st.tabs(["🤖 Automatic Fitting", "🎛️ Manual Fitting"])
    
    with tab1:
        st.subheader("Automatic Distribution Fitting")
        
        col1, col2 = st.columns([1, 2])
        
        with col1:
            selected_dist = st.selectbox("Select distribution:", list(DISTRIBUTIONS.keys()))
            bins = st.slider("Number of bins:", 10, 100, 30)
            
            if st.button("Fit Distribution", type="primary"):
                dist_obj, param_names = DISTRIBUTIONS[selected_dist]
                
                # Fit the distribution
                try:
                    params = dist_obj.fit(data)
                    st.session_state.fitted_params = params
                    
                    # Display fitted parameters
                    st.success("✅ Distribution fitted successfully!")
                    st.markdown("**Fitted Parameters:**")
                    for i, (name, value) in enumerate(zip(param_names, params)):
                        st.write(f"- **{name}**: {value:.6f}")
                    
                    # Calculate goodness of fit metrics
                    dist = dist_obj(*params)
                    
                    # Create histogram for comparison
                    hist, bin_edges = np.histogram(data, bins=bins, density=True)
                    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
                    expected = dist.pdf(bin_centers)
                    
                    # Calculate errors
                    mse = np.mean((hist - expected) ** 2)
                    mae = np.mean(np.abs(hist - expected))
                    max_error = np.max(np.abs(hist - expected))
                    
                    # Kolmogorov-Smirnov test
                    ks_stat, ks_pvalue = stats.kstest(data, lambda x: dist.cdf(x))
                    
                    st.markdown("**Goodness of Fit:**")
                    st.write(f"- **Mean Squared Error**: {mse:.6f}")
                    st.write(f"- **Mean Absolute Error**: {mae:.6f}")
                    st.write(f"- **Maximum Error**: {max_error:.6f}")
                    st.write(f"- **KS Statistic**: {ks_stat:.6f}")
                    st.write(f"- **KS p-value**: {ks_pvalue:.6f}")
                    
                    if ks_pvalue > 0.05:
                        st.success("✅ Good fit (KS test p-value > 0.05)")
                    else:
                        st.warning("⚠️ Poor fit (KS test p-value < 0.05)")
                        
                except Exception as e:
                    st.error(f"Error fitting distribution: {e}")
        
        with col2:
            if st.session_state.fitted_params is not None:
                dist_obj, param_names = DISTRIBUTIONS[selected_dist]
                params = st.session_state.fitted_params
                dist = dist_obj(*params)
                
                # Create visualization
                fig, ax = plt.subplots(figsize=(10, 6))
                
                # Plot histogram
                ax.hist(data, bins=bins, density=True, alpha=0.6, color='skyblue', 
                       edgecolor='black', label='Data')
                
                # Plot fitted distribution
                x = np.linspace(np.min(data) - 0.5*np.std(data), 
                               np.max(data) + 0.5*np.std(data), 200)
                ax.plot(x, dist.pdf(x), 'r-', linewidth=2, label=f'Fitted {selected_dist}')
                
                ax.set_xlabel('Value', fontsize=12)
                ax.set_ylabel('Density', fontsize=12)
                ax.set_title(f'{selected_dist} Distribution Fit', fontsize=14, fontweight='bold')
                ax.legend(fontsize=10)
                ax.grid(True, alpha=0.3)
                
                st.pyplot(fig)
                plt.close()
    
    with tab2:
        st.subheader("Manual Distribution Fitting")
        
        col1, col2 = st.columns([1, 2])
        
        with col1:
            selected_dist_manual = st.selectbox("Select distribution:", 
                                                list(DISTRIBUTIONS.keys()), 
                                                key="manual_dist")
            bins_manual = st.slider("Number of bins:", 10, 100, 30, key="manual_bins")
            
            dist_obj, param_names = DISTRIBUTIONS[selected_dist_manual]
            
            st.markdown("**Adjust Parameters:**")
            
            # Create sliders for each parameter
            manual_params = []
            
            # Get reasonable ranges based on data
            data_min, data_max = np.min(data), np.max(data)
            data_mean, data_std = np.mean(data), np.std(data)
            data_range = data_max - data_min
            
            for i, param_name in enumerate(param_names):
                if 'loc' in param_name.lower():
                    # Location parameter
                    default_val = float(data_mean)
                    min_val = float(data_min - data_range)
                    max_val = float(data_max + data_range)
                    step = max(0.01, (max_val - min_val) / 100)
                    param = st.slider(param_name, min_val, max_val, default_val, 
                                    step=step, format="%.4f")
                elif 'scale' in param_name.lower():
                    # Scale parameter
                    default_val = max(0.01, float(data_std))
                    min_val = 0.01
                    max_val = max(0.1, float(data_range * 2))
                    step = max(0.001, (max_val - min_val) / 100)
                    param = st.slider(param_name, min_val, max_val, default_val, 
                                    step=step, format="%.4f")
                else:
                    # Shape parameters
                    default_val = 2.0
                    min_val = 0.1
                    max_val = 10.0
                    param = st.slider(param_name, min_val, max_val, default_val, 
                                    step=0.1, format="%.2f")
                
                manual_params.append(param)
        
        with col2:
            try:
                dist = dist_obj(*manual_params)
                
                # Create visualization
                fig, ax = plt.subplots(figsize=(10, 6))
                
                # Plot histogram
                ax.hist(data, bins=bins_manual, density=True, alpha=0.6, color='lightgreen', 
                       edgecolor='black', label='Data')
                
                # Plot manual distribution
                x = np.linspace(np.min(data) - 0.5*np.std(data), 
                               np.max(data) + 0.5*np.std(data), 200)
                ax.plot(x, dist.pdf(x), 'b-', linewidth=2, 
                       label=f'Manual {selected_dist_manual}')
                
                ax.set_xlabel('Value', fontsize=12)
                ax.set_ylabel('Density', fontsize=12)
                ax.set_title(f'Manual {selected_dist_manual} Distribution Fit', 
                           fontsize=14, fontweight='bold')
                ax.legend(fontsize=10)
                ax.grid(True, alpha=0.3)
                
                st.pyplot(fig)
                plt.close()
                
                # Calculate and display fit metrics
                hist, bin_edges = np.histogram(data, bins=bins_manual, density=True)
                bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
                expected = dist.pdf(bin_centers)
                
                mse = np.mean((hist - expected) ** 2)
                mae = np.mean(np.abs(hist - expected))
                max_error = np.max(np.abs(hist - expected))
                
                st.markdown("**Current Fit Quality:**")
                col_a, col_b, col_c = st.columns(3)
                col_a.metric("MSE", f"{mse:.6f}")
                col_b.metric("MAE", f"{mae:.6f}")
                col_c.metric("Max Error", f"{max_error:.6f}")
                
            except Exception as e:
                st.error(f"Error with current parameters: {e}")

else:
    # Welcome screen
    st.info("👈 Please load data using the sidebar to begin fitting distributions")
    
    st.markdown("""
    ### How to use this app:
    
    1. **Load your data** using one of the methods in the sidebar:
       - Enter data manually (comma or space-separated)
       - Upload a CSV file
       - Use sample data to try the app
    
    2. **Automatic Fitting** tab:
       - Select a distribution type
       - Click "Fit Distribution" to automatically find the best parameters
       - View fit quality metrics and visualization
    
    3. **Manual Fitting** tab:
       - Select a distribution type
       - Adjust parameters using sliders
       - See real-time updates of the fit
    
    ### Available Distributions:
    """)
    
    cols = st.columns(3)
    dist_list = list(DISTRIBUTIONS.keys())
    for i, dist_name in enumerate(dist_list):
        cols[i % 3].write(f"✓ {dist_name}")

st.markdown("---")
st.markdown("*Created with Streamlit • Statistical Distribution Fitting Tool*")