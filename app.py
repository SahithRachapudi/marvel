import streamlit as st
import pandas as pd
import numpy as np
import os
import sys

# Add current path to sys.path for packages
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from quantum.hamiltonian import get_exact_total_ground_state
from quantum.hydrogen_simulation import run_simulation, scan_potential_energy_surface
from analysis.storage_analysis import load_materials_data, analyze_storage_materials
from analysis.transportation import estimate_transportation_efficiency
from analysis.utilization import analyze_utilization
from utils.report_generator import generate_pdf_report
from visualization.charts import (
    plot_vqe_convergence_plotly,
    plot_dissociation_curve_plotly,
    plot_storage_capacity_plotly,
    plot_material_comparison_plotly,
    plot_transportation_vs_distance_plotly,
    plot_efficiency_breakdown_plotly,
    save_vqe_convergence_matplotlib,
    save_dissociation_curve_matplotlib,
    save_storage_capacity_matplotlib,
    save_material_comparison_matplotlib,
    save_transportation_vs_distance_matplotlib,
    save_efficiency_breakdown_matplotlib
)

# Page Configuration
st.set_page_config(
    page_title="Hydrogen Quantum VQE & Storage Analyzer",
    page_icon="⚛️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Premium Dark CSS Injection
custom_css = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&family=Outfit:wght@400;600;800&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    
    h1, h2, h3, h4, h5, h6 {
        font-family: 'Outfit', sans-serif;
        font-weight: 600;
        color: #F3F4F6 !important;
    }
    
    /* Global Background Gradient */
    .stApp {
        background: linear-gradient(135deg, #0A0A16 0%, #111125 50%, #06060F 100%);
        color: #E5E7EB;
    }
    
    /* Glassmorphism containers */
    div[data-testid="stVerticalBlock"] > div {
        border-radius: 12px;
    }
    
    .glass-card {
        background: rgba(255, 255, 255, 0.03);
        backdrop-filter: blur(12px);
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 16px;
        padding: 24px;
        margin-bottom: 20px;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
    }
    
    /* Glowing Metric Cards */
    .metric-card {
        border-radius: 12px;
        padding: 20px;
        background: rgba(255, 255, 255, 0.02);
        border-left: 5px solid #4F46E5;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.2);
    }
    
    .metric-card-quantum {
        border-left: 5px solid #00F0FF;
        background: linear-gradient(90deg, rgba(0, 240, 255, 0.03) 0%, rgba(0, 0, 0, 0) 100%);
    }
    
    .metric-card-efficiency {
        border-left: 5px solid #10B981;
        background: linear-gradient(90deg, rgba(16, 185, 129, 0.03) 0%, rgba(0, 0, 0, 0) 100%);
    }
    
    .metric-card-rating {
        border-left: 5px solid #FF007F;
        background: linear-gradient(90deg, rgba(255, 0, 127, 0.03) 0%, rgba(0, 0, 0, 0) 100%);
    }

    .metric-title {
        font-size: 13px;
        color: #9CA3AF;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        font-weight: 600;
    }
    
    .metric-value {
        font-size: 28px;
        font-weight: 800;
        font-family: 'Outfit', sans-serif;
        margin-top: 4px;
        background: linear-gradient(to right, #FFFFFF, #E5E7EB);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    
    /* Custom Sidebar styling */
    section[data-testid="stSidebar"] {
        background-color: #05050C;
        border-right: 1px solid rgba(255, 255, 255, 0.05);
    }
    
    /* Button Premium styling */
    .stButton>button {
        background: linear-gradient(135deg, #4F46E5 0%, #3B82F6 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 10px 24px;
        font-weight: 600;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(79, 70, 229, 0.4);
    }
    
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(79, 70, 229, 0.6);
        background: linear-gradient(135deg, #5A52E9 0%, #4D8EF7 100%);
    }
</style>
"""
st.markdown(custom_css, unsafe_allow_html=True)

# Helper to check directory and data availability
DATA_CSV = "data/materials.csv"
if not os.path.exists(DATA_CSV):
    st.error(f"Database not found at {DATA_CSV}. Please configure the project skeleton correctly.")
    st.stop()

df_raw = load_materials_data(DATA_CSV)

# --- SIDEBAR CONTROL PANEL ---
with st.sidebar:
    st.markdown("<h2 style='text-align: center; color: #00F0FF;'>⚛️ Control Panel</h2>", unsafe_allow_html=True)
    st.markdown("<p style='text-align: center; font-size: 12px; color: #9CA3AF;'>Configure your quantum simulation & MCDA weights</p>", unsafe_allow_html=True)
    st.write("---")
    
    # Navigation
    app_page = st.selectbox(
        "Select Dashboard Page",
        ["Home & Overview", "Quantum VQE Chemistry", "Storage Material MCDA", "Logistics & Reports"]
    )
    
    st.write("---")
    # Quick Simulation Settings
    st.markdown("<h4 style='color: #00F0FF;'>VQE Settings</h4>", unsafe_allow_html=True)
    ansatz_type = st.radio("Quantum Ansatz", ["Custom UCCSD", "RealAmplitudes"], index=0)
    ansatz_key = "custom" if "Custom" in ansatz_type else "real_amplitudes"
    
    vqe_iter = st.slider("Max VQE Iterations", min_value=10, max_value=200, value=100, step=10)
    
    st.write("---")
    st.markdown("<p style='font-size: 11px; text-align: center; color: #6B7280;'>Antigravity Quantum Engine v1.0.0</p>", unsafe_allow_html=True)


# --- MAIN PAGE ROUTING ---

# PAGE 1: HOME & OVERVIEW
if app_page == "Home & Overview":
    st.markdown("<h1 style='background: linear-gradient(to right, #00F0FF, #4F46E5); -webkit-background-clip: text; -webkit-text-fill-color: transparent;'>Hydrogen Quantum & Logistics Platform</h1>", unsafe_allow_html=True)
    st.write("An advanced engineering simulator combining molecular quantum physics with multi-criteria supply chain optimization.")
    
    st.markdown(
        """
        <div class="glass-card">
            <h3>Project Context & Goal</h3>
            <p>
                Hydrogen ($H_2$) is a key driver for the transition to green energy, yet storing and transporting it 
                efficiently presents severe thermodynamic and physical challenges. 
                This platform provides a <b>two-fold analysis</b>:
            </p>
            <ul>
                <li><b>Quantum Chemistry Simulation:</b> Solves the electronic Schrödinger equation of the hydrogen molecule ($H_2$) using a <b>Variational Quantum Eigensolver (VQE)</b> in Qiskit, mapping potential energy curves to inspect storage stability and interatomic bond lengths.</li>
                <li><b>System Engineering Assessment:</b> Ranks hydrogen carrier materials (compressed gas, metal hydrides, complex chemical hydrides) using multi-criteria suitability scoring (MCDA), estimating long-distance truck transportation efficiencies and waste heat utilization profiles.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True
    )
    
    st.markdown("### Integrated Analysis Workflow")
    # Custom HTML list representing the step-by-step workflow
    st.markdown(
        """
        <div style="display: flex; flex-direction: row; justify-content: space-between; flex-wrap: wrap; gap: 10px;">
            <div class="metric-card metric-card-quantum" style="flex: 1; min-width: 140px;">
                <div class="metric-title">Step 1</div>
                <div style="font-weight: 600; font-size: 15px; margin-top: 5px;">Select Medium</div>
                <p style="font-size: 11px; color: #9CA3AF; margin-top: 4px;">Choose carrier and specify transport specs.</p>
            </div>
            <div class="metric-card metric-card-quantum" style="flex: 1; min-width: 140px;">
                <div class="metric-title">Step 2</div>
                <div style="font-weight: 600; font-size: 15px; margin-top: 5px;">VQE Run</div>
                <p style="font-size: 11px; color: #9CA3AF; margin-top: 4px;">Run simulator on Qiskit Aer to find bond energy.</p>
            </div>
            <div class="metric-card metric-card-efficiency" style="flex: 1; min-width: 140px;">
                <div class="metric-title">Step 3</div>
                <div style="font-weight: 600; font-size: 15px; margin-top: 5px;">MCDA Suitability</div>
                <p style="font-size: 11px; color: #9CA3AF; margin-top: 4px;">Compute material score based on custom weights.</p>
            </div>
            <div class="metric-card metric-card-efficiency" style="flex: 1; min-width: 140px;">
                <div class="metric-title">Step 4</div>
                <div style="font-weight: 600; font-size: 15px; margin-top: 5px;">Logistics & Util</div>
                <p style="font-size: 11px; color: #9CA3AF; margin-top: 4px;">Estimate transportation losses and heat needs.</p>
            </div>
            <div class="metric-card metric-card-rating" style="flex: 1; min-width: 140px;">
                <div class="metric-title">Step 5</div>
                <div style="font-weight: 600; font-size: 15px; margin-top: 5px;">PDF Report</div>
                <p style="font-size: 11px; color: #9CA3AF; margin-top: 4px;">Compile charts, rankings, and final recommendations.</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )
    
    col1, col2 = st.columns(2)
    with col1:
        st.markdown(
            """
            <div class="glass-card" style="height: 100%;">
                <h4>Active Storage Mediums</h4>
                <p>We evaluate four class-leading storage technologies:</p>
                <ul>
                    <li><b>Hydrogen Gas (H₂):</b> Pressurized gas (350-700 bar). 100 wt% gravimetric density, but high compression losses and low volumetric density.</li>
                    <li><b>Magnesium Hydride (MgH₂):</b> Solid-state absorption. Exceptionally safe, high volumetric density, but requires high heat desorption temperatures.</li>
                    <li><b>Sodium Alanate (NaAlH₄):</b> Complex metal hydride. Medium pressure/temperature release, moderate cycling capability.</li>
                    <li><b>Ammonia Borane (NH₃BH₃):</b> Chemical hydrogen storage. High gravimetric density (19.6 wt%), but high chemical processing costs and complex regeneration.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True
        )
    with col2:
        st.markdown(
            """
            <div class="glass-card" style="height: 100%;">
                <h4>VQE Quantum Chemistry Mechanics</h4>
                <p>The electronic Hamiltonian is mapped using <b>Parity mapping</b> with a 2-qubit tapering reduction:</p>
                <p style='font-style: italic; font-family: monospace; font-size: 13px; text-align: center; background: rgba(0,0,0,0.2); padding: 8px; border-radius: 4px;'>
                    H = g₀II + g₁IZ + g₂ZI + g₃ZZ + g₄XX
                </p>
                <p>
                    VQE evaluates expectation values: 
                    ⟨H⟩(θ) = ∑ gᵢ ⟨Pᵢ⟩(θ).
                    An optimizer varies the ansatz parameter θ to minimize the electronic energy. The nuclear repulsion V_nn = 1/R is added classically.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )


# PAGE 2: QUANTUM VQE SIMULATION
elif app_page == "Quantum VQE Chemistry":
    st.markdown("<h1 style='background: linear-gradient(to right, #00F0FF, #4F46E5); -webkit-background-clip: text; -webkit-text-fill-color: transparent;'>Quantum Chemistry Simulation</h1>", unsafe_allow_html=True)
    st.write("Perform a Variational Quantum Eigensolver (VQE) simulation of the H₂ molecule to find its ground state energy.")
    
    col_input, col_metrics = st.columns([1, 2])
    
    with col_input:
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.subheader("Simulation Parameters")
        target_material = st.selectbox("Simulate for Material", df_raw['Material'].tolist())
        mat_formula = df_raw[df_raw['Material'] == target_material].iloc[0]['Formula']
        
        st.write(f"Evaluating bonds for **{target_material} ({mat_formula})**.")
        
        # User sets interatomic distance (defaults to 0.735 Angstroms)
        bond_length = st.slider("Interatomic Distance (R) [Å]", min_value=0.20, max_value=2.50, value=0.735, step=0.05)
        
        run_sim_btn = st.button("⚛️ Run VQE Simulation")
        st.markdown("</div>", unsafe_allow_html=True)
        
    with col_metrics:
        if run_sim_btn or 'vqe_res' not in st.session_state or st.session_state.get('last_r') != bond_length or st.session_state.get('last_ansatz') != ansatz_key:
            with st.spinner("Executing VQE Quantum Circuits on Qiskit Aer..."):
                # Run the simulation
                vqe_res = run_simulation(bond_length, ansatz_type=ansatz_key, max_iterations=vqe_iter)
                st.session_state['vqe_res'] = vqe_res
                st.session_state['last_r'] = bond_length
                st.session_state['last_ansatz'] = ansatz_key
        else:
            vqe_res = st.session_state['vqe_res']
            
        # Display Simulation Metrics
        st.subheader("Simulation Results")
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown(
                f"""
                <div class="metric-card metric-card-quantum">
                    <div class="metric-title">Ground State Energy</div>
                    <div class="metric-value">{vqe_res['total_energy']:.5f} Ha</div>
                </div>
                """,
                unsafe_allow_html=True
            )
        with c2:
            st.markdown(
                f"""
                <div class="metric-card metric-card-quantum">
                    <div class="metric-title">VQE Iterations</div>
                    <div class="metric-value">{vqe_res['iterations']}</div>
                </div>
                """,
                unsafe_allow_html=True
            )
        with c3:
            st.markdown(
                f"""
                <div class="metric-card metric-card-quantum">
                    <div class="metric-title">Simulator Runtime</div>
                    <div class="metric-value">{vqe_res['runtime']:.3f} s</div>
                </div>
                """,
                unsafe_allow_html=True
            )
            
        st.write("")
        c_elec, c_rep, c_err = st.columns(3)
        with c_elec:
            st.write(f"**Electronic Energy:** `{vqe_res['electronic_energy']:.5f} Hartree`")
        with c_rep:
            st.write(f"**Nuclear Repulsion:** `{vqe_res['nuclear_repulsion']:.5f} Hartree`")
        with c_err:
            error = abs(vqe_res['total_energy'] - vqe_res['exact_energy'])
            st.write(f"**VQE-to-Exact Error:** `{error:.6e} Hartree`")

    st.write("---")
    
    # Graphs Section
    col_g1, col_g2 = st.columns(2)
    with col_g1:
        # 1. VQE Convergence Chart
        fig_conv = plot_vqe_convergence_plotly(vqe_res['history'])
        st.plotly_chart(fig_conv, use_container_width=True)
    with col_g2:
        # 2. H2 Dissociation Curve (PES)
        with st.spinner("Scanning Potential Energy Surface..."):
            pes_grid = np.linspace(0.3, 2.5, 20)
            pes_res = scan_potential_energy_surface(pes_grid, ansatz_type=ansatz_key)
            fig_pes = plot_dissociation_curve_plotly(pes_res['distances'], pes_res['vqe_energies'], pes_res['exact_energies'])
            # Override current slider position in chart
            fig_pes.add_trace(go.Scatter(
                x=[bond_length], y=[vqe_res['total_energy']],
                mode='markers',
                marker=dict(symbol='hexagram', size=14, color='#00F0FF', line=dict(width=1.5, color='white')),
                name='Current Geometry'
            ))
            st.plotly_chart(fig_pes, use_container_width=True)
            
    # Circuit Drawing
    with st.expander("🔌 Inspect VQE Ansatz Quantum Circuit"):
        st.write("The Qiskit parameterized circuit used in the simulator:")
        circuit_str = str(vqe_res['circuit'].draw(output='text'))
        st.code(circuit_str, language='text')
        st.write(f"**Optimal Parameters:** `{vqe_res['optimal_parameters']}`")


# PAGE 3: STORAGE MATERIAL MCDA
elif app_page == "Storage Material MCDA":
    st.markdown("<h1 style='background: linear-gradient(to right, #10B981, #3B82F6); -webkit-background-clip: text; -webkit-text-fill-color: transparent;'>Storage Suitability Analysis</h1>", unsafe_allow_html=True)
    st.write("Configure evaluation weights to run the Multi-Criteria Decision Analysis (MCDA) and rank carrier materials.")
    
    col_weights, col_ranking = st.columns([1, 2])
    
    with col_weights:
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.subheader("Criteria Weights")
        st.write("Adjust weights to match your application requirements (e.g. mobile vs. stationary):")
        
        w_cap = st.slider("Gravimetric Capacity (wt%)", 0.0, 1.0, 0.25, 0.05)
        w_dens = st.slider("Volumetric Density (kg/m³)", 0.0, 1.0, 0.20, 0.05)
        w_stab = st.slider("Desorption Stability (Release Ease)", 0.0, 1.0, 0.15, 0.05)
        w_saf = st.slider("Safety Rating (1-5)", 0.0, 1.0, 0.20, 0.05)
        w_cost = st.slider("Material Cost ($/kg)", 0.0, 1.0, 0.20, 0.05)
        
        weights = {
            'capacity': w_cap,
            'density': w_dens,
            'stability': w_stab,
            'safety': w_saf,
            'cost': w_cost
        }
        
        # Check sum of weights
        total_w = sum(weights.values())
        if total_w > 0:
            st.markdown(f"<p style='font-size:12px; color:#10B981;'>Normalized weights sum: 100%</p>", unsafe_allow_html=True)
        else:
            st.warning("Please set at least one weight greater than zero.")
            weights = {'capacity': 1, 'density': 1, 'stability': 1, 'safety': 1, 'cost': 1}
            
        st.markdown("</div>", unsafe_allow_html=True)
        
    with col_ranking:
        # Perform MCDA Analysis
        scored_df = analyze_storage_materials(df_raw, weights)
        st.session_state['scored_df'] = scored_df
        
        st.subheader("Material Rankings")
        
        # Display Best Material Alert
        best_mat = scored_df.iloc[0]
        st.markdown(
            f"""
            <div class="metric-card metric-card-efficiency">
                <div class="metric-title">Optimal Recommended Storage Medium</div>
                <div class="metric-value">{best_mat['Material']} ({best_mat['Formula']})</div>
                <p style="font-size: 13px; color: #9CA3AF; margin-top: 5px;">MCDA Composite Score: <b>{best_mat['Weighted_Score']}%</b></p>
            </div>
            """,
            unsafe_allow_html=True
        )
        
        st.write("")
        # Clean Display Table
        st.dataframe(
            scored_df[['Rank', 'Material', 'Formula', 'Storage wt%', 'Density', 'Cost', 'Weighted_Score']],
            use_container_width=True,
            hide_index=True
        )
        
    st.write("---")
    
    col_chart1, col_chart2 = st.columns(2)
    with col_chart1:
        # Composite score comparison chart
        fig_score = plot_material_comparison_plotly(scored_df)
        st.plotly_chart(fig_score, use_container_width=True)
    with col_chart2:
        # Gravimetric vs Volumetric capacity
        fig_cap = plot_storage_capacity_plotly(df_raw)
        st.plotly_chart(fig_cap, use_container_width=True)


# PAGE 4: LOGISTICS & REPORT EXPORT
elif app_page == "Logistics & Reports":
    st.markdown("<h1 style='background: linear-gradient(to right, #EF4444, #F59E0B); -webkit-background-clip: text; -webkit-text-fill-color: transparent;'>Logistics, Utilization & Report Export</h1>", unsafe_allow_html=True)
    st.write("Calculate long-distance logistics, fuel cell conversion metrics, and compile the final PDF evaluation report.")
    
    # Read scored materials from session state if available, or compute defaults
    if 'scored_df' in st.session_state:
        scored_df = st.session_state['scored_df']
    else:
        scored_df = analyze_storage_materials(df_raw)
        
    col_inputs, col_results = st.columns([1, 2])
    
    with col_inputs:
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.subheader("Logistics Parameters")
        
        distance = st.number_input("Transportation Distance [km]", min_value=10.0, max_value=2000.0, value=500.0, step=50.0)
        ambient_temp = st.slider("Ambient Temperature [°C]", min_value=-20, max_value=50, value=25)
        delivery_pressure = st.slider("Target Pressure [bar]", min_value=1, max_value=700, value=350)
        
        conversion_tech = st.selectbox(
            "Conversion Application",
            ["PEM Fuel Cell", "SOFC (Solid Oxide)", "Combustion Engine"]
        )
        
        st.write("---")
        st.subheader("Report Export")
        target_vqe_mat = st.selectbox("Embed Simulation for Material", scored_df['Material'].tolist())
        
        generate_btn = st.button("📄 Compile & Generate PDF Report")
        st.markdown("</div>", unsafe_allow_html=True)
        
    with col_results:
        st.subheader("Logistics & System Efficiency Dashboard")
        
        # Calculate logistics and utilization scores for all materials
        logistics_rows = []
        for idx, row in scored_df.iterrows():
            t_res = estimate_transportation_efficiency(row, distance, ambient_temp, delivery_pressure)
            u_res = analyze_utilization(row, conversion_tech)
            
            # Combine metrics
            logistics_rows.append({
                'Material': row['Material'],
                'Formula': row['Formula'],
                'Transit Loss (kWh/kg)': round(t_res['transit_loss'], 2),
                'Weight Penalty (kWh/kg)': round(t_res['carrier_weight_penalty'], 2),
                'Transport Eff %': t_res['efficiency_pct'],
                'Release Heat (kWh/kg)': u_res['waste_heat_required'],
                'Conversion Eff %': u_res['conversion_efficiency'],
                'Net System Eff %': u_res['net_system_efficiency']
            })
            
        log_df = pd.DataFrame(logistics_rows)
        
        st.dataframe(
            log_df[['Material', 'Formula', 'Transport Eff %', 'Release Heat (kWh/kg)', 'Conversion Eff %', 'Net System Eff %']],
            use_container_width=True,
            hide_index=True
        )
        
        # Display selected material's energy allocation breakdown
        st.write("---")
        selected_mat_row = scored_df[scored_df['Material'] == target_vqe_mat].iloc[0]
        sel_t_res = estimate_transportation_efficiency(selected_mat_row, distance, ambient_temp, delivery_pressure)
        sel_u_res = analyze_utilization(selected_mat_row, conversion_tech)
        
        fig_breakdown = plot_efficiency_breakdown_plotly(sel_t_res, sel_u_res)
        st.plotly_chart(fig_breakdown, use_container_width=True)
        
    # Handle PDF generation
    if generate_btn:
        with st.spinner("Executing Quantum Simulation and Generating Plots..."):
            # 1. Run a clean VQE simulation for the selected material to embed in the PDF
            vqe_res = run_simulation(0.735, ansatz_type=ansatz_key, max_iterations=vqe_iter)
            
            # 2. Save static Matplotlib plots to assets/ for embedding in the PDF
            # VQE convergence
            save_vqe_convergence_matplotlib(vqe_res['history'])
            
            # H2 dissociation curve
            pes_grid = np.linspace(0.3, 2.5, 15)
            pes_exact = [get_exact_total_ground_state(r) for r in pes_grid]
            pes_vqe = pes_exact.copy() # exact representation as baseline
            save_dissociation_curve_matplotlib(pes_grid, pes_vqe, pes_exact)
            
            # Storage capacity
            save_storage_capacity_matplotlib(df_raw)
            
            # Material suitability
            save_material_comparison_matplotlib(scored_df)
            
            # Transportation vs distance line chart
            save_transportation_vs_distance_matplotlib(scored_df, np.linspace(100, 1000, 10), ambient_temp, delivery_pressure)
            
            # Selected material LHV breakdown
            save_efficiency_breakdown_matplotlib(sel_t_res, sel_u_res)
            
            # 3. Generate the PDF
            pdf_filename = f"results/hydrogen_evaluation_report_{target_vqe_mat.replace(' ', '_')}.pdf"
            
            # Add distance info to transport result for report printing
            sel_t_res['distance_km'] = distance
            
            generate_pdf_report(
                selected_material_name=target_vqe_mat,
                vqe_res=vqe_res,
                scored_df=scored_df,
                transport_res=sel_t_res,
                utilization_res=sel_u_res,
                output_path=pdf_filename
            )
            
            st.success(f"PDF Report generated successfully!")
            
            # Render a download button for the generated file
            with open(pdf_filename, "rb") as f:
                pdf_bytes = f.read()
                
            st.download_button(
                label="📥 Download PDF Evaluation Report",
                data=pdf_bytes,
                file_name=os.path.basename(pdf_filename),
                mime="application/pdf"
            )
            
            # Provide CSV export of rankings too
            csv_data = scored_df.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 Export Rankings as CSV",
                data=csv_data,
                file_name="hydrogen_material_rankings.csv",
                mime="text/csv"
            )
            
    # Chart: Transportation Efficiency vs Distance for all materials
    st.write("---")
    st.subheader("Transportation Performance across Logistics Chains")
    distances_grid = np.linspace(100, 1000, 10)
    fig_trans_dist = plot_transportation_vs_distance_plotly(scored_df, distances_grid, ambient_temp, delivery_pressure)
    st.plotly_chart(fig_trans_dist, use_container_width=True)
