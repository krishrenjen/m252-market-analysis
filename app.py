import streamlit as st
import numpy as np
import matplotlib.pyplot as plt

def get_derivatives(model_type, state, params):
    a = params['a']
    b = params['b']
    mc = params['mc']
    speed = params['speed']
    
    if model_type == "Perfect Competition":
        # dQ/dt = alpha(a - bQ - MC) 
        Q = state[0]
        dQdt = speed * (a - b * Q - mc)
        return np.array([dQdt])
        
    elif model_type == "Monopoly":
        # dQ/dt = beta(a - 2bQ - MC) 
        Q = state[0]
        dQdt = speed * (a - 2 * b * Q - mc)
        return np.array([dQdt])
        
    elif model_type == "Cournot Oligopoly":
        # dq1/dt = gamma(a - 2bq1 - bq2 - MC) 
        # dq2/dt = gamma(a - 2bq2 - bq1 - MC) 
        q1, q2 = state[0], state[1]
        dq1dt = speed * (a - 2 * b * q1 - b * q2 - mc)
        dq2dt = speed * (a - 2 * b * q2 - b * q1 - mc)
        return np.array([dq1dt, dq2dt])
        
    elif model_type == "Cartels":
        # dq1/dt = delta(a - 2b(q1 + q2) - MC)
        # dq2/dt = delta(a - 2b(q1 + q2) - MC) 
        q1, q2 = state[0], state[1]
        shared_term = a - 2 * b * (q1 + q2) - mc
        dq1dt = speed * shared_term
        dq2dt = speed * shared_term
        return np.array([dq1dt, dq2dt])
    
    return np.zeros(len(state))

# Numerical integration (RK4)
def solve_system(model_type, params, t_max, dt, init_val):
    n_steps = int(t_max / dt)
    n_vars = len(init_val)
    t = np.linspace(0, t_max, n_steps)
    x = np.zeros((n_steps, n_vars))
    x[0] = init_val
    
    for i in range(0, n_steps - 1):
        k1 = dt * get_derivatives(model_type, x[i], params)
        k2 = dt * get_derivatives(model_type, x[i] + k1/2, params)
        k3 = dt * get_derivatives(model_type, x[i] + k2/2, params)
        k4 = dt * get_derivatives(model_type, x[i] + k3, params)
        
        # Ensure output doesn't go negative
        x[i+1] = np.maximum(0, x[i] + (k1 + 2*k2 + 2*k3 + k4) / 6)
        
    return t, x

# Create LaTeX to show diff eq system
def generate_latex(model_type):
    if model_type == "Perfect Competition":
        return r"\frac{dQ}{dt} = \alpha(a - bQ - MC)"
    elif model_type == "Monopoly":
        return r"\frac{dQ}{dt} = \beta(a - 2bQ - MC)" 
    elif model_type == "Cournot Oligopoly":
        return r"\begin{cases} \frac{dq_1}{dt} = \gamma(a - 2bq_1 - bq_2 - MC) \\ \frac{dq_2}{dt} = \gamma(a - 2bq_2 - bq_1 - MC) \end{cases}" 
    elif model_type == "Cartels":
        return r"\begin{cases} \frac{dq_1}{dt} = \delta(a - 2b(q_1 + q_2) - MC) \\ \frac{dq_2}{dt} = \delta(a - 2b(q_1 + q_2) - MC) \end{cases}" 
    return ""

# Streamlit Interface
st.set_page_config(page_title="Market Structure Simulation", layout="wide")
st.title("Market Dynamics")

with st.sidebar:
    st.header("1. Market Structure")
    model_choice = st.selectbox("Select Model", 
                                ["Perfect Competition", "Monopoly", "Cournot Oligopoly", "Cartels"])
    
    st.header("2. Economic Parameters")
    a = st.slider("Demand Intercept (a)", 10.0, 100.0, 50.0, help="Maximum willingness to pay")
    b = st.slider("Price Sensitivity (b)", 0.1, 5.0, 1.0, help="Slope of inverse demand")
    mc = st.slider("Marginal Cost (MC)", 1.0, 40.0, 10.0, help="Constant marginal cost")
    speed = st.slider("Adjustment Speed (α/β/γ/δ)", 0.01, 1.0, 0.1)

    st.header("3. Initial Conditions")
    if model_choice in ["Perfect Competition", "Monopoly"]:
        q0 = st.number_input("Initial Total Output (Q0)", value=1.0)
        init_val = np.array([q0])
    else:
        q1_0 = st.number_input("Initial Output Firm 1 (q1)", value=1.0)
        q2_0 = st.number_input("Initial Output Firm 2 (q2)", value=1.0)
        init_val = np.array([q1_0, q2_0])

    st.header("4. Simulation Settings")
    t_limit = st.number_input("Simulation Duration", value=50)
    dt_set = 0.01

# Run Simulation
params = {'a': a, 'b': b, 'mc': mc, 'speed': speed}
t_series, data = solve_system(model_choice, params, t_limit, dt_set, init_val)

# UI Layout
st.subheader("Governing Equations")
st.latex(generate_latex(model_choice))

col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("Market Output over Time")
    fig_ts, ax_ts = plt.subplots(figsize=(10, 5))
    if data.shape[1] == 1:
        ax_ts.plot(t_series, data[:, 0], label="Total Output (Q)", lw=2, color='blue')
    else:
        ax_ts.plot(t_series, data[:, 0], label="Firm 1 Output (q1)", lw=2)
        ax_ts.plot(t_series, data[:, 1], label="Firm 2 Output (q2)", lw=2)
        ax_ts.plot(t_series, data[:, 0] + data[:, 1], label="Total Industry (Q)", lw=2, linestyle='--')
    
    ax_ts.set_ylabel("Quantity (Q)")
    ax_ts.set_xlabel("Time (t)")
    ax_ts.grid(True, alpha=0.3)
    ax_ts.legend()
    st.pyplot(fig_ts)

with col2:
    if data.shape[1] == 2:
        st.subheader("Phase Portrait")
        fig_ph, ax_ph = plt.subplots()
        ax_ph.plot(data[:, 0], data[:, 1], color='purple', alpha=0.8, lw=2)
        
        # Vector Field
        max_q = np.max(data) * 1.2
        u, v = np.meshgrid(np.linspace(0, max_q, 15), np.linspace(0, max_q, 15))
        u_d = np.zeros(u.shape)
        v_d = np.zeros(v.shape)
        for i in range(15):
            for j in range(15):
                derivs = get_derivatives(model_choice, np.array([u[i,j], v[i,j]]), params)
                u_d[i,j], v_d[i,j] = derivs[0], derivs[1]
        
        ax_ph.quiver(u, v, u_d, v_d, color='gray', alpha=0.3)
        ax_ph.set_xlabel("Firm 1 ($q_1$)")
        ax_ph.set_ylabel("Firm 2 ($q_2$)")
        st.pyplot(fig_ph)
    else:
        st.info("Phase portraits are generated for multi-firm models.")

st.divider()
st.subheader("Stats")
p_final = a - b * (np.sum(data[-1])) # P = a - bQ 
st.write(f"**Equilibrium Price:** {p_final:.2f}")
st.write(f"**Total Industry Output:** {np.sum(data[-1]):.2f}")

if model_choice == "Cartels":
    st.warning("Note: Cartels are often unstable because firms are incentivized to 'cheat' by producing more than the agreed quota.")