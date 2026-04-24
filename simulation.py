import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
from scipy.integrate import solve_ivp

# Try to import python-control for LQR; fall back to scipy if needed
try:
    import control
    HAS_CONTROL = True
except ImportError:
    from scipy.linalg import solve_continuous_are
    HAS_CONTROL = False

# ============================================================
# PARAMETERS
# ============================================================
ms = 250.0    # Sprung mass (kg) - chassis
mu = 50.0     # Unsprung mass (kg) - wheel
ks = 16000.0  # Suspension spring stiffness (N/m)
cs = 1000.0   # Suspension damper coefficient (N·s/m)
kt = 160000.0 # Tire stiffness (N/m)

# ============================================================
# STATE-SPACE MATRICES
# ============================================================
# State: x = [ys, ys_dot, yu, yu_dot]
# ẋ = Ax + Bu + E*yr

A = np.array([
    [0,       1,         0,            0       ],
    [-ks/ms, -cs/ms,     ks/ms,        cs/ms   ],
    [0,       0,         0,            1       ],
    [ks/mu,   cs/mu,    -(ks+kt)/mu,  -cs/mu   ]
])

B = np.array([[0], [1/ms], [0], [-1/mu]])   # Actuator input
E = np.array([[0], [0], [0], [kt/mu]])       # Road disturbance

# Output matrices for different performance metrics
C_chassis_disp = np.array([[1, 0, 0, 0]])
C_chassis_accel = np.array([[-ks/ms, -cs/ms, ks/ms, cs/ms]])
C_susp_deflect = np.array([[1, 0, -1, 0]])    # ys - yu
C_tire_deflect = np.array([[0, 0, 1, 0]])      # yu

# ============================================================
# OPEN-LOOP ANALYSIS
# ============================================================
print("=" * 50)
print("OPEN-LOOP (PASSIVE) SYSTEM ANALYSIS")
print("=" * 50)

eigenvalues = np.linalg.eig(A)[0]
print("\nOpen-loop eigenvalues (poles):")
for i, ev in enumerate(eigenvalues):
    wn = np.abs(ev)
    zeta = -np.real(ev) / wn if wn > 0 else 0
    print(f"  p{i+1} = {ev:.4f}  |  ωn = {wn:.2f} rad/s  |  ζ = {zeta:.4f}")

# ============================================================
# LQR CONTROLLER DESIGN
# ============================================================
# Q: state weighting, R: control effort weighting
Q = np.diag([1e6, 0, 1e4, 0])
R = np.array([[1e-3]])

if HAS_CONTROL:
    K, S, CL_poles = control.lqr(A, B, Q, R)
    K = np.array(K)
else:
    from scipy.linalg import solve_continuous_are
    P = solve_continuous_are(A, B, Q, R)
    K = np.linalg.inv(R) @ B.T @ P
    CL_poles = np.linalg.eig(A - B @ K)[0]

print("\n" + "=" * 50)
print("LQR CONTROLLER DESIGN")
print("=" * 50)
print(f"\nGain matrix K = {K}")
print("\nClosed-loop eigenvalues (poles):")
for i, ev in enumerate(CL_poles):
    wn = np.abs(ev)
    zeta = -np.real(ev) / wn if wn > 0 else 0
    print(f"  p{i+1} = {ev:.4f}  |  ωn = {wn:.2f} rad/s  |  ζ = {zeta:.4f}")

# ============================================================
# SIMULATION
# ============================================================
t_span = (0, 5)
t_eval = np.linspace(0, 5, 5000)

def road_profile(t):
    """Smooth half-sine bump"""
    if 0.5 <= t <= 0.8:
        return 0.1 * np.sin(np.pi * (t - 0.5) / 0.3)
    return 0.0

def passive_dynamics(t, x):
    yr = road_profile(t)
    dxdt = A @ x + E.flatten() * yr
    return dxdt

def active_dynamics(t, x):
    yr = road_profile(t)
    u = -K @ x.reshape(-1, 1)
    dxdt = (A @ x.reshape(-1, 1) + B * u + E * yr).flatten()
    return dxdt

x0 = np.zeros(4)

sol_passive = solve_ivp(passive_dynamics, t_span, x0, t_eval=t_eval,
                        method='RK45', max_step=0.001)
sol_active = solve_ivp(active_dynamics, t_span, x0, t_eval=t_eval,
                       method='RK45', max_step=0.001)

# Road profile for plotting
yr_plot = np.array([road_profile(ti) for ti in t_eval])

# Extract outputs
ys_pass = sol_passive.y[0]
ys_act = sol_active.y[0]

# Chassis acceleration
ys_accel_pass = C_chassis_accel @ sol_passive.y
ys_accel_act = C_chassis_accel @ sol_active.y

# Suspension deflection (ys - yu)
susp_pass = sol_passive.y[0] - sol_passive.y[2]
susp_act = sol_active.y[0] - sol_active.y[2]

# Tire deflection (yu - yr)
tire_pass = sol_passive.y[2] - yr_plot
tire_act = sol_active.y[2] - yr_plot

# Control force
u_active = np.array([-K @ sol_active.y[:, i] for i in range(len(t_eval))]).flatten()

# ============================================================
# PLOTTING
# ============================================================
fig, axes = plt.subplots(3, 2, figsize=(14, 12))
fig.suptitle('Quarter-Car Suspension: Passive vs. Active (LQR)',
             fontsize=14, fontweight='bold')

# Chassis displacement
axes[0, 0].plot(t_eval, ys_pass * 100, 'b-', label='Passive', linewidth=1.5)
axes[0, 0].plot(t_eval, ys_act * 100, 'r--', label='Active (LQR)', linewidth=1.5)
axes[0, 0].plot(t_eval, yr_plot * 100, 'k:', label='Road Input', linewidth=1)
axes[0, 0].set_ylabel('Displacement (cm)')
axes[0, 0].set_title('Chassis Displacement')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# Chassis acceleration
axes[0, 1].plot(t_eval, ys_accel_pass.flatten(), 'b-', label='Passive', linewidth=1.5)
axes[0, 1].plot(t_eval, ys_accel_act.flatten(), 'r--', label='Active (LQR)', linewidth=1.5)
axes[0, 1].set_ylabel('Acceleration (m/s²)')
axes[0, 1].set_title('Chassis Acceleration (Comfort)')
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3)

# Suspension deflection
axes[1, 0].plot(t_eval, susp_pass * 100, 'b-', label='Passive', linewidth=1.5)
axes[1, 0].plot(t_eval, susp_act * 100, 'r--', label='Active (LQR)', linewidth=1.5)
axes[1, 0].set_ylabel('Deflection (cm)')
axes[1, 0].set_title('Suspension Deflection')
axes[1, 0].legend()
axes[1, 0].grid(True, alpha=0.3)

# Tire deflection
axes[1, 1].plot(t_eval, tire_pass * 100, 'b-', label='Passive', linewidth=1.5)
axes[1, 1].plot(t_eval, tire_act * 100, 'r--', label='Active (LQR)', linewidth=1.5)
axes[1, 1].set_ylabel('Deflection (cm)')
axes[1, 1].set_title('Tire Deflection (Road Holding)')
axes[1, 1].legend()
axes[1, 1].grid(True, alpha=0.3)

# Control force
axes[2, 0].plot(t_eval, u_active, 'r-', linewidth=1.5)
axes[2, 0].set_ylabel('Force (N)')
axes[2, 0].set_xlabel('Time (s)')
axes[2, 0].set_title('Active Actuator Force')
axes[2, 0].grid(True, alpha=0.3)

# Pole-zero plot
axes[2, 1].scatter(np.real(eigenvalues), np.imag(eigenvalues),
                   marker='x', s=100, c='blue', linewidths=2, label='Open-loop')
axes[2, 1].scatter(np.real(CL_poles), np.imag(CL_poles),
                   marker='x', s=100, c='red', linewidths=2, label='Closed-loop')
axes[2, 1].axvline(x=0, color='k', linewidth=0.5)
axes[2, 1].axhline(y=0, color='k', linewidth=0.5)
axes[2, 1].set_xlabel('Real')
axes[2, 1].set_ylabel('Imaginary')
axes[2, 1].set_title('Pole Locations (s-plane)')
axes[2, 1].legend()
axes[2, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('suspension_results.png', dpi=150, bbox_inches='tight')
plt.show()

# ============================================================
# PERFORMANCE METRICS TABLE
# ============================================================
def compute_metrics(y, t, label):
    peak = np.max(np.abs(y))
    # Settling time (2% of peak)
    threshold = 0.02 * peak
    settled = np.where(np.abs(y) > threshold)[0]
    t_settle = t[settled[-1]] if len(settled) > 0 else 0
    return peak, t_settle

peak_p, ts_p = compute_metrics(ys_pass, t_eval, "Passive")
peak_a, ts_a = compute_metrics(ys_act, t_eval, "Active")

print("\n" + "=" * 50)
print("PERFORMANCE COMPARISON")
print("=" * 50)
print(f"{'Metric':<30} {'Passive':>12} {'Active (LQR)':>12} {'Improvement':>12}")
print("-" * 66)
print(f"{'Peak chassis disp (cm)':<30} {peak_p*100:>12.3f} {peak_a*100:>12.3f} "
      f"{(1 - peak_a/peak_p)*100:>11.1f}%")
print(f"{'Settling time (s)':<30} {ts_p:>12.3f} {ts_a:>12.3f} "
      f"{(1 - ts_a/ts_p)*100:>11.1f}%")
print(f"{'Peak chassis accel (m/s²)':<30} "
      f"{np.max(np.abs(ys_accel_pass)):>12.3f} "
      f"{np.max(np.abs(ys_accel_act)):>12.3f} "
      f"{(1 - np.max(np.abs(ys_accel_act))/np.max(np.abs(ys_accel_pass)))*100:>11.1f}%")
print(f"{'Peak actuator force (N)':<30} {'N/A':>12} {np.max(np.abs(u_active)):>12.1f}")

# ============================================================
# Q/R SENSITIVITY STUDY (Fig 2)
# ============================================================
tunings = [
    ("Conservative", np.diag([1e5, 0, 1e3, 0]),   np.array([[1e-2]])),
    ("Moderate",     np.diag([1e6, 0, 1e4, 0]),   np.array([[1e-3]])),
    ("Aggressive",   np.diag([1e7, 0, 1e5, 0]),   np.array([[1e-4]])),
]

plt.figure(figsize=(10, 5))
plt.plot(t_eval, ys_pass * 100, 'b-', linewidth=2, label='Passive')

for name, Qi, Ri in tunings:
    if HAS_CONTROL:
        Ki, _, _ = control.lqr(A, B, Qi, Ri)
        Ki = np.array(Ki)
    else:
        Pi = solve_continuous_are(A, B, Qi, Ri)
        Ki = np.linalg.inv(Ri) @ B.T @ Pi

    def active_dyn_i(t, x, Ki=Ki):
        yr = road_profile(t)
        u = -Ki @ x.reshape(-1, 1)
        return (A @ x.reshape(-1, 1) + B * u + E * yr).flatten()

    sol_i = solve_ivp(active_dyn_i, t_span, x0, t_eval=t_eval,
                      method='RK45', max_step=0.001)
    plt.plot(t_eval, sol_i.y[0] * 100, '--', linewidth=1.5, label=f'Active ({name})')

plt.xlabel('Time (s)')
plt.ylabel('Chassis Displacement (cm)')
plt.title('Effect of LQR Tuning on Ride Comfort')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('lqr_tuning.png', dpi=150)
plt.show()

# ============================================================
# FREQUENCY RESPONSE / BODE PLOT (Fig 3)
# ============================================================
import warnings
warnings.filterwarnings("ignore", category=UserWarning)

A_cl = A - B @ K

if HAS_CONTROL:
    sys_pass = control.StateSpace(A, E, C_chassis_disp, np.zeros((1, 1)))
    sys_act = control.StateSpace(A_cl, E, C_chassis_disp, np.zeros((1, 1)))
    
    w = np.logspace(-1, 2, 1000)
    mag_p, phase_p, w_p = control.frequency_response(sys_pass, w)
    mag_a, phase_a, w_a = control.frequency_response(sys_act, w)
    
    plt.figure(figsize=(10, 5))
    plt.semilogx(w_p, 20 * np.log10(np.abs(mag_p)), 'b-', linewidth=2, label='Passive')
    plt.semilogx(w_a, 20 * np.log10(np.abs(mag_a)), 'r--', linewidth=2, label='Active (LQR)')
else:
    # Fallback to scipy with warning suppressed
    sys_passive = signal.StateSpace(A, E, C_chassis_disp, np.zeros((1, 1)))
    sys_active = signal.StateSpace(A_cl, E, C_chassis_disp, np.zeros((1, 1)))
    w = np.logspace(-1, 2, 1000)
    w_p, mag_p, _ = signal.bode(signal.lti(sys_passive.A, sys_passive.B,
                                            sys_passive.C, sys_passive.D), w)
    w_a, mag_a, _ = signal.bode(signal.lti(sys_active.A, sys_active.B,
                                            sys_active.C, sys_active.D), w)
    plt.figure(figsize=(10, 5))
    plt.semilogx(w_p, mag_p, 'b-', linewidth=2, label='Passive')
    plt.semilogx(w_a, mag_a, 'r--', linewidth=2, label='Active (LQR)')

plt.xlabel('Frequency (rad/s)')
plt.ylabel('Magnitude (dB)')
plt.title('Frequency Response: Road Input → Chassis Displacement')
plt.legend()
plt.grid(True, which='both', alpha=0.3)
plt.tight_layout()
plt.savefig('bode_comparison.png', dpi=150)
plt.show()
