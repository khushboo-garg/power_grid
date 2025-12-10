#! /usr/bin/python3 -i

# Power Grid Optimization and Risk Analysis
# Tasks 1-9: Linear Programming with Uncertain Demand and Capacity

import io
import sys
import numpy as np
import matplotlib.pyplot as plt

from scipy.optimize import linprog
from collections import namedtuple

# git clone https://github.com/hpgavin/multivarious
from multivarious.multivarious.opt import sqp 
from multivarious.multivarious.opt import LP_analysis 
from multivarious.multivarious.rvs import lognormal #to generate random demands for task 8-9
from multivarious.multivarious.rvs import beta #to generate random line capacities for task 8-9
from multivarious.multivarious.rvs import plot_CDF_ci 

#Configuration: Toggle between tasks   
N = 1     # for tasks 1 - 7
N = 100   # for tasks 8 and 9

# ========================================================================
# TASKS 1-4: PROBLEM FORMULATION
# ========================================================================

print("="*70)
print("POWER GRID OPTIMIZATION: TASKS 1-4 - Problem Formulation")
print("="*70)

# --------------------------
# Power Grid data 
# --------------------------

G_A = 60.0   # Generator A capacity (smaller, less efficient)
G_B = 225.0  # Generator B capacity (larger, more efficient)

c_A = 20.0   # Generator A cost per MW
c_B = 12.0   # Generator B cost per MW

var_pairs = [
    ('A', 1), ('A', 2), ('A', 11), ('A', 12),
    ('B', 5), ('B', 6), ('B', 7), ('B', 8),
    (1, 2), (1, 3), (1, 12), (2, 3), (3, 4),
    (4, 5), (4, 6), (5, 6), (6, 7), (7, 8),
    (7, 9), (8, 9), (9, 10), (10, 11), (10, 12), (11, 12)
]
n = len(var_pairs)   # 24
m = 14               # 2 generator + 12 demand constraints

# Demand at 12 Nodes: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12
D = np.array([30., 20., 5., 7., 35., 25., 25., 20., 5., 6., 25., 30.])

T_val = 48.0  # Uniform capacity for all transmission lines

print(f"\nGenerator Capacities:")
print(f"  Generator A: {G_A} MW at ${c_A}/MW")
print(f"  Generator B: {G_B} MW at ${c_B}/MW")

print(f"\nTotal Demand: {np.sum(D):.1f} MW across 12 nodes")

print(f"Total Generation Capacity: {G_A + G_B:.1f} MW")
print(f"\nTransmission:")
print(f"  Line Capacity: {T_val} MW (uniform for all lines)")

# ========================================================================
# TASK 2: BUILD CONSTRAINT MATRIX A (14×24)
# ========================================================================

print("\n" + "="*70)
print("TASK 2: Building Constraint Matrix A (14×24)")
print("="*70)

A = np.zeros((m, n), dtype=float)

# Row 1: Generator A capacity constraint
A[0, :] = [1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]

# Row 2: Generator B capacity constraint
A[1, :] = [0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]

# Rows 3-14: Demand constraints (nodes 1-12)
A[2, :] = [-1, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
A[3, :] = [0, -1, 0, 0, 0, 0, 0, 0, -1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
A[4, :] = [0, 0, 0, 0, 0, 0, 0, 0, 0, -1, 0, -1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
A[5, :] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0]
A[6, :] = [0, 0, 0, 0, -1, 0, 0, 0, 0, 0, 0, 0, 0, -1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0]
A[7, :] = [0, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0, 0, 0, 0, -1, -1, 1, 0, 0, 0, 0, 0, 0, 0]
A[8, :] = [0, 0, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, 1, 1, 0, 0, 0, 0, 0]
A[9, :] = [0, 0, 0, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, 0, 1, 0, 0, 0, 0]
A[10, :] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, -1, 1, 0, 0, 0]
A[11, :] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, 1, 1, 0]
A[12, :] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, 0, 1]
A[13, :] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, -1]

print(f"Matrix A constructed: shape = {A.shape}")
print(f"Matrix A:\n{A}")

# ========================================================================
# TASKS 2-3: BUILD CONSTRAINT VECTOR b AND COST VECTOR c
# ========================================================================

print("\n" + "="*70)
print("TASKS 2-3: Building Vectors b and c")
print("="*70)

# --------------------------
# TASK 2: Constraint Vector b (14×1)
# --------------------------
print("\n--- TASK 2: Constraint Vector b ---")

b = np.zeros(m, dtype=float)

# Generator capacities (positive)
b[0] = G_A
b[1] = G_B

# Demand constraints (negative - because we multiplied by -1)
b[2:14] = -D  # More compact way

print(f"Vector b shape: {b.shape}")
print(f"\nFull vector b:\n{b}")

# --------------------------
# TASK 3: Cost Vector c (24×1)
# --------------------------
print("\n--- TASK 3: Cost Vector c ---")

c = np.zeros(n, dtype=float)

# Generation costs
c[0:4] = c_A  # Generator A flows
c[4:8] = c_B  # Generator B flows
# Positions 8-23 remain zero (inter-node flows)

print(f"Cost vector c shape: {c.shape}")
print(f"Generator A costs: c[0:4] = {c[0:4]}")
print(f"Generator B costs: c[4:8] = {c[4:8]}")
print(f"Inter-node costs:  c[8:] = {c[8:]} ... (all zeros)")
print(f"\nFull vector c:\n{c}")

print(f"\nObjective: minimize f(x) = c^T * x")
print(f"         = ${c_A}*(Gen A flows) + ${c_B}*(Gen B flows)")

print("\n" + "="*70)

# ========================================================================
# TASK 4: BUILD BOUNDS VECTORS x_lb AND x_ub
# ========================================================================

print("\n" + "="*70)
print("TASK 4: Building Bounds Vectors x_lb and x_ub (24×1 each)")
print("="*70)

# --------------------------
# Lower bounds x_lb
# --------------------------
print("\n--- Lower Bounds (x_lb) ---")

x_lb = np.zeros(n, dtype=float)

# Positions 0-7: Flows FROM generators (cannot be negative)
# Generators output power, never receive it
x_lb[0:8] = 0.0

# Positions 8-23: Inter-node flows (can be negative = backward flow)
# Power can flow either direction between demand nodes
x_lb[8:24] = -T_val

print(f"Lower bounds x_lb shape: {x_lb.shape}")
print(f"\nGenerator flows (positions 0-7):")
print(f"  x_lb[0:8] = {x_lb[0:8]}")
print(f"  Meaning: Power can only LEAVE generators (≥ 0)")

print(f"\nInter-node flows (positions 8-23):")
print(f"  x_lb[8:24] = {x_lb[8:24]}")
print(f"  Meaning: Power can flow backward (down to -{T_val} MW)")

# --------------------------
# Upper bounds x_ub
# --------------------------
print("\n--- Upper Bounds (x_ub) ---")

x_ub = T_val * np.ones(n, dtype=float)

print(f"Upper bounds x_ub shape: {x_ub.shape}")
print(f"\nAll flows (positions 0-23):")
print(f"  x_ub = {T_val} MW (uniform for all lines)")
print(f"  Meaning: No line can carry more than {T_val} MW")

print(f"\nFull lower bound x_lb:\n{x_lb}")
print(f"\nFull upper bound x_ub:\n{x_ub}")

# ========================================================================
# TASKS 6-7: SOLVE THE LINEAR PROGRAM WITH THREE METHODS
# ========================================================================

print("\n" + "="*70)
print("TASKS 6-7: SOLVING THE LINEAR PROGRAM")
print("="*70)

# ========================================================================
# METHODS 1 & 2: DUAL-SIMPLEX and INTERIOR-POINT
# ========================================================================

bounds_list = [(x_lb[i], x_ub[i]) for i in range(n)] #putting bounds is tuples format
methods = ['highs-ds', 'highs-ipm']

# Store results for both methods
results = {}

for i, method in enumerate(methods):
    print(f"\n{'='*70}")
    print(f"RUNNING METHOD {i+1}: {method.upper()}")
    print(f"{'='*70}")
    
    # Run optimization
    results[i] = linprog(
        c=c,
        A_ub=A,
        b_ub=b,
        bounds=bounds_list,
        method=method
    )
    
    res = results[i]  # Current result for easier reference
    
    # Check if optimization succeeded
    if res.success:
        print("\nOPTIMIZATION SUCCESSFUL!")
        
        # Extract optimal solution
        x_opt = res.x      # Optimal decision variables (24×1 array)
        f_opt = res.fun    # Optimal cost (scalar)
        
        print(f"\nResults:")
        print(f"  Optimal cost: f* = ${f_opt:.2f}")
        print(f"  Optimal solution x* has {len(x_opt)} variables")
        
        # Constraint verification
        g = A.dot(x_opt) - b  # If x is optimal, then A*x - b should be ≤ 0
        
        print(f"\n--- Constraint Verification ---")
        print(f"  Maximum value: {np.max(g):.6e}")
        print(f"  Minimum value: {np.min(g):.6e}")
        print(f"  SciPy linprog g_opt (A*x - b):", g)
        
        # Calculate total generation
        gen_A_total = np.sum(x_opt[0:4])   # Sum of P_A,1 + P_A,2 + P_A,11 + P_A,12
        gen_B_total = np.sum(x_opt[4:8])   # Sum of P_B,5 + P_B,6 + P_B,7 + P_B,8
        total_generation = gen_A_total + gen_B_total
        
        # Total demand
        total_demand = np.sum(D)  # Sum of all 12 demands
        
        # Shortfall (should be ~0 for valid solution)
        shortfall = total_demand - total_generation
        
        print(f"\n--- Power Balance Check ---")
        print(f"  Total demand:      {total_demand:.2f} MW")
        print(f"  Total generation:  {total_generation:.2f} MW")
        print(f"  Shortfall:         {shortfall:.2f} MW")
        
        if abs(shortfall) < 0.01:  # Less than 0.01 MW difference
            print(f"\nDemand fully satisfied!")
        else:
            print(f"\nWARNING: Demand not met!")
        
    else:
        print("\nXXX OPTIMIZATION FAILED! XXX")
        print(f"Reason: {res.message}")

# Access results after the loop
res_dual_simplex = results[0]  # highs-ds result
res_ip = results[1]  # highs-ipm result

# ========================================================================
# METHOD 3: SQP (SEQUENTIAL QUADRATIC PROGRAMMING)
# ========================================================================

print(f"\n{'='*70}")
print(f"METHOD 3: SQP (Sequential Quadratic Programming)")
print(f"{'='*70}")

# Package constants using namedtuple
Constant = namedtuple('Constant', ['A', 'b', 'c'])
# constants = Constant(A=A, b=b, c=c)
C = Constant( A , b , c )


print("\nPackaged problem data:")
# print(f"  constants.A: {constants.A.shape}")
# print(f"  constants.b: {constants.b.shape}")
# print(f"  constants.c: {constants.c.shape}")

# Initial guess: midpoint of bounds
x_init = (x_lb + x_ub) / 2.0

# SQP options: [msglev, tolX, tolF, tolG, MaxEvals]
options = [1, 1e-3, 1e-3, 1e-3, 100]

print("\nRunning SQP solver...")

# Solve
x_opt_sqp, f_opt_sqp, g_opt_sqp, cvg_hst, _, _ = sqp(
        LP_analysis,    # Function: evaluates f(x) and g(x)
        x_init,         # Starting point
        x_lb,           # Lower bounds
        x_ub,           # Upper bounds
        options,        # Solver settings
        C       # Problem data (A, b, c)
    )

print(f"\nSQP optimization completed!")

# Extract results
print(f"\n--- SQP Results ---")
print(f"\nOptimal cost: f* = ${f_opt_sqp:.2f}")

# Constraint verification
constraint_violations = np.sum(g_opt_sqp > 1e-6)

print(f"\nConstraint check:")
print(f"  Maximum A*x - b: {np.max(g_opt_sqp):.6e}")
print(f"  Violations: {constraint_violations}")

if constraint_violations == 0:
    print(f"All constraints satisfied")

# Power balance
gen_A_sqp = np.sum(x_opt_sqp[0:4])
gen_B_sqp = np.sum(x_opt_sqp[4:8])
total_gen_sqp = gen_A_sqp + gen_B_sqp
total_dem = np.sum(D)
shortfall_sqp = total_dem - total_gen_sqp

print(f"\nPower balance:")
print(f"  Total demand:     {total_dem:.2f} MW")
print(f"  Total generation: {total_gen_sqp:.2f} MW")
print(f"  Shortfall:        {shortfall_sqp:.2f} MW")

if abs(shortfall_sqp) < 0.01:
    print(f"  Demand satisfied")

# Generation breakdown
print(f"\nOptimal dispatch:")
print(f"  Generator A: {gen_A_sqp:.2f} MW at ${c_A}/MW = ${gen_A_sqp*c_A:.2f}")
print(f"  Generator B: {gen_B_sqp:.2f} MW at ${c_B}/MW = ${gen_B_sqp*c_B:.2f}")
print(f"  Total cost:  ${f_opt_sqp:.2f}")

print(f"\n{'='*70}")

# ========================================================================
# COMPARISON OF ALL THREE METHODS
# ========================================================================

print(f"\n{'='*70}")
print("TASK 7: COMPARISON OF ALL THREE METHODS")
print(f"{'='*70}")

# Extract results
res_ds = results[0]  # Dual-simplex
res_ip = results[1]  # Interior-point

# Summary table
print(f"\n{'Method':<20} {'Cost ($)':<15} {'Gen A (MW)':<15} {'Gen B (MW)':<15}")
print("-"*65)

gen_A_ds = np.sum(res_ds.x[0:4])
gen_B_ds = np.sum(res_ds.x[4:8])
print(f"{'Dual-Simplex':<20} {res_ds.fun:<15.2f} {gen_A_ds:<15.2f} {gen_B_ds:<15.2f}")

gen_A_ip = np.sum(res_ip.x[0:4])
gen_B_ip = np.sum(res_ip.x[4:8])
print(f"{'Interior-Point':<20} {res_ip.fun:<15.2f} {gen_A_ip:<15.2f} {gen_B_ip:<15.2f}")

print(f"{'SQP':<20} {f_opt_sqp:<15.2f} {gen_A_sqp:<15.2f} {gen_B_sqp:<15.2f}")
print("-"*65)

# ========================================================================
# TASKS 8-9: MONTE CARLO RISK ANALYSIS
# ========================================================================

print(f"\n{'='*70}")
print("TASKS 8-9: MONTE CARLO RISK ANALYSIS (USING SQP)")
print(f"{'='*70}")

# Monte Carlo parameters
N = 100  # Number of random samples

# ========================================================================
# SETUP RANDOM VARIABLE PARAMETERS
# ========================================================================

# --------------------------
# Demand parameters
# --------------------------
nd = len(D)                      # Number of demand nodes = 12
medD = D                         # Median demand
covD = 0.20 * np.ones(nd)        # Coefficient of variation = 20%

print(f"\nDemand parameters:")
print(f"  Nodes: {nd}")
print(f"  Median: {medD}")
print(f"  COV: {covD[0]:.0%}")

# --------------------------
# Capacity parameters
# --------------------------
aT = 30.0 * np.ones(n)   # Lower transmission capacity, MW
bT = 65.0 * np.ones(n)   # Upper transmission capacity, MW
qT = 4.0 * np.ones(n)    # Lower exponent of Beta distribution
pT = 2.0 * np.ones(n)    # Upper exponent of Beta distribution

print(f"\nCapacity parameters:")
print(f"  Range: [{aT[0]}, {bT[0]}] MW")
print(f"  Beta shape: q={qT[0]}, p={pT[0]}")

# ========================================================================
# LOOP OVER TASKS 8 AND 9
# ========================================================================

# Define correlation matrices for each task
tasks = {
    8: {
        'name': 'Uncorrelated',
        'RD': np.eye(nd),                                    # Demand: uncorrelated
        'RT': np.eye(n),                                     # Capacity: uncorrelated
        'description': 'Random, independent variations'
    },
    9: {
        'name': 'Correlated',
        'RD': 0.8 * np.ones((nd, nd)) + 0.2 * np.eye(nd),   # Demand: ρ=0.8
        'RT': 0.7 * np.ones((n, n)) + 0.3 * np.eye(n),      # Capacity: ρ=0.7
        'description': 'Dependent variations (ρ_D=0.8) + (ρ_T=0.7)'
    }
}

# Storage for results from both tasks
results_mc_sqp = {}

for task_num in [8, 9]:
    
    print(f"\n{'='*70}")
    print(f"TASK {task_num}: {tasks[task_num]['name']} - SQP Method")
    print(f"{'='*70}")
    
    print(f"\nScenario: {tasks[task_num]['description']}")
    
    # Get correlation matrices for this task
    RD = tasks[task_num]['RD']
    RT = tasks[task_num]['RT']
    
    print(f"\nCorrelation settings:")
    if task_num == 8:
        print(f"  Demand:   Uncorrelated (R = I)")
        print(f"  Capacity: Uncorrelated (R = I)")
    else:
        print(f"  Demand:   ρ = 0.8 (off-diagonal)")
        print(f"  Capacity: ρ = 0.7 (off-diagonal)")
    
    # --------------------------
    # Generate random samples
    # --------------------------
    print(f"\nGenerating random samples...")
    
    Drand = lognormal.rnd(medD, covD, N, RD)
    Trand = beta.rnd(aT, bT, qT, pT, N, RT)
    
    # Set first scenario to deterministic case
    Drand[:, 0] = D
    
    print(f"  Demand samples:   {Drand.shape}")
    print(f"  Capacity samples: {Trand.shape}")
    
    # Storage for this task
    shortfall = np.nan * np.ones(N)
    cost = np.zeros(N)
    gen_A = np.zeros(N)
    gen_B = np.zeros(N)
    
    # SQP options
    options = [1, 1e-3, 1e-3, 1e-3, 100]  # [msglev, tolX, tolF, tolG, MaxEvals]
    
    print(f"\nSolving {N} optimization problems with SQP...")
        
    for ii in range(N):
        
        if (ii + 1) % 20 == 0 or ii == 0:
            print(f"  Scenario {ii+1}/{N}...")
        
        # Get scenario data
        D_scenario = Drand[:, ii]
        T_scenario = Trand[:, ii]
        
        # Build bounds
        v_lb = -T_scenario
        v_ub = T_scenario
        v_lb[0:8] = 0
        
        # Build constraint vector
        b_scenario = np.zeros(m)
        b_scenario[0] = G_A
        b_scenario[1] = G_B
        b_scenario[2:14] = -D_scenario
        
        # Package constants
        Constant = namedtuple('Constant', ['A', 'b', 'c'])
        constants = Constant(A, b_scenario, c)
        
        # Initial guess
        v_init = np.zeros(n)
        v_init = ( v_lb + v_ub ) / 2.0 
                
        #Suppressing SQP output to keep terminal clean
        old_stdout = sys.stdout
        sys.stdout = io.StringIO()
        
        # Solve with SQP
        v_opt, f_opt, g_opt, cvg_hst, _,_ = sqp(LP_analysis, v_init, v_lb, v_ub, options, constants)
    
        # Restore stdout
        sys.stdout = old_stdout
        
        #Check feasibility    
        net_gen = np.sum(v_opt[0:8])
    
        if net_gen > 1.0 and np.max(g_opt) <= 0.1:
            net_supply = net_gen
            net_demand = np.sum(D_scenario)
            shortfall[ii] = max(0, net_demand - net_supply)
            cost[ii] = f_opt
            gen_A[ii] = np.sum(v_opt[0:4])
            gen_B[ii] = np.sum(v_opt[4:8])
        else:
            shortfall[ii] = np.sum(D_scenario)
            cost[ii] = np.nan
    
    print(f"\nCompleted Task {task_num}: {N} scenarios solved")
    
    # --------------------------
    # Analyze results
    # --------------------------
    print(f"\n{'='*70}")
    print(f"TASK {task_num} RESULTS (SQP)")
    print(f"{'='*70}")
    
    # Shortfall statistics
    shortfall_prob = np.sum(shortfall > 0.001) / N * 100
    max_shortfall = np.max(shortfall)
    mean_shortfall = np.mean(shortfall)
    
    print(f"\nShortfall Analysis:")
    print(f"  Probability of shortfall: {shortfall_prob:.2f}%")
    print(f"  Maximum shortfall:        {max_shortfall:.2f} MW")
    print(f"  Mean shortfall:           {mean_shortfall:.2f} MW")
    
    # Cost statistics
    valid_costs = cost[~np.isnan(cost)]
    
    print(f"\nCost Analysis (feasible scenarios only):")
    print(f"  Feasible scenarios:  {len(valid_costs)}/{N}")
    
    if len(valid_costs) > 0:
        print(f"  Mean cost:           ${np.mean(valid_costs):.2f}")
        print(f"  Std deviation:       ${np.std(valid_costs):.2f}")
        print(f"  Min cost:            ${np.min(valid_costs):.2f}")
        print(f"  Max cost:            ${np.max(valid_costs):.2f}")
    else:
        print(f"  All scenarios infeasible!")
    
    # Generation statistics
    print(f"\nGeneration Analysis:")
    print(f"  Generator A: mean={np.mean(gen_A):.2f}, std={np.std(gen_A):.2f} MW")
    print(f"  Generator B: mean={np.mean(gen_B):.2f}, std={np.std(gen_B):.2f} MW")
    
    # Store results
    results_mc_sqp[task_num] = {
        'shortfall': shortfall,
        'shortfall_prob': shortfall_prob,
        'max_shortfall': max_shortfall,
        'mean_shortfall': mean_shortfall,
        'cost': cost,
        'valid_costs': valid_costs,
        'gen_A': gen_A,
        'gen_B': gen_B
    }
    
    # Plot CDF
    if N > 10:
        print(f"\nPlotting CDF...")
        plot_CDF_ci(shortfall, 90, 200+task_num, 
                   f'Shortfall (MW) - Task {task_num}: {tasks[task_num]["name"]} (SQP)', False)
    
    print(f"\n{'='*70}")

#Saving CDF Plots    
fig_nums = plt.get_fignums()
print(f"\nCreated {len(fig_nums)} CDF plots")

# Save them
for fig_num in fig_nums:
    filename = f'cdf_task_{fig_num-200}_sqp.png'
    plt.figure(fig_num)
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    print(f" Saved: {filename}")

# Display them (if environment supports GUI)
print(f"\nDisplaying plots...")
plt.show()

# ========================================================================
# ADDITIONAL ANALYSIS PLOTS (Questions c, d, e, f, g)
# ========================================================================

print(f"\n{'='*70}")
print("GENERATING ADDITIONAL ANALYSIS PLOTS")
print(f"{'='*70}")

# Generate fresh samples for plotting
Drand_task8 = lognormal.rnd(medD, covD, N, tasks[8]['RD'])
Trand_task8 = beta.rnd(aT, bT, qT, pT, N, tasks[8]['RT'])
Drand_task9 = lognormal.rnd(medD, covD, N, tasks[9]['RD'])
Trand_task9 = beta.rnd(aT, bT, qT, pT, N, tasks[9]['RT'])

for task_num in [8, 9]:
    print(f"\nTask {task_num} ({tasks[task_num]['name']}):")
    
    Drand = Drand_task8 if task_num == 8 else Drand_task9
    Trand = Trand_task8 if task_num == 8 else Trand_task9
    
    # (c) Node 1 demand CDF
    plt.figure(310 + task_num)
    plot_CDF_ci(Drand[0, :], 90, 0, '', False)
    plt.xlabel('Node 1 Demand (MW)')
    plt.title(f'Node 1 Demand - Task {task_num}')
    plt.axvline(medD[0], color='r', linestyle='--', label=f'Specified Median = {medD[0]} MW')
    plt.legend()
    plt.savefig(f'demand_cdf_node1_task{task_num}.png', dpi=150, bbox_inches='tight')
    print(f"   demand_cdf_node1_task{task_num}.png")
    
    # (d) Line 10 capacity CDF
    plt.figure(320 + task_num)
    plot_CDF_ci(Trand[9, :], 90, 0, '', False)
    plt.xlabel('Line 10 Capacity (MW)')
    plt.title(f'Line 10 Capacity - Task {task_num}')
    plt.axvline(aT[9], color='r', linestyle='--', label=f'Min = {aT[9]} MW')
    plt.axvline(bT[9], color='r', linestyle='--', label=f'Max = {bT[9]} MW')
    plt.legend()
    plt.savefig(f'capacity_cdf_line10_task{task_num}.png', dpi=150, bbox_inches='tight')
    print(f"   capacity_cdf_line10_task{task_num}.png")
    
    # (e) Demand scatter: Node 1 vs Node 5
    corr_d = np.corrcoef(Drand[0, :], Drand[4, :])[0, 1]
    plt.figure(330 + task_num)
    plt.scatter(Drand[0, :], Drand[4, :], alpha=0.6)
    plt.xlabel('Node 1 Demand (MW)')
    plt.ylabel('Node 5 Demand (MW)')
    plt.title(f'Demand Correlation - Task {task_num}: ρ = {corr_d:.3f}')
    plt.grid(True, alpha=0.3)
    plt.savefig(f'scatter_demand_task{task_num}.png', dpi=150, bbox_inches='tight')
    print(f"   scatter_demand_task{task_num}.png (ρ = {corr_d:.3f})")
    
    # (f) Capacity scatter: Line 9 vs Line 16
    corr_t = np.corrcoef(Trand[8, :], Trand[15, :])[0, 1]
    plt.figure(340 + task_num)
    plt.scatter(Trand[8, :], Trand[15, :], alpha=0.6)
    plt.xlabel('Line 9 Capacity (MW)')
    plt.ylabel('Line 16 Capacity (MW)')
    plt.title(f'Capacity Correlation - Task {task_num}: ρ = {corr_t:.3f}')
    plt.grid(True, alpha=0.3)
    plt.savefig(f'scatter_capacity_task{task_num}.png', dpi=150, bbox_inches='tight')
    print(f"   scatter_capacity_task{task_num}.png (ρ = {corr_t:.3f})")
    
    # (g) Distribution comparison
    net_demand = np.sum(Drand, axis=0)
    net_gen = results_mc_sqp[task_num]['gen_A'] + results_mc_sqp[task_num]['gen_B']
    shortfall = results_mc_sqp[task_num]['shortfall']
    
    # Three separate figures
    plot_CDF_ci(net_demand, 90, 360 + task_num, f'Net Demand (MW) - Task {task_num} (Most Normal)', False)
    plt.savefig(f'net_demand_task{task_num}.png', dpi=150, bbox_inches='tight')
    print(f"    ✓ net_demand_task{task_num}.png")
    
    plot_CDF_ci(net_gen, 90, 370 + task_num, f'Net Generation (MW) - Task {task_num} (Moderately Normal)', False)
    plt.savefig(f'net_generation_task{task_num}.png', dpi=150, bbox_inches='tight')
    print(f"    ✓ net_generation_task{task_num}.png")
    
    plot_CDF_ci(shortfall, 90, 380 + task_num, f'Shortfall (MW) - Task {task_num} (Least Normal)', False)
    plt.savefig(f'shortfall_task{task_num}.png', dpi=150, bbox_inches='tight')
    print(f"    ✓ shortfall_task{task_num}.png")

print(f"\nALL PLOTS COMPLETE!")
plt.show()

# ========================================================================
# COMPARISON: TASK 8 VS TASK 9
# ========================================================================

print(f"\n{'='*70}")
print("COMPARISON: Task 8 vs Task 9 (SQP Method)")
print(f"{'='*70}")

task8 = results_mc_sqp[8]
task9 = results_mc_sqp[9]

print(f"\n{'Metric':<30} {'Task 8':<20} {'Task 9':<20}")
print("-" * 70)

print(f"{'Shortfall Probability (%)':<20} {task8['shortfall_prob']:>18.2f} {task9['shortfall_prob']:>18.2f}")

print(f"{'Max Shortfall (MW)':<25} {task8['max_shortfall']:>18.2f} {task9['max_shortfall']:>18.2f}")

print(f"{'Mean Shortfall (MW)':<25} {task8['mean_shortfall']:>18.2f} {task9['mean_shortfall']:>18.2f}")

if len(task8['valid_costs']) > 0 and len(task9['valid_costs']) > 0:
    mean_cost_8 = np.mean(task8['valid_costs'])
    mean_cost_9 = np.mean(task9['valid_costs'])
    print(f"{'Mean Cost ($)':<25} {mean_cost_8:>18.2f} {mean_cost_9:>18.2f}")
    
    std_cost_8 = np.std(task8['valid_costs'])
    std_cost_9 = np.std(task9['valid_costs'])
    print(f"{'Cost Std Dev ($)':<25} {std_cost_8:>18.2f} {std_cost_9:>18.2f}")

print("-" * 70)

print(f"\n{'='*70}")
print(" ASSIGNMENT COMPLETE!")
print(f"{'='*70}")