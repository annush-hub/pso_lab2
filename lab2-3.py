import numpy as np
import matplotlib.pyplot as plt
import time

# RASTRIGIN FUNCTION
def rastrigin(x):
    d = len(x)
    return 10 * d + np.sum(x**2 - 10 * np.cos(2 * np.pi * x))


# PSO WITH DYNAMIC INERTIA
def run_pso_dynamic(seed, plot=False):
    np.random.seed(seed)

    DIM = 20
    N_PARTICLES = 40
    ITERATIONS = 500

    W_MAX = 0.9
    W_MIN = 0.4
    C1 = 1.5
    C2 = 1.5

    LB = -5.12
    UB = 5.12
    V_MAX = 0.2 * (UB - LB)

    positions = np.random.uniform(LB, UB, (N_PARTICLES, DIM))
    velocities = np.random.uniform(-V_MAX, V_MAX, (N_PARTICLES, DIM))

    pbest_pos = positions.copy()
    pbest_val = np.array([rastrigin(x) for x in positions])

    gbest_idx = np.argmin(pbest_val)
    gbest_pos = pbest_pos[gbest_idx].copy()
    gbest_val = pbest_val[gbest_idx]

    history = []

    start_time = time.time()

    for t in range(ITERATIONS):
        W = W_MAX - (W_MAX - W_MIN) * t / ITERATIONS

        for i in range(N_PARTICLES):
            r1, r2 = np.random.rand(DIM), np.random.rand(DIM)

            velocities[i] = (
                W * velocities[i]
                + C1 * r1 * (pbest_pos[i] - positions[i])
                + C2 * r2 * (gbest_pos - positions[i])
            )

            velocities[i] = np.clip(velocities[i], -V_MAX, V_MAX)
            positions[i] += velocities[i]
            positions[i] = np.clip(positions[i], LB, UB)

            value = rastrigin(positions[i])

            if value < pbest_val[i]:
                pbest_val[i] = value
                pbest_pos[i] = positions[i].copy()

        gbest_idx = np.argmin(pbest_val)
        if pbest_val[gbest_idx] < gbest_val:
            gbest_val = pbest_val[gbest_idx]
            gbest_pos = pbest_pos[gbest_idx].copy()

        history.append(gbest_val)

    elapsed_time = time.time() - start_time

    if plot:
        plt.figure(figsize=(8, 4))
        plt.plot(history)
        plt.yscale("log")
        plt.xlabel("Iteration")
        plt.ylabel("Best-so-far f(x)")
        plt.title("PSO convergence (dynamic ω)")
        plt.grid(True)
        plt.show()

    return gbest_val, elapsed_time, history


# PSO WITH STATIC INERTIA
def run_pso_static(seed, plot=False):
    np.random.seed(seed)

    DIM = 20
    N_PARTICLES = 40
    ITERATIONS = 500

    W = 0.7
    C1 = 1.5
    C2 = 1.5

    LB = -5.12
    UB = 5.12
    V_MAX = 0.5 * (UB - LB)

    positions = np.random.uniform(LB, UB, (N_PARTICLES, DIM))
    velocities = np.random.uniform(-V_MAX, V_MAX, (N_PARTICLES, DIM))

    pbest_pos = positions.copy()
    pbest_val = np.array([rastrigin(x) for x in positions])

    gbest_idx = np.argmin(pbest_val)
    gbest_pos = pbest_pos[gbest_idx].copy()
    gbest_val = pbest_val[gbest_idx]

    history = []

    for t in range(ITERATIONS):
        for i in range(N_PARTICLES):
            r1, r2 = np.random.rand(DIM), np.random.rand(DIM)

            velocities[i] = (
                W * velocities[i]
                + C1 * r1 * (pbest_pos[i] - positions[i])
                + C2 * r2 * (gbest_pos - positions[i])
            )

            velocities[i] = np.clip(velocities[i], -V_MAX, V_MAX)
            positions[i] += velocities[i]
            positions[i] = np.clip(positions[i], LB, UB)

            value = rastrigin(positions[i])

            if value < pbest_val[i]:
                pbest_val[i] = value
                pbest_pos[i] = positions[i].copy()

        gbest_idx = np.argmin(pbest_val)
        if pbest_val[gbest_idx] < gbest_val:
            gbest_val = pbest_val[gbest_idx]
            gbest_pos = pbest_pos[gbest_idx].copy()

        history.append(gbest_val)

    if plot:
        plt.figure(figsize=(8, 4))
        plt.plot(history)
        plt.yscale("log")
        plt.xlabel("Iteration")
        plt.ylabel("Best-so-far f(x)")
        plt.title("PSO convergence (static ω)")
        plt.grid(True)
        plt.show()

    return history


seeds = range(1, 11)

best_vals = []
times = []

for seed in seeds:
    best, t, _ = run_pso_dynamic(seed)
    best_vals.append(best)
    times.append(t)

best_vals = np.array(best_vals)
times = np.array(times)

print("Dynamic ω:")
print("Best values:", best_vals)
print(f"Mean ± std (f): {best_vals.mean():.4f} ± {best_vals.std():.4f}")
print(f"Mean ± std (time): {times.mean():.4f} ± {times.std():.4f}")


_, _, history_dyn = run_pso_dynamic(seed=1)
history_static = run_pso_static(seed=1)

plt.figure(figsize=(8, 4))
plt.plot(history_static, label="Static ω = 0.7")
plt.plot(history_dyn, label="Dynamic ω(t)")
plt.yscale("log")
plt.xlabel("Iteration")
plt.ylabel("Best-so-far f(x)")
plt.title("PSO convergence: static vs dynamic inertia")
plt.legend()
plt.grid(True)
plt.show()
