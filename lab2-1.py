import numpy as np
import matplotlib.pyplot as plt
import time

# RASTRIGIN FUNCTION
def rastrigin(x):
    d = len(x)
    return 10 * d + np.sum(x**2 - 10 * np.cos(2 * np.pi * x))

# PSO PARAMETERS
DIM = 20
N_PARTICLES = 40
ITERATIONS = 500

W = 0.7
C1 = 1.5
C2 = 1.5

LB = -5.12
UB = 5.12
V_MAX = 0.2 * (UB - LB)

np.random.seed(42)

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

end_time = time.time()


print("Best solution found:")
print("x* =", gbest_pos)
print("f(x*) =", gbest_val)
print("Time (s):", round(end_time - start_time, 3))

# =============================
# CONVERGENCE PLOT
# =============================
plt.figure(figsize=(8, 4))
plt.plot(history)
plt.yscale("log")
plt.xlabel("Iteration")
plt.ylabel("Best-so-far f(x)")
plt.title("PSO convergence on Rastrigin function")
plt.grid(True)
plt.show()
