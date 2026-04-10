import numpy as np

import matplotlib.pyplot as plt

# Parameters
grid_size = 200
dt = 0.001  # time step
dx = 1.0    # spatial step
alpha = 1.0 # thermal diffusivity
T_final = 10.0  # final time
steps = int(T_final / dt)

# Initialize grid
u = np.zeros((grid_size, grid_size))

# Create hot halo in the middle
center = grid_size // 2
radius = 20
y, x = np.ogrid[:grid_size, :grid_size]
halo_mask = (x - center)**2 + (y - center)**2 <= radius**2

u[halo_mask] = 100.0

# Store initial state
u_initial = u.copy()

# Finite difference solver (explicit method)
r = alpha * dt / (dx**2)

for step in range(steps):
    u_new = u.copy()
    u_new[1:-1, 1:-1] = (u[1:-1, 1:-1] + 
                         r * (u[:-2, 1:-1] + u[2:, 1:-1] + 
                              u[1:-1, :-2] + u[1:-1, 2:] - 
                              4 * u[1:-1, 1:-1]))
    u = u_new

# Plot initial and final states
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

im1 = ax1.imshow(u_initial, cmap='hot', origin='lower')
ax1.set_xlabel('x')
ax1.set_ylabel('y')

im2 = ax2.imshow(u, cmap='hot', origin='lower')
ax2.set_xlabel('x')
ax2.set_ylabel('y')
plt.colorbar(im2, ax=ax2)

plt.tight_layout()
plt.savefig('heat_transfer_2d.png', dpi=300, bbox_inches='tight')
