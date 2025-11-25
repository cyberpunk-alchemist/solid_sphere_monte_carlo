import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# Create a figure
fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')

# Generate data for the sphere
u = np.linspace(0, 2 * np.pi, 15)
v = np.linspace(0, np.pi, 15)
x = np.outer(np.cos(u), np.sin(v))
y = np.outer(np.sin(u), np.sin(v))
z = np.outer(np.ones(np.size(u)), np.cos(v))

# Plot the surface
ax.plot_wireframe(x, y, z, color='#fd9668', alpha=0.4)

vector_end = [0, np.sqrt(2)/2, np.sqrt(2)/2]  # Example vector ending at (1, 0, 0)
ax.quiver(0, 0, 0, vector_end[0], vector_end[1], vector_end[2], color='#9e2f7f', linewidth=2)
ax.scatter(vector_end[0],vector_end[1],vector_end[2],color='#000004')
ax.scatter(vector_end[0],vector_end[0],vector_end[0],color='#000004')

# Hide the axes
ax.set_axis_off()

plt.gca().set_facecolor('#FEFEEE')
plt.gcf().set_facecolor('#FEFEEE')

ax.set_xlim(-1,1)
ax.set_ylim(-1,1)
ax.set_zlim(-1,1)
# Show the plot
plt.show()
