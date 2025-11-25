import matplotlib.pyplot as plt
import numpy as np
import scipy.constants

# Define the function
def func1(x):
    if x > 3: return 0
    else: return 1e24

def func2(x):
    sigma = 3.403 #argon, angstroms
    epsilon = 2.8 #119.7*scipy.constants.k*6.24150907e18 #argon, eV
    return 4*epsilon*((sigma/x)**12-(sigma/x)**6)

# Create an array of x values
x = np.linspace(0, 10, 100)  # 100 points between -10 and 10

# Compute y values using the function
y = []
for i in x:
    y.append(func2(i))

# Create the plot
plt.figure()
plt.plot(x, y, color='#9e2f7f')
plt.gca().set_facecolor('#FEFEEE')
plt.gcf().set_facecolor('#FEFEEE')

# Add labels, title, and legend
plt.xlabel('$r$',size = 12, color="#000004")
plt.ylabel('$E_\mathrm{p}$', size = 12, color="#000004")
plt.title('Lennard-Jonesův potenciál', size = 14, color="#000004")
plt.ylim(-3,5)

plt.xticks([])
plt.yticks([0])


# Show the plot
plt.show()