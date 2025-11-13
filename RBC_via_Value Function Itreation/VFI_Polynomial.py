#%%
#################################################
# Solving basic RBC model using VFI Method
# Empirical Macroeconomics and Finance 
# Submitted by Swapnil Sharma
#################################################


# In this file we will assume that there is inelastic labor supply of one unit. 
# This will reduce our convergence time and simultaneously capture the main idea of VFI.
# Another way to avoid looping over grid of labor supply is to get the labor supply for 
# All the grid points from perturbation method (which we already solved earlier) and then 
# fit polynominal or linear policy function for labor. 
# We will try second method later.

from math import inf
import numpy as np
import matplotlib.pyplot as plt
import rouwenhorst
from numba import njit
#from sympy import symbols
#from scipy.optimize import brentq



#from numba import njit
#import time

# parameters
sigma = 0.9   # Relative Risk Aversion
bet   = 0.95  # Discount Factor
alph   = 0.33   # Capital Share of Income
delt   = 0.05  # Rate of Depreciation
rho  = 0.975 # Persistence Parameter
sig_z  = 0.02  # Standard Deviation of Productivity Shocks
parame = (sigma,bet,alph,delt,rho,sig_z)

# Steady State Value of all the Variables
zss = 1
rss = bet**(-1) - (1-delt)
kss = (rss / alph)**(1 / (alph - 1))
wss = (1-alph)*(rss / alph)**(alph / (alph -1))
css = kss ** alph - delt * kss
iss = delt * kss
yss = (kss**alph)

nk = 75 # no. of grid points for capital 
nz = 7 # no. of grid points for technology 
kmin, kmax = 0.25*kss, 1.75*kss

kgrid = np.linspace(kmin, kmax, nk)
zgrid , pi_z , Pi = rouwenhorst.markov_rouwenhorst (rho , sig_z , nz)

k_grid,z_grid = np.meshgrid(kgrid,zgrid)

# Defining model with utility value as return  
@njit
def model(k,kp,z,alph, delt):
    y = z*(k**alph)
    r = alph*y/k
    w = (1-alph)*y
    c = w + (1+r - delt)*k - kp
    if c < 0:
        u =  -inf
    else:
        u = (c**(1-sigma)-1)/(1-sigma)
    
    return u





#######################
# Main Loop FOR VFI
#######################
# Recursive Problem:
# V(k,z) = max_{kp} {log(c) + bet*E[V(kp,zp]}

# subject to   c + kp - (1-delt)*k = z*(k**alph)

#Defining tolerance and maximum iteration
tol = 1e-8
maxit = 10000
difference = tol*100
iters = 0


VF = np.zeros([nz,nk])
k_policy = np.zeros([nz,nk])


import time
start_time = time.time()


while (difference > tol) and (iters < maxit):
    VFnew = np.zeros([nz,nk])
    for j in range(nk):
        for i in range(nz):
            max_V = -10000
            for p in range(nk):
                u = model(kgrid[j],kgrid[p],zgrid[i],alph,delt)
                V = 0
                for q in range(nz):
                    V = V + u + bet*Pi[i,q]*VF[q,p]
                if V > max_V:
                    max_V = V
                    VFnew[i,j] = V
                    k_policy [i,j] = kgrid[p]

    Diff = np.matrix(abs(VFnew - VF)) 
    difference = Diff.max()
    print('Iterations:', iters, 'Maximum Difference:', difference)
    VF = VFnew
    iters = iters + 1

print("--- %s seconds ---" % (time.time() - start_time))


# Now we have policy function which we got only by iterating over grid points only. 
# But we can fit the policy by taking polynominals as basis function.
# This will give value of capital in between grid points and also recalculate the capital
# for t+1 at grid points with this basis function.

k_flat = (k_policy.flatten()).T 

basis = np.ones(nz*nk)

flat = k_grid.flatten()
basis = np.vstack((basis,flat))

flat = (np.multiply(k_grid,k_grid)).flatten()
basis = np.vstack((basis,flat))

flat = z_grid.flatten()
basis = np.vstack((basis,flat))

flat = (np.multiply(z_grid,z_grid)).flatten()
basis = np.vstack((basis,flat))

flat = (np.multiply(k_grid,z_grid)).flatten()
basis = np.vstack((basis,flat))

bas_matrix = basis.T

basTbas = np.dot(basis,bas_matrix)
basTk = np.dot(basis,k_flat)
inverse = np.linalg.inv(basTbas)
coefficients = np.dot(inverse,basTk)

# Policy function obtain by polynominal fit.
k_policy_poly = np.zeros((nz,nk))

for i in range(nz):
    for j in range(nk):
        k_policy_poly[i,j] = coefficients[0]+ coefficients[1]*k_grid[i,j] + coefficients[2]*(k_grid[i,j]**2)+coefficients[3]*z_grid[i,j]+coefficients[4]*(z_grid[i,j]**2)+coefficients[5]*k_grid[i,j]*z_grid[i,j]


# Plots for Policy Function and Value Functions

zlow = np.vstack((kgrid,k_policy[0]))
zmid = np.vstack((kgrid,k_policy[3]))
zhigh = np.vstack((kgrid,k_policy[6]))

zlow_poly = np.vstack((kgrid,k_policy_poly[0]))
zmid_poly = np.vstack((kgrid,k_policy_poly[3]))
zhigh_poly = np.vstack((kgrid,k_policy_poly[6]))

klow_plot = plt.plot(kgrid,zlow.T)
plt.xlabel('Capital at t')
plt.ylabel('Capital at (t+1)')
plt.legend(klow_plot, ['45 degree line','Policy Function at lowest Z'])
plt.show()

kmid_plot = plt.plot(kgrid,zmid.T)
plt.xlabel('Capital at t')
plt.ylabel('Capital at (t+1)')
plt.legend(kmid_plot, ['45 degree line','Policy Function at Mid Z'])
plt.show()

khigh_plot = plt.plot(kgrid,zhigh.T)
plt.xlabel('Capital at t')
plt.ylabel('Capital at (t+1)')
plt.legend(klow_plot, ['45 degree line','Policy Function at Highest Z'])
plt.show()


# Plot for Polynomial Fitted Policy Function
klow_poly_plot = plt.plot(kgrid,zlow_poly.T)
plt.xlabel('Capital at t')
plt.ylabel('Capital at (t+1)')
plt.legend(klow_poly_plot, ['45 degree line','Polynomial Fitted Policy Function at lowest Z'])
plt.show()

kmid_poly_plot = plt.plot(kgrid,zmid_poly.T)
plt.xlabel('Capital at t')
plt.ylabel('Capital at (t+1)')
plt.legend(kmid_poly_plot, ['45 degree line','Polynomial Fitted Policy Function at Mid Z'])
plt.show()

khigh_poly_plot = plt.plot(kgrid,zhigh_poly.T)
plt.xlabel('Capital at t')
plt.ylabel('Capital at (t+1)')
plt.legend(klow_poly_plot, ['45 degree line','Polynomial Fitted Policy Function at Highest Z'])
plt.show()



# Plot for Value Function

VFplot = np.vstack((VF[0],VF[3],VF[6]))

VF_plot = plt.plot(kgrid,VFplot.T)
plt.xlabel('Capital at t')
plt.ylabel('Value Function(VF)')
plt.legend(VF_plot, ['VF at Lowest Z','VF at Mid Z','VF at Highest Z'])
plt.show()



# Combined all the policy functions

figure, axis = plt.subplots(2, 3)
figure.subplots_adjust(top = 1, bottom=0, hspace=0.7, wspace=0.4)

axis[0, 0].plot(kgrid,zlow_poly.T)
axis[0, 0].set_title("Polynomial PF(Low Z)")

axis[0, 1].plot(kgrid,zmid_poly.T)
axis[0, 1].set_title("Poly PF(Mid Z)")

axis[0, 2].plot(kgrid,zhigh_poly.T)
axis[0, 2].set_title("Polynomial PF(High Z)")

axis[1, 0].plot(kgrid,zlow.T)
axis[1, 0].set_title("PF(Low Z)")

axis[1, 1].plot(kgrid,zmid.T)
axis[1, 1].set_title("PF(Mid Z)")

axis[1, 2].plot(kgrid,zhigh.T)
axis[1, 2].set_title("PF(High Z)")








# %%
