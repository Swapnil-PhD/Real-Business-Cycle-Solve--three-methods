#%%
#################################################
# Solving basic RBC model using VFI Method
# Empirical Macroeconomics and Finance 
# Submitted by Swapnil Sharma
#################################################


# In this file we will assume that there is inelastic labor supply of one unit. 
# This will reduce our convergence time and simultaneously capture the main idea of VFI.

from math import inf
import numpy as np
import sympy as sym
import scipy as sc 
import matplotlib.pyplot as plt
import rouwenhorst
#from sympy import symbols
#from scipy.optimize import brentq



#from numba import njit
#import time

# parameters
sigma = 1   # Relative Risk Aversion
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

nk = 101 # no. of grid points for capital 
nz = 7 # no. of grid points for technology 
kmin, kmax = 0.25*kss, 1.75*kss

kgrid = np.linspace(kmin, kmax, nk)
zgrid , pi_z , Pi = rouwenhorst.markov_rouwenhorst (rho , sig_z , nz)

k_grid,z_grid = np.meshgrid(kgrid,zgrid)

# Defining model with utility value as return  
def model(k,kp,z,alph, delt):
    y = z*(k**alph)
    r = alph*y/k
    w = (1-alph)*y
    c = w + (1+r - delt)*k - kp
    if c < 0:
        u =  -inf
    else:
        u = sym.log(c)
    
    return u




# Function which calculate Value for VF given capital at t+1

def value(k):
    i, j, k0, z0, kgrid, zgrid,k_grid, z_grid, VF
    from scipy.interpolate import interp1d
    VF_inter = np.zeros([nz])
    for m in range(nz):
        y_interp = interp1d(kgrid,VF[m])
        VF_inter[m] = y_interp(k)


    VFupdate = model(k0,k,z0,alph,delt) + bet*(np.dot(VF_inter,Pi[i]))
    VFup = float((-1)* VFupdate)
     
    return VFup



#######################
# Main Loop FOR VFI
#######################
# Recursive Problem:
# V(k,z) = max_{kp} {log(c) + bet*E[V(kp,zp]}

# subject to   c + kp - (1-delt)*k = z*(k**alph)

#Defining tolerance and maximum iteration
tol = 1e-10
maxit = 10000
difference = tol*100
iters = 0

#VF = np.full((nz,nk),8)
VF = np.zeros([nz,nk])
VFnew = np.zeros([nz,nk])
k_policy = np.zeros([nz,nk])

from scipy.optimize import minimize_scalar

while (difference > tol) and (iters < maxit):
    for i in range(nz):
        for j in range(nk):
            k0 = k_grid[i,j] 
            z0 = z_grid[i,j]
            x0 = kmin
            kp = minimize_scalar(value, bounds=[kmin,kmax], method='bounded')
            VFnew[i,j] = (-1)*value(kp)
            k_policy[i,j] = kp

    Diff = np.matrix(abs(VFnew - VF)) 
    difference = Diff.max()
    VF = VFnew
    iters = iters + 1




