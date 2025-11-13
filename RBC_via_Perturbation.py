# %%

#################################################
# Solving basic RBC model with pertubation method
# Empirical Macroeconomics and Finance 
# Submitted by Swapnil Sharma
#################################################
import numpy as np
import sympy as sym
from sympy import symbols
import matplotlib.pyplot as plt

# parameters
sigma   = 0.8   # Relative Risk Aversion
psi  = 0.5  # Inverse Frisch Elasticity
bet   = 0.95  # Discount Factor
alph   = 0.33   # Capital Share of Income
delt   = 0.05  # Rate of Depreciation
rho  = 0.95  # Persistence Parameter
sig_z  = 0.01  # Standard Deviation of Productivity Shocks

# There are eight variables and eight equations in simple baseline RBC model 

y, c, l, w, r, i, k, z = symbols ('y c l w r i k z') # defining the variables of the model (at time t)
yp, cp, lp, wp, rp, ip, kp, zp = symbols ('yp cp lp wp rp ip kp zp') # defining all the above variables for time t+1

# Steady State value of all the eight variables. These expressions is obtained by treating all the variables
# as constant (i.e x =xp) at steady state and there is no stochastic shock observe in steady state.

zss = 1
rss = bet**(-1) - (1-delt)
wss = (1-alph)*(rss / alph)**(alph / (alph -1))
klratio = (rss / alph)**(1 / (alph - 1))
clratio = klratio ** alph - delt * klratio
lss = np.power((1 - alph)*(klratio ** alph) / (clratio ** sigma) ,1 / (psi+sigma))
kss = klratio * lss
css = clratio * lss
iss = delt * kss
yss = (kss**alph)*(lss**(1-alph))


# All the eight equations involving eight variables (at time t).

f1 = 1- bet * np.power((c/cp) ,sigma) * (1+rp - delt)
f2 = w - l**psi * c**sigma 
f3 = (1-delt)*k + i -kp 
f4 = c + i - y
f5 = y - z * k**alph * l**(1-alph)
f6 = w - (1-alph)* y/l
f7 = r - alph*y / k
f8 = sym.log(zp)- rho* sym.log(z)

##############################
# Log Linearlization 
#############################

XX = np.array([k,z])
YY = np.array([y, c, l, w, r, i])
XX_p = np.array([kp,zp])
YY_p = np.array([yp, cp, lp, wp, rp, ip])
f = np.array([f1,f2,f3,f4,f5,f6,f7,f8])

nx = len(XX) # number of state variables 
ny = len(YY) # number of control/jump variables 
neq = len(f) # number of equations

from math import e
from sympy import log
replace = [(y,e**y),(c,e**c),(l,e**l),(w,e**w),(r,e**r),(i,e**i),(k,e**k),(z,e**z),(yp,e**yp),(cp,e**cp),(lp,e**lp),(wp,e**wp),(rp,e**rp),(ip,e**ip),(kp,e**kp),(zp,e**zp)]
replace_back = [(y,log(yss)),(c,log(css)),(l,log(lss)),(w,log(wss)),(r,log(rss)),(i,log(iss)),(k,log(kss)),(z,log(zss)),(yp,log(yss)),(cp,log(css)),(lp,log(lss)),(wp,log(wss)),(rp,log(rss)),(ip,log(iss)),(kp,log(kss)),(zp,log(zss))]

# Replacing the variable x by e^x.

for i in range(neq):
    f[i] = f[i].subs(replace)

fx = np.zeros([neq, nx])
fxp = np.zeros([neq, nx])
fy = np.zeros([neq, ny])
fyp = np.zeros([neq, ny])

# Calculation of matrix fx,fy,fxp,fyp

for i in range(neq):
    for j in range(nx):
        fx[i,j] = sym.diff(f[i],XX[j]).subs(replace_back)

for i in range(neq):
    for j in range(nx):
        fxp[i,j] = sym.diff(f[i],XX_p[j]).subs(replace_back)

for i in range(neq):
    for j in range(ny):
        fy[i,j] = sym.diff(f[i],YY[j]).subs(replace_back)

for i in range(neq):
    for j in range(ny):
        fyp[i,j] = sym.diff(f[i],YY_p[j]).subs(replace_back)


###################################################
# qz decomposition and Calculation gx and hx matrix
##################################################

A = np.concatenate((-fxp, -fyp), axis =1)
B = np.concatenate((fx, fy), axis =1)

from scipy.linalg import ordqz
S, T, alpha, beta, Q, Z = ordqz(A,B,sort='ouc')
slt = (abs(np.diag(T))< abs(np.diag(S)))
nk = np.sum(slt)

Z11 = Z[0:nk, 0:nk]
Z21 = Z[nk:,0:nk]
S11 = S[0:nk, 0:nk]
T11 = T[0:nk, 0:nk]

if nk > nx:
    print('Warning: The Equilibrium is Locally Indeterminate')
elif nk < nx:
    print("Warning: No Local Equilibrium Exists")

if np.linalg.matrix_rank(Z11) < nk:
    print("Warning: Invertibility condition violated")


gx = np.dot(Z21, (np.linalg.inv(Z11)))
hx = Z11.dot(np.linalg.inv(S11)).dot(T11).dot(np.linalg.inv(Z11))

###################################
#  Impulse Response
###################################

T   = 100
eta = [0,sig_z]

ident = np.identity(np.shape(eta)[0])
MX = np.concatenate((gx,ident),axis =0)
IR = np.zeros([T,np.shape(MX)[0]])

x = eta

for i in range(T):
    IR[i,:] = np.dot(MX,x).T
    x = np.dot(hx,x)

irfy = IR[:,0:ny]
irfx = IR[:,ny:]

x_list = list(range(1, T+1))

# Individual Plots for all variables 

plt.figure()
plt.plot(x_list,irfy[:,0], color = 'blue')
plt.xlim(0, T)
plt.title('Output')
plt.hlines(0, 0, T, colors="k", linestyles="--", linewidth=1)
plt.show()

plt.figure()
plt.plot(x_list,irfy[:,1], color = 'blue')
plt.xlim(0, T)
plt.title('Consumption')
plt.hlines(0, 0, T, colors="k", linestyles="--", linewidth=1)
plt.show()

plt.figure()
plt.plot(x_list,irfy[:,2], color = 'blue')
plt.xlim(0, T)
plt.title('Labor Input')
plt.hlines(0, 0, T, colors="k", linestyles="--", linewidth=1)
plt.show()

plt.figure()
plt.plot(x_list,irfy[:,3], color = 'blue')
plt.xlim(0, T)
plt.title('Real Wage')
plt.hlines(0, 0, T, colors="k", linestyles="--", linewidth=1)
plt.show()

plt.figure()
plt.plot(x_list,irfy[:,4], color = 'blue')
plt.xlim(0, T)
plt.title('Investment')
plt.hlines(0, 0, T, colors="k", linestyles="--", linewidth=1)
plt.show()

plt.figure()
plt.plot(x_list,irfy[:,5], color = 'blue')
plt.xlim(0, T)
plt.title('Real Interest Rate')
plt.hlines(0, 0, T, colors="k", linestyles="--", linewidth=1)
plt.show()

plt.figure()
plt.plot(x_list,irfx[:,0], color = 'blue')
plt.xlim(0, T)
plt.title('Capital Stock')
plt.hlines(0, 0, T, colors="k", linestyles="--", linewidth=1)
plt.show()

plt.figure()
plt.plot(x_list,irfx[:,1], color = 'blue')
plt.xlim(0, T)
plt.title('Productivity')
plt.hlines(0, 0, T, colors="k", linestyles="--", linewidth=1)
plt.show()

# Combined plot of all impulse responses

figure, axis = plt.subplots(4, 2)
figure.subplots_adjust(top = 0.99, bottom=0.01, hspace=1.0, wspace=0.25)

axis[0, 0].plot(x_list, irfy[:,0])
axis[0, 0].set_title("Output")

axis[0, 1].plot(x_list, irfy[:,1])
axis[0, 1].set_title("Consumption")

axis[1, 0].plot(x_list, irfy[:,2])
axis[1, 0].set_title("Labor input")

axis[1, 1].plot(x_list, irfy[:,3])
axis[1, 1].set_title("Real Wage")

axis[2, 0].plot(x_list, irfy[:,4])
axis[2, 0].set_title("Investment")

axis[2, 1].plot(x_list, irfy[:,5])
axis[2, 1].set_title("Real Interest Rate")

axis[3, 0].plot(x_list, irfx[:,0])
axis[3, 0].set_title("Capital Stock")

axis[3, 1].plot(x_list, irfx[:,1])
axis[3, 1].set_title("Productivity")




