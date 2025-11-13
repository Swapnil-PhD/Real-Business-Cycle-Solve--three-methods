import Pkg; 
Pkg.add("GaussQuadrature")
Pkg.add("SmolyakApprox")

using LinearAlgebra, Statistics
using Plots
using GaussQuadrature
using SmolyakApprox
include("rouwenhorst.jl")

let
## Model Settings
tol = 1e-7
global err = 1
maxiter = 1000
lam = 0.45
global iter    = 1
nx = 2 # number of states
mu = 3 # approximation finess
mz = 10 # five-point Gauss-Hermite quadrature rule



## 1. Parameters
β = 0.99  # Discount factor (try 0.98 also)
global χ = 1.0    # Disutility of labor
global δ = 0.05  # Deprecation Rate (0.025)
global α = 0.33   # Capital Share 
ρ = 0.95    # Persistence Parameter (try 0.9)
σ = 0.01   # Standard deviation of Productivity shocks (0.02)
γ = 1      # TFP growth

nz = 7
nk = 150
mu = 3 # approximation finess
mz = 5 # five-point Gauss-Hermite quadrature rule

## 2. Compute Steady-State (closed form expressions)
rbar = (1/(β*γ^(1/(1-α))))-1+δ
kh   = (rbar/(α*γ))^(1/(α-1))
wbar = (1-α)*(rbar/α)^(α/(α-1))
ik   = (1-(1-δ)/(γ^(1/(1-α))))
cbar = (wbar)/χ
global kbar = cbar/(γ^(α/(α-1))*kh^(α-1) - ik)
ibar = ik*kbar
hbar = kh^-1*kbar
abar = 1



## 3. Approximation Bounds

# Smolyak Approximation Bounds and Domain
kmin    = 0.6*kbar
kmax    = 1.3*kbar

# Capital Grid
global kgrid   = kmin:(kmax-kmin)/100:kmax

# Productivity Grid
gridpoints, Π = rouwenhorst(nz, ρ, σ)
# Productivity values
zgrid   = exp.(gridpoints)

zmin    = minimum(zgrid)
zmax    = maximum(zgrid)
lb      = [zmin;kmin]
ub      = [zmax;kmax]
domain  = vcat(ub',lb')

## 4. Setting up the Algorithm

# Smolyak Nodes
smolyak_nodes, multi_ind = smolyak_grid(chebyshev_gauss_lobatto,nx,mu,domain)
smolyak_nodes = sortslices(smolyak_nodes,dims=1,by=x->(x[1],x[2]),rev=false)

# Initial Values
global E0 = [1.96718023530470,2.02792258363725,2.16654587328216,2.29573864505488,
           2.34692245920707,2.16794344861270,1.97248792334180,2.17191391633511,
           2.35233339343833,2.17783018887064,1.98520076246493,2.00121393285854,
           2.04601052827352,2.11098753086973,2.18476956722731,2.25579403695945,
           2.31406902429019,2.35209923884793,2.36529046731483,2.19166717745200,
           1.99777490410201,2.19748259302775,2.37810203766553,2.20135217581634,
           2.00294384107665,2.06381845362820,2.20270795504085,2.33210987122065,2.38336741025258]

E0 = E0.^(-1)

# Gauss-Hermite Integration Nodes
int_node = hermite(mz)

## Fixed Point Iteration

# Collocation initialization
ncolloc = size(smolyak_nodes,1)
betaEuler   = zeros(ncolloc)


while err > tol && iter < maxiter

    weights  = smolyak_weights(E0,smolyak_nodes,multi_ind,domain)

    # Compute consumption & hours at time t, and capital at time t+1
    c0  = E0.^(-1)
    h0  = ( ((1-α)*smolyak_nodes[:,1]) ./ (χ*c0) ).^(1/α) .* smolyak_nodes[:,2]

    k1 = smolyak_nodes[:,1].*smolyak_nodes[:,2].^α.*h0.^(1-α) + (1 - δ)*smolyak_nodes[:,2] - c0

    for collocIter = 1:ncolloc # collocation loop
                Eeuler = 0
                # Evaluate integral
                for zm = 1:mz
                    # 1. Compute tomorrow shock in each node
                    atemp = smolyak_nodes[collocIter,1]^ρ*exp(2^0.5*σ*int_node[1][zm])

                    # 2. Compute tomorrow labor and consumption
                    # C1 = C(k1,a1;phi)
                    point   = vec([atemp k1[collocIter]])
                    c1 = smolyak_evaluate(weights,point,multi_ind,domain)^(-1)
                    h1  = ( ((1-α)*atemp)/ (χ*c1) )^(1/α)*k1[collocIter]

                    Eeuler = Eeuler + int_node[2][zm]*( (c1)^(-1) * (α*atemp*(k1[collocIter]/h1)^(α-1) + (1 - δ) ))/π^0.5
                end
        
                # Updated expectation
                betaEuler[collocIter] = β*Eeuler

    end

    err  = maximum(abs.(betaEuler - E0))
    iter = iter + 1
    if (iter%50==0)
        println("Iteration: $(iter) - Error: $(err)")
    end

        # Update Function
        E0 = lam*betaEuler + (1-lam)*E0
end

# Final Policy Function

# Compute consumption and capital after solution found
global shock    = ones(length(kgrid),1).^ρ*exp(-4*σ)

weights_final  = smolyak_weights(E0,smolyak_nodes,multi_ind,domain)

# Policy Function: consumption
global c_policy = zeros(size(shock,1),1)
for c_iter = 1:size(shock,1)
    point            = vec([shock[c_iter] kgrid[c_iter]])
    c_policy[c_iter] = smolyak_evaluate(weights_final,point,multi_ind,domain).^(-1)
end

end
# Policy Function: labor
h_policy  = ( ((1-α)*shock) ./ (χ*c_policy) ).^(1/α) .* kgrid
K_policy  = shock.*kgrid.^α + (1 - δ)*kgrid.*h_policy.^(1-α) - c_policy

# Plotting
plot(kgrid,K_policy, title="Capital", label="Policy Function")
plot!([kbar],[kbar], markershape = :circle, label="Steady-State")

