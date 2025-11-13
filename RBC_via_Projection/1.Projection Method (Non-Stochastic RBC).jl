import Pkg; 
Pkg.add("ChebyshevApprox")
include("rouwenhorst.jl")

using ChebyshevApprox
using Plots

    
let

## Settings
tol     = 1e-7
global err     = 1
maxiter = 50000
lam     = 0.25
iter    = 1
#nx      = 2 # number of states
global order   = 4 # approximation finess



## 1. Parameters
β = 0.99  # Discount factor (try lower beta)
χ = 1.0   # Disutility of labor
global δ = 0.05  # Deprecation Rate (0.025)
global α = 0.33  # Capital Share 
ρ = 0.95   # Persistence Parameter (try 0.9)
σ = 0.01  # Standard deviation of Productivity shocks (try 0.02 and 0.05)
γ = 1  # TFP growth
η = 6


## 2. Compute Steady-State (closed form expressions)
rbar = (1/(β*γ^(1/(1-α))))-1+δ
kh   = (rbar/(α*γ))^(1/(α-1))
wbar = (1-α)*(rbar/α)^(α/(α-1))
ik   = (1-(1-δ)/(γ^(1/(1-α))))
cbar = wbar/χ
global kbar = cbar/(γ^(α/(α-1))*kh^(α-1) - ik)
ibar = ik*kbar
hbar = kh^-1*kbar
abar = 1
nk = 2

## 2. Create Grids
# Capital Grid
kgrid   = LinRange(.60*log(kbar),1.3*log(kbar),nk)
kgrid   = transpose(exp.(kgrid))
       
## 3. Approximation Bounds

kmin    = minimum(kgrid)
kmax    = maximum(kgrid)
domaink  = [kmin,kmax]

## 4. Chebyshev Approximation

# Number of Chebyshev polynomials
m = order+1
# Compute the Chebyshev roots
global nodes = chebyshev_nodes(m)

# Rescale Chebyshev to grid size
global nodes_extrema_k = reverse(chebyshev_extrema(m,domaink))

# Evaluated Chebyshev nodes
eval_chebyshev = chebyshev_polynomial(order,nodes)'

# Chebyshev Weights
global param0  = vec([2.2626 0.477 -0.03227 0.0047 -0.0008]')

## 5. Solution Algorithm - Fixed Point Iteration
 
#Preallocate param
param = 0


while err > tol && iter < maxiter
    c0   = transpose(param0'*chebyshev_polynomial(order,nodes)')
    h0   = ((1-α)./ (χ*c0)).^(1/α) .* nodes_extrema_k

    k1   = nodes_extrema_k.^α.*(h0.^(1-α)) + (1 - δ)*nodes_extrema_k - c0
    if maximum(k1) > last(nodes_extrema_k)
        println("Error - Capital out of grid bounds in iteration: $(iter)")
        break
    end

    knew = (2*(k1.-minimum(nodes_extrema_k))./(maximum(nodes_extrema_k)-minimum(nodes_extrema_k)).-1)./(sec(π/(2*(order+1))))
    c1   = param0'*chebyshev_polynomial(order,vec(knew))'
    h1   = ((1-α)./ (χ*c1')).^(1/α) .* nodes_extrema_k
    c0t  = c1'./(β*(1 - δ .+ α*k1.^(α-1).*(h1.^(1-α)))).^(1/η)

    err  = maximum(abs.(c0 - vec(c0t)))

    param = chebyshev_weights(vec(c0t'),nodes,order)
    param0 = lam*param + (1 - lam)*param0
    iter = iter + 1
    if (iter%50==0)
        println("Iteration: $(iter) - Error: $(err)")
    end
end

end
c0      = transpose(param0'*chebyshev_polynomial(order,nodes)')
k1      = nodes_extrema_k.^α + (1 - δ)*nodes_extrema_k - c0


plot(nodes_extrema_k,k1, title="RBC Model", label="Policy Function")
plot!([kbar],[kbar]  , markershape = :circle, label="Steady-State")


