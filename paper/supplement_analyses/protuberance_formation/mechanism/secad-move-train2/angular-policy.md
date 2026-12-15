# Cellular response functions for high, sustained bud growth

## The executable law

The cell reads short and broad concentrations \(a,d\), gradient lengths \(g,b\), gradient dot product \(m\), and signed planar cross product \(c\). Write \(o=(a,d,g,b,m,c)\). All variables use the archived simulator units, and each decision is applied for one hour. This policy has no coordinates, tissue labels, clock or learned checkpoint at runtime. All quantities below act on one cell.

The coefficient table and the equations specify the [standalone program](bearing_policy.py). The table contains effective chemical response coefficients derived from the checkpoint. Two stages each retain 32 saturating contributions. Their number measures the size of this particular approximation. It has no interpretation as a count of genes or receptors. The accompanying derivation from the identified checkpoint uses algebraic reduction of the internal mappings; coefficients were never trained against rollout actions.

For a row vector define \(N_Q(x)=x/(10^{-6}+\max(0,xQx^T))^{1/2}\). Reconstruct each symmetric metric from its upper triangle in row-major order. In the JSON table, \((Q_1,Q_2,W_1,B_1,W_2,B_2,T,B_o,V)\) correspond in order to `q1, q2, linear1, offset1, linear2, offset2, transfer, out_offset, readout`. Use single precision.

\[
u=N_{Q_1}([o,1]),\quad h=\tanh(uW_1+B_1),\qquad
v=N_{Q_2}([u,1,h]),\quad k=\tanh(vW_2+B_2),\qquad
F(o)=vT+B_o+kV .
\]

The nine outputs of \(F\) specify short and broad production, short and broad intracellular degradation, short and broad export, death log odds, and the weights of the short and broad gradient in active motion. Use zero-based indices. Chemical rate \(j=0,\ldots,5\) is \(\sigma(F_j+s_j Z_j)\), with the six standard deviations in `rate_sd`, independent standard normals and unit maximum rate. Let \(o^-=(a,d,g,b,m,-c)\). The hourly death probability is

\[
\mu=\sigma\!\left(\tfrac12[F_6(o)+F_6(o^-)]\right).
\]

Eligible proliferating cells divide with probability 0.8 per hour. The simulator checks survival, its 21-hour division clock and the capacity of the 128 growing-cell slots. The four surface rates of growing cells are one. Basal cells have the fixed eight outputs \((1,1,.36,.72,.5,.5,.5,.5)\).

Let \(G\) be the two-column matrix of gradient vectors in the stronger gradient's local frame, with the short gradient first. For \(g\ge b\) its Cartesian rows are \(x=(g,m/g)\), \(y=(0,c/g)\); for \(g<b\) they are \(x=(m/b,b)\), \(y=(-c/b,0)\). If both slopes vanish both rows are zero. Drop the transverse row when its largest magnitude is at most eight single-precision epsilons times the largest magnitude of the first row. Define \(w=(F_7,F_8)\). The raw motor is Gaussian with mean \(Gw\) and covariance \(G\,\mathrm{diag}(s_m^2)G^T\), using the two `motor_sd` values. Command \(v_{\rm raw}/(1+|v_{\rm raw}|/0.1)\). Native contact mechanics and passive forces then determine displacement.

For exact random streams, split the native action key into seven JAX keys. Use the first for chemical noise, drawing an \(n\times10\) standard normal array and retaining columns 4 through 9. Use the second for two standard normal variates per cell with the lower triangular covariance factor described below. The death draw is a Bernoulli of shape \((n,1)\) with the second child of the third key. The division draw is of shape \((n,)\) with the first child of the original key split into **two**. Output growing-cell actions in this order: four surface rates, six chemical rates, division, death, parallel and transverse motion. For the motor covariance factor let \(p=x\odot s_m, q=y\odot s_m, L_{11}=|p|\), \(e=p/L_{11}\) (zero when its norm vanishes), \(L_{21}=q\cdot e\), and \(L_{22}=|q-L_{21}e|\). Empty cells are handled by the native live mask. No receptor state is initialized by the policy.

## From rates to a public good

For a cell with intracellular stock \(S\), let \(p,k,u\) be its production, intracellular decay and export rates for one signal. At constant rates over an hour, \(\dot S=p-(k+u)S\) and exported mass is \(J=\int_0^1 uS(t)\,dt\). Defining \(z=k+u\), the exact update is \(S'=e^{-z}S+(1-e^{-z})p/z\) and \(J=u[S(1-e^{-z})/z+p(1-(1-e^{-z})/z)/z]\), with continuous limits at zero. The simulator deposits this mass at the actual donor position, diffuses and degrades the field, and supplies the resulting concentrations and gradients to nearby cells. It applies the original initial state, clock, contact mechanics and stochastic lifecycle throughout. A chemical rate or a commanded velocity alone does not give the deposited mass or realized displacement.
