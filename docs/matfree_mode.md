# Low-rank Linear Equation Solving

The matrix-free branch is selected by passing `matfree_rank=r` to `fpbvi_solve` with derivative-free input (`jac=None` or `jac=False`). The value $r$ is the rank of the low-rank Broyden approximation, and the approximation has the form $J_F=\operatorname{diag}(s)+LR^\top$ with at most $r$ columns in $L$ and $R$. If `matfree_rank` is omitted, if $r\ge N$, or if an explicit Jacobian is supplied, the solver uses the dense branch. The matrix-free branch never forms a dense $N\times N$ matrix. This note describes the low-rank linear-algebra representation used by that branch.

## Woodbury form

The Woodbury identity is

$$
(A + UV^\top)^{-1}=A^{-1}-A^{-1}U\bigl(I+V^\top A^{-1}U\bigr)^{-1}V^\top A^{-1},
$$

where $A$ is the base matrix, $U$ and $V$ are the low-rank factors, and $I+V^\top A^{-1}U$ is the capacity matrix. In this form the product $UV^\top$ is not formed; the solve only needs applications of $A^{-1}$ and a small capacity solve.

The solution of $(A+UV^\top)x=b$ is

$$
x=A^{-1}b-A^{-1}U\bigl(I+V^\top A^{-1}U\bigr)^{-1}V^\top A^{-1}b.
$$

The determinant is

$$
\det (A + UV^\top)=\det A\,\det \left(I+V^\top A^{-1}U\right).
$$

## Woodbury form of the operator Jacobian

Let the operator Jacobian be represented in the low-rank form

$$
J_F=\operatorname{diag}(s)+LR^\top,
$$

where $L$ and $R$ are the low-rank Broyden factor matrices of shape $N\times r$.

## Woodbury form of the bundle Jacobian

The bundle Jacobian is given by

$$
\begin{aligned}
J_G&=P\left(J_F\operatorname{diag}(\pi)+\operatorname{diag}(PF)\right)P+\operatorname{diag}(\tau)\\
&=P\left(\operatorname{diag}(s\circ \pi)+\operatorname{diag}(PF)\right)P
+PLR^\top\operatorname{diag}(\pi)P+\operatorname{diag}(\tau).
\end{aligned}
$$

Define

$$
b=s\circ \pi+PF,
\qquad
U=PL,
\qquad
V=P^\top\operatorname{diag}(\pi)R.
$$

Then

$$
J_G=A+UV^\top,
\qquad
A=P\operatorname{diag}(b)P+\operatorname{diag}(\tau),
$$

where $U$ and $V$ are low-rank factor matrices of shape $N\times r$.

## Blockwise Woodbury form of the base matrix of the bundle Jacobian

The base matrix $A$ satisfies

$$
\begin{aligned}
A_i&=P_i\operatorname{diag}(b_i)P_i+\operatorname{diag}(\tau_i)\\
&=\operatorname{diag}(b_i)-\mathbf{1}_i(b_i\circ \pi_i)^\top-b_i \pi_i^\top
+\mathbf{1}_i(\pi_i^\top b_i)\pi_i^\top+\operatorname{diag}(\tau_i).
\end{aligned}
$$

Define

$$
d_i=b_i+\tau_i,
\qquad
C_i=[\mathbf{1}_i,\;(\pi_i^\top b_i)\mathbf{1}_i-b_i],
\qquad
E_i=[-b_i\circ \pi_i,\;\pi_i].
$$

Then

$$
A=\operatorname{blockdiag}(A_1,\ldots,A_m),
\qquad
A_i=D_i+C_iE_i^\top,
\qquad
D_i=\operatorname{diag}(d_i),
$$

where $C_i$ and $E_i$ are block low-rank factor matrices of shape $n_i\times 2$.

## Predictor solve

The predictor solves

$$
J_Gx=r,
$$

where $r$ is the right-hand side.

Using the previous two Woodbury solves, the solution is

$$
x=J_G^{-1}r=A^{-1}r-A^{-1}U\,C^{-1}V^\top A^{-1}r,
$$
$$
C=I+V^\top A^{-1}U,
$$
$$
A_i^{-1}y_i=D_i^{-1}y_i-D_i^{-1}C_i\,S_i^{-1}E_i^\top D_i^{-1}y_i,
$$
$$
S_i=I+E_i^\top D_i^{-1}C_i.
$$

The determinant is

$$
\det J_G=\det A\;\det C=\prod_i \det A_i\;\det C,
$$

$$
\det A_i=\det D_i\;\det S_i.
$$

In the above equations, $D,C,E$ and $U,V$ all come from the variable $\pi$, the operator value $F$, and the low-rank Broyden $J_F=\operatorname{diag}(s)+LR^\top$.
The matrix $C$ has shape $r\times r$, and $S_i$ has shape $2\times 2$.
Thus, the largest linear system solved in a predictor step has size $r\times r$, and no matrix of shape $N\times N$ is ever constructed.

## Double Woodbury form of the normal matrix

Let the weight be $W=\operatorname{diag}(w)$. Consider the weighted normal matrix

$$
\begin{aligned}
J_G^\top WJ_G+\lambda I
&=(A^\top+VU^\top)W(A+UV^\top)+\lambda I\\
&=A^\top WA+\lambda I+A^\top WU\,V^\top+VU^\top WA+VU^\top WU\,V^\top.
\end{aligned}
$$

Define

$$
N_0=A^\top WA+\lambda I,
\qquad
X=A^\top WU,
\qquad
Y=X+V(U^\top WU).
$$

Then, the normal matrix is a double Woodbury form

$$
N:=J_G^\top WJ_G+\lambda I,
\qquad
N=N_1+VY^\top,
\qquad
N_1=N_0+XV^\top.
$$

The base matrix $N_0$ is block diagonal because $A$ is. Within each block, $A_i$ is diagonal plus rank two, so $N_{0,i}=A_i^\top W_iA_i+\lambda I$ is diagonal plus rank four. Thus $N_0^{-1}$ is applied block by block through a four-by-four Woodbury solve.

## Blockwise Woodbury form of the base matrix of the normal matrix

Substituting $A_i=D_i+C_iE_i^\top$, the base matrix $N_0$ satisfies

$$
N_{0,i}=D_iW_iD_i+\lambda I+D_iW_iC_iE_i^\top+E_iC_i^\top W_iD_i+E_iC_i^\top W_iC_iE_i^\top.
$$

Define

$$
M_i=\operatorname{diag}(d_i^2\circ w_i)+\lambda I,
\qquad
O_i=[D_iW_iC_i,\;E_i],
\qquad
Q_i=[E_i,\;D_iW_iC_i+E_i(C_i^\top W_iC_i)].
$$

Then,

$$
N_0=\operatorname{blockdiag}(N_{0,1},\ldots,N_{0,m}),
\qquad
N_{0,i}=M_i+O_iQ_i^\top,
$$

where $O_i$ and $Q_i$ are block low-rank factor matrices of shape $n_i\times 4$.

## Corrector solve

The corrector solves

$$
(J_G^\top WJ_G+\lambda I)x=J_G^\top r,
$$

where $J_G^\top r$ is the right-hand side.
The right-hand side expands to

$$
J_G^\top r=d\circ r+\operatorname{concat}(E_iC_i^\top r_i)+VU^\top r.
$$

Using the previous three Woodbury solves, the solution is

$$
x=N^{-1}J_G^\top r=N_1^{-1}J_G^\top r-N_1^{-1}V C_2^{-1}Y^\top N_1^{-1}J_G^\top r.
$$
$$
C_2=I+Y^\top N_1^{-1}V,
$$
$$
N_1^{-1}y=N_0^{-1}y-N_0^{-1}X C_1^{-1}V^\top N_0^{-1}y,
$$
$$
C_1=I+V^\top N_0^{-1}X,
$$
$$
N_{0,i}^{-1}z_i=M_i^{-1}z_i-M_i^{-1}O_iR_i^{-1}Q_i^\top M_i^{-1}z_i,
$$
$$
R_i=I+Q_i^\top M_i^{-1}O_i.
$$

In the above equations, $M,O,Q$ and $X,Y,V$ all come from the variable $\pi$, the operator value $F$, the weight $w$, and the low-rank Broyden $J_F=\operatorname{diag}(s)+LR^\top$.
The matrices $C_1$ and $C_2$ have shape $r\times r$, and $M_i$ has shape $4\times 4$.
Thus, the largest linear system solved in a corrector step has size $r\times r$, and no matrix of shape $N\times N$ is ever constructed.
