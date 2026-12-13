# Comments left by Instructor.

1. " An energy function on the nonlinear model proves global...." - unclear on what an energy function is here.
2. "The nonlinear model gives the controller its structure (cancel gravity exactly) and its guarantee (global stability for any positive definite gains)...." - We've never decided on a controller structure based on the nonlinear model in class. So why do it now? Are the control concepts in class insufficient?
3. "Fig. 1. 2-DOF arm (adapted from [3]). Joint angles θ1,θ2 are zero when the
arm hangs straight down; θ2 is relative to link 1. The controller commands
the motor torques τ1 (shoulder) and τ2 (elbow) in blue. The environment
acts through the external torque τext (orang...." - describe the system in the main body
4. ".....so the controller sees the full state" - state not defined
5. "...ly is the desired joint configuration θd, which sets the equilibrium t...." - what are valid equilibria?
6. "Givenaconstantdesiredconfigurationθd,designastate feedbacklawu=π(x,θd)suchthat (i)withτext=0the errore=θ−θdconverges tozero,and(ii)whenτext ̸=0 thearmyieldslikeaspring-damper,Ke=τextatrest,with KandDchosenbyus" - "at rest? Be more precise." "D is not defined"
7. "....EquationofMotion(EOM)solveexplicitlyfor thejoint accelerations:...." - wording
8. "State-space form. Stacking x = [θ1 θ2
˙ θ1
˙ θ2]T =
[θT ˙ θT ]T andsettingτext=0,...." - Tau ext is parto of the dynamics, right?
9.  "f(x,u) =
[︄ ˙ θ
M(θ)−1
[︂
−C(θ, ˙ θ)˙ θ+τg(θ)+Bu
]︂
]︄
. (3)" - the left hand side is in terms of x and u and the right hand side isn't. 
10. "Write the lower block of (3) as M−1h with
h = −C˙ θ+τg +Bu. Then ∂(M−1h)/∂θ =
(∂M−1/∂θ)h+M−1∂h/∂θ, and thefirst termvanishes
becauseh(x∗,u∗)=0. TheCoriolis termC˙ θ is a sum
of products ˙ θi
˙ θj with coefficients depending on θ2. Its
derivativewithrespect toθisthereforeproportional to ˙ θi
˙ θj,
and itsderivativewithrespect to ˙ θ is linear in ˙ θ; bothare
zeroat ˙ θ=0.Onlygravitycontributes,givin.........." - There is no replacement for precise mathematics. Computing the linearization is a direct calculation that does not need further explanation in terms of gravity etc.

11. "M0=
[︃(m1+m2)l2
1+m2l2
2+2m2l1l2 m2l2(l1+l2)
m2l2(l1+l2) m2l2
2
]︃
,G=−g
[︃(m1+m2)l1+m2l2 m2l2
m2l2 m2l2
]︃
." - too small to read

12. "Other operatingpoints.Any rest configurationθ∗ can
beheldstill by theconstant torqueu∗=−τg(θ∗),which
cancelsgravitythere.S" - what linearisation are we using?, why not linearize around this general operating point instead of 0,0 ?, 

13. "...e now analyze the linearization (4) at the hanging
equilibrium,where thearmrestswhen themotors areoff...." - when the inupt is zero?

14. "Stability.Becauseoftheblockform(5),λisaneigenvalue
ofAif andonly ifdet(λ2I−Kg)=0. For theexample
armthisgives
det(λI−A)=λ4+4gλ2+2g2,
soλ2=−g(2∓√2)and theeigenvaluesare±j2.40and
±j5.79 rad/s. They are purely imaginary for anymasses
and lengths.Gis symmetricnegativedefinite andM0 is
positivedefinite,soKg=M−1
0 Gissimilartothesymmetric
negative definitematrixM−1/2
0 GM−1/2
0 . It therefore has
realnegativeeigenvalues−µi, andλ=±j√µi.Themode
shapes, theeigenvectorsofKg, are(θ1,θ2)∝(1,0.41)at
2.40rad/s, thewholearmswingingtogether,and(1,−2.41)
at 5.79rad/s, the forearmswingingagainst theupper arm.
Thesearethetwonormalmodesofadoublependulum." - A whole lot of extra stuff here when you could just say the eigenvalues. 

15. "...Themode
shapes, theeigenvectorsofKg, are(θ1,θ2)∝(1,0.41)at
2.40rad/s, thewholearmswingingtogether,and(1,−2.41)
at 5.79rad/s, the forearmswingingagainst theupper arm.
Thesearethetwonormalmodesofadoublependulum...." - This discussion seems tangential. Why not just study the linearization, i.e., A and B_lin?

16. "With every eigenvalue on the imaginary axis, the linearization ismarginally stable:..." - You should check the size of the Jordan blocks associated with eigenvalues with zero real part.
17. ". Lyapunov’s
indirectmethodcannotdecide th...." - what method?
18. "Ehas a strict localminimumat the
hangingstate. Themodel hasno friction, sowithu=0,
Eis constant alongevery trajectory. ThusE−E(0) is a
Lyapunovfunctionwith ˙E=0." - You should verify the properties of Lyapunov functions directly.
19. For figure 2, the instructor gave this comment - I find it surprising that the linearization matches EXACTLY the nonlinear model.
20. " Physically, a torque sets the
joint accelerationsdirectly(Blin)and,one integrationlater,
moves theangles (ABlin)." - unnecessary
21. ".Bythepole
placement theorem[5], a linear state feedbackδu=Fδx
canthenplace theeigenvaluesofA+BlinFanywhere(in
complex-conjugatepairs), inparticular intheopenlefthalf
plane,addingthedampingtheopenlooplacks.Theargument
usesonly thatM0 is invertible. It thereforeholdsat every
restconfigurationθ∗o" - Tell me about the controller later, it's controllable, just leave it at that
22. ",addingthedampingtheopenlooplacks" - unnecessary
23. "The controller of Sec. IV uses ˙θ. We assume it is measured directly and do not build an observer," - But then the C matrix is incorrect as stated.
24. "Like controllability, this holds at every rest configuration." - why do this matter?
25. "Stabilizability and detectability. A controllable pair is
stabilizable and an observable pair is detectable [5], so both
properties hold here and need no separate test" - why does this matter?
26. "The arm does not settle on its own..." - be more precise
27. " can move every mode" - ??
28. "angle measurements determine the state" - ??
29. "adds damping" - Why does it add damping? Unclear
30. "Sec. III-C showed that the controller must add damping" - It showed it's marginally stable. Nothing about damping.
31. "from the nonlinear model and prove it globally stable" - We have never done this in class. 
32. "..et its speed and damping" - Be more precise
33. "chosen stiffness," - Define
34. "the function V" - Define here not in the proof
35. " First, the proof is un
changed if D is replaced by a symmetric matrix function
D(θ) whose eigenvalues are bounded below by a positive
constant" - why does this matter
36. "...and let Ad, Bd be the open-loop lineariza..." - Same as A and B_lin from before?
37. " Linearizing the law (6" - What does linearizing the controller dynamics tell us? Why not just linearize the nonlinear closed-loop?
38. "s lightly damped and dominates
the response" - not precise enough
39. V. DAMPING DESIGN - This whole section seems tangential to the course material.
40. " K = kI and D = dI, " - These are not scalars. They are matrices
41. 1.30 s−1. - what is this?
42. "e two separate simulations, run from the same initial state
with the same target and the same external torque:
• nonlinear: the full equations of motion (3), with the
impedance law (6) evaluated from the simulated state
at every step, i.e., the closed loop (7). This stands in
for the real arm.
• linearized: the linear model (12), with Acl evaluated at
the target θd. This is the model the gains are designed
with" - It's not clear to me how you are doing the different simulations? Are you just simulating the linearization?
43. "Global stability. To test Proposition 1 away f" - Proposition 1 was stated for the nonlinear system though. So why does the "linear regime" matter here?
44. " We assumed both angles and velocities are measured without noise." - C matrix in linearization says otherwise.
