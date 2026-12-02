# Plan B Round 9 — Full LaTeX & Key Table Source Bundle


## FILE: `main_or.tex`
```latex
\pdfminorversion=7
\documentclass[opre,dblanonrev]{informs4}

\RequirePackage{newtxtext}
\RequirePackage{newtxmath}
\RequirePackage{bm}
\RequirePackage{endnotes}

\OneAndAHalfSpacedXI

\usepackage{mathtools}
\usepackage{graphicx}
\usepackage{array}
\usepackage{booktabs}
\usepackage{multirow}
\usepackage{microtype}
\usepackage{placeins}
\usepackage{natbib}
\bibpunct[, ]{(}{)}{,}{a}{}{,}
\def\bibfont{\small}
\def\bibsep{1.8pt}
\def\bibhang{24pt}
\def\newblock{\ }
\def\BIBand{and}
\usepackage[hidelinks,hypertexnames=false]{hyperref}

\EquationsNumberedThrough
\TheoremsNumberedThrough
\ECRepeatTheorems

\setlength{\emergencystretch}{2em}

\newcommand{\E}{\mathbb{E}}
\newcommand{\Prob}{\mathbb{P}}
\newcommand{\Var}{\operatorname{Var}}
\newcommand{\cX}{\mathcal{X}}
\newcommand{\cT}{\mathcal{T}}
\newcommand{\cI}{\mathcal{I}}
\newcommand{\R}{\mathbb{R}}
\newcommand{\calL}{\mathcal{L}}

\input{macros_autogen}

\makeatletter
\setlength{\@fptop}{0pt}
\setlength{\@fpsep}{14pt}
\makeatother

\MANUSCRIPTNO{}
\RUNAUTHOR{Authors' names blinded for peer review}
\RUNTITLE{Certification-Aligned Search}
\TITLE{Certification-Aligned Search for Chance-Constrained Simulation Optimization}
\ARTICLEAUTHORS{\AUTHOR{Authors omitted for double-anonymous peer review}}

\ABSTRACT{A policy at a 5\% violation boundary passes a 112-draw one-violation certification test with probability 0.022, so chance-constrained search rules valuing latent feasibility refine nominees likely to fail deployment. We develop \emph{certification-aligned search}, combining zero-leakage public summaries, pass-power search backends---archive-free Certification-Aligned Thompson Sampling (\texttt{CA-TS}) and multi-slot Cascade Knowledge Gradient (\texttt{Cascade KG})---and exact binomial multi-slot certification. Analytically, we establish (i)~strict log-concavity of binomial pass power, an interior $\Theta(\sqrt{\log(K)/K})$ safety back-off, and $\Omega(1)$ regret for $O(K^{-1/2})$ boundary sequences on smooth frontiers; (ii)~a finite-budget threshold and asymptotic dominance of unguarded two-slot cascades over primary-only testing; (iii)~almost-sure finite-menu consistency of idealized \texttt{Cascade KG} and single-draw \texttt{CA-TS}; and (iv)~verification-law familywise error control under pathwise curtailment. Across 86 tasks, \texttt{Cascade KG} saves 0.159 standard deviations (SD) over marginal KG (Holm $p=0.017$); \texttt{CA-TS} differs by $+0.012$ SD ($p=0.830$, $1.8$--$4.3\times$ faster). Three-slot certification beats equal-budget single-slot controls on fair frozen re-nominations ($+0.119$ SD at 389 calls, $p=0.001$) and safeguarded co-design ($+0.202$ SD, $p=0.001$). On 24 facility networks, \texttt{Cascade KG} beats single-slot lookahead under warm ($+0.074$, Holm $p=0.020$) and cold ($+0.075$, $p=0.001$) backbones.}

\KEYWORDS{simulation optimization; chance constraints; knowledge gradient; certification; ranking and selection}
\SUBJECTCLASS{Simulation: efficiency and statistical analysis; Programming: stochastic, chance-constrained.}
\AREAOFREVIEW{Simulation}

\begin{document}
\maketitle

\input{sections/01_introduction}
\input{sections/02_literature}
\input{sections/03_problem_and_legacy_logs}
\input{sections/04_tempered_hvd_vkg}
\input{sections/05_theory}
\input{sections/06_experimental_design}
\input{sections/07_results}
\input{sections/08_conclusion}

\paragraph{Acknowledgments.}
Generative AI tools (Gemini, ChatGPT, and Codex) assisted with code refactoring, Lean proof scripting, and manuscript editing. The authors verified all analytical proofs, simulation implementations, and reported numerical results and take full responsibility for the manuscript.

\paragraph{Data and code availability.}
The anonymous supplement (\texttt{code\_and\_data.zip}) provides simulation benchmarks, Python implementations of all compared procedures, seven frozen source priors, Lean~4.31.0 formalizations, run-level ledgers, and deterministic table and figure builders (Companion Section~\ref*{ec:provenance}).

\FloatBarrier
\clearpage
\bibliographystyle{informs2014}
\bibliography{references_v2}

\clearpage
\begingroup
\setlength{\floatsep}{6pt}
\setlength{\textfloatsep}{6pt}
\setlength{\intextsep}{6pt}
\renewcommand{\topfraction}{0.96}
\renewcommand{\bottomfraction}{0.96}
\renewcommand{\textfraction}{0.03}
\renewcommand{\floatpagefraction}{0.88}
\section*{Tables}
\begin{table}[!htbp]\centering\scriptsize
\caption{Decision roadmap (`Comparator $-$ \texttt{Cascade KG}', $>0$ favors \texttt{Cascade KG}; 86-task contrasts over 172 streams in within-domain status-quo SD, facility contrasts in installation-cost units).}\label{tab:rq_roadmap}
\renewcommand{\arraystretch}{0.88}
\begin{tabular}{@{}>{\raggedright\arraybackslash}p{.19\linewidth}>{\raggedright\arraybackslash}p{.23\linewidth}p{.53\linewidth}@{}}\toprule
Decision & Comparator and population & Paired result and interpretation \\\midrule
Anticipate certification during search & Marginal KG, 86 tasks & $+0.159$ SD, Holm $p=0.017$. Median-power cap ($0.0149$) recovers $+0.125$ SD ($+0.034$ SD vs.\ \texttt{Cascade KG}, $p=0.484$); critical-rate cap ($1/112$) overshoots ($+0.116$ SD, $p=0.045$).\\
Choose lightweight vs.\ lookahead backend & \texttt{CA-TS} and \texttt{Latent NEI}, 86 tasks & \texttt{CA-TS}: $+0.012$ SD $[-0.101,0.126]$, $p=0.830$ ($1.8$--$4.3\times$ faster; leads Traffic $41/48$ vs.\ $35/48$); warm \texttt{Latent NEI}: $+0.099$ SD $[-0.005,0.202]$, $p=0.061$ ($42$ NEI / $41$ Cascade / $3$ ties; $2.4\times$ faster, trails Traffic $30/48$).\\
Plan for backup nominations & Single-slot KG, 24 facility networks & Warm: $+0.0737$ $[0.0227,0.1248]$, Holm $p=0.020$; cold target-only: $+0.0749$ $[0.0334,0.1164]$, raw $p=0.001$ (interaction $-0.0012$, $p=0.969$; cold \texttt{Cascade KG} $2.680$ vs.\ \texttt{CA-TS} $2.683$, $p=0.921$, $24.2$ vs.\ $7.1$\,s).\\
Split budget across backup slots & Full-error single slot, 86 tasks (172 streams) & Cascade ($389.1$ fixed / $342.0$ curtailed calls, $155/172$ certified) beats fair frozen re-nominations at $K{=}253,260$ ($+0.119,+0.084$ SD, $p\le 0.007$), safeguarded co-design ($+0.202,+0.169$ SD, $p\le 0.003$), and the $K{=}380$ cap ($+0.070$ SD, $p=0.017$).\\
Match binary-indicator likelihood & Model~B Probit-GP vs.\ Gaussian link, \texttt{SimOpt} (8 streams) & Probit-GP \texttt{CA-TS} ($734.31$, $7/8$ certified, $7/0/1$ W/L/T) and \texttt{Cascade KG} ($734.86$, $8/8$ certified, $8/0/0$ W/L/T) lower cost by $163$--$165$ units ($p\le 0.0013$).\\
\bottomrule\end{tabular}\end{table}

\begin{table}[!htbp]\centering\scriptsize
\caption{Scope and design mechanisms across adjacent simulation-optimization and risk-control streams.}\label{tab:lit_positioning}
\renewcommand{\arraystretch}{0.86}
\setlength{\tabcolsep}{3.0pt}
\begin{tabular}{@{}p{.36\textwidth}cccc@{}}\toprule
Literature stream & High-$d$ & Upstream & Multi-candidate & Search \\
 & interface & feasibility target & test stage & backends \\\midrule
Unconstrained KG \& BAI \citep{scott2011correlated,russo2020simple,pearce2022bayesian} & Cont.\ / discrete & Unconstrained & None & KG / Top-Two TS \\
Constrained BO \& cKG \citep{letham2019constrained,ungredda2024bayesian} & Low-$d$ GP & Latent $\Prob(p_t(x)\le\alpha)$ & None & Single-slot EI / cKG \\
High-$d$ SK \& BO \citep{eriksson2021scalable,ding2024sample,wang2025gaussian} & Sparse SK / TR & Latent / unconstr. & None & SK / TR-TS / GP-RS \\
Clean-up, CCSB \& LTT \citep{boesel2003using,hong2015chance,angelopoulos2025learn} & Pre-specified set & Fixed / exogenous & Post-hoc IZ / FWER & Fixed-set allocation \\
\textbf{This paper (\texttt{CA-TS} / \texttt{Cascade KG})} & \textbf{Public $\psi$ ($d\le 336$)} & \textbf{Power $F_{K,k^\star}(P(x))$} & \textbf{Cascade + guard} & \textbf{Single-draw TS \& KG} \\
\bottomrule\end{tabular}
\end{table}

\input{tables/table_prospective_main}
\input{tables/table_prospective_contrasts}
\input{tables/table_decision_factor}
\input{tables/table_equal_budget_terminal}
\input{tables/table_decision_price}
\input{tables/table_native_facility}
\FloatBarrier
\endgroup

\clearpage
\input{sections/09_electronic_companion}

\end{document}

```


## FILE: `sections/01_introduction.tex`
```latex
\section{Introduction}\label{sec:intro}

Consider a planner who can simulate 68 two-replication batches before nominating an operational policy---such as an inventory replenishment rule or arterial signal plan---that may enter service only if an independent certification test finds at most one constraint violation in 112 new replications. At the permitted violation rate of 5\%, a policy on the feasibility boundary passes this test with probability 0.022. An acquisition rule that values a candidate chiefly for its probability of lying on the feasible side of the boundary can therefore spend the search budget refining a policy almost certain to fail verification.

Each search query has two distinct roles. It sharpens posterior beliefs over policies already evaluated, and it makes the queried policy eligible for terminal nomination. A useful query may uncover a slightly safer backup that passes verification when a cheaper aggressive policy fails; alternatively, a revisit may resolve which of two eligible policies deserves the primary test slot. These decisions precede certification because fresh replications must be reserved for statistically valid deployment tests \citep{boesel2003using,angelopoulos2025learn}.

We develop a unified \emph{certification-aligned search} framework around three decoupled layers: (i)~a zero-leakage public operational summary mapping variable-dimensional policies into utilization, slack, and exposure coordinates; (ii)~two search backends embedding finite-sample test pass power---archive-free \emph{Certification-Aligned Thompson Sampling} (\texttt{CA-TS}) and multi-slot \emph{Cascade Knowledge Gradient} (\texttt{Cascade KG}), with optional archive transfer; and (iii)~an independent multi-slot certification contract with verification-law familywise error control and pathwise curtailment. Separating these layers isolates how representation, test-power alignment, multi-slot verification, and archives affect deployed cost.

\paragraph{Contributions.}
\begin{enumerate}
\item \emph{Mathematical theory of certification-aligned search (Section~\ref{sec:theory}).} We prove strict log-concavity of binomial pass power for every nontrivial test, characterize the $\Theta(\sqrt{\log(K)/K})$ safety back-off and irreducible \emph{price of finite-sample certification} on smooth cost--risk frontiers, and show that $O(K^{-1/2})$ boundary sequences incur $\Omega(1)$ deployment regret (Theorem~\ref{thm:cert_price}). We derive an exact finite-budget criterion and asymptotic dominance of an unguarded two-slot cascade over primary-only testing under epistemic boundary risk (Theorem~\ref{thm:cascade_vs_single}), prove almost-sure finite-menu consistency of idealized unscreened \texttt{Cascade KG} and single-draw \texttt{CA-TS} (Theorem~\ref{thm:consistency}), and verify distribution-free verification-law familywise error control under pathwise curtailment (Theorem~\ref{thm:vkg_safety}).
\item \emph{Lightweight and multi-slot search backends under a shared summary (Sections~\ref{sec:model} and~\ref{sec:independent_results}).} Across 86 four-domain tasks, \texttt{Cascade KG} lowers deployed cost by $0.159$ within-domain standard deviations (SD) over nominal marginal KG (Holm $p=0.017$); tightening marginal KG to the 50\%-power median ($0.0149$) recovers an estimated 79\% of this gap ($p=0.484$ vs.\ \texttt{Cascade KG}), whereas tightening to $1/112$ overshoots ($+0.116$ SD, $p=0.045$). Archive-free \texttt{CA-TS} yields no resolved pooled gap ($+0.012$ SD, $[-0.101, 0.126]$, $p=0.830$) at $1.8$--$4.3\times$ lower runtime, trading warm Staffing gains for higher Traffic certification ($41/48$ vs.\ $35/48$), while warm-stack \texttt{Latent NEI} is likewise competitive and faster ($+0.099$ SD, $p=0.061$) yet certifies fewer Traffic runs ($30/48$). On 24 joint-stockout facility networks under a shared three-slot verifier, \texttt{Cascade KG} outperforms single-slot lookahead under both warm ($+0.0737$, Holm $p=0.020$) and cold ($+0.0749$, $p=0.001$) backbones while median-power tightening fails to close the gap ($+0.0875$, Holm $p=0.001$).
\item \emph{Equal-budget multi-slot verification (Section~\ref{sec:contract_gates_results}).} Across 86 tasks (172 streams), three-slot certification outperforms full-$\delta$ single-slot testing on fair frozen re-nominations ($a_0 \ge 0.55$, no backup discounting) at $K=253$ ($+0.119$ SD, $p=0.001$) and $K=260$ ($+0.084$ SD, $p=0.007$), safeguarded co-designed single-slot KG ($+0.202, +0.169$ SD, $p\le 0.003$; Inventory $K=260$ unresolved at $-0.027$ SD), and the $K=380$ cap ($+0.070$ SD, $p=0.017$). Unguarded backup rescue retains $+0.105$ SD over fair $K=253$ testing ($p=0.005$) in $84.7$ fewer mean calls ($304.3$ vs.\ $389.0$).
\end{enumerate}

Table~\ref{tab:rq_roadmap} organizes our empirical evaluation around five operational design questions; Section~\ref{sec:matched_results} further separates initialization, archive-prior, and acquisition effects in staffing.

```


## FILE: `sections/02_literature.tex`
```latex
\section{Related Work}\label{sec:lit}

This paper sits at the intersection of four simulation-optimization literatures: Bayesian value-of-information search, constrained ranking and selection with post-hoc risk certification, heteroscedastic and multi-task metamodeling, and high-dimensional representation design. Table~\ref{tab:lit_positioning} summarizes how certification-aligned search differs from each stream.

\paragraph{Knowledge gradient, posterior sampling, and constrained Bayesian optimization.}
The knowledge gradient (KG) values a candidate simulation by the expected one-step improvement in the terminal decision \citep{frazier2008knowledge,frazier2009correlated}, including continuous formulations approximating lookahead over sampled designs while optimizing the terminal posterior mean globally \citep{scott2011correlated} or coupling replications via common random numbers \citep{pearce2022bayesian}. Gaussian process surrogates also guide lower-bounded continuous random search to balance exploration, exploitation, and estimation \citep{wang2025gaussian}. For unconstrained best-arm identification, \citet{russo2020simple} showed that standard single-draw Thompson Sampling concentrates asymptotic effort on the empirical leader ($N_n(x^\star)/n \to 1$), yielding a suboptimal identification exponent, and introduced Top-Two posterior sampling ($N_n(x^\star)/n \to \beta \in (0,1)$) to sustain challenger exploration. In constrained settings, Bayesian optimization and constrained KG weight objective improvement relative to an infeasibility payoff by latent feasibility probability \citep{gelbart2014bayesian,gardner2014bayesian,letham2019constrained,ungredda2024bayesian}; adapting this rule to abstention yields $(J_{\mathrm{ref}} - \mu_f(x))_+\Prob(p_t(x)\le\alpha \mid \mathcal{F}_n)$ (under Gaussian margin $G(x)$ with within-policy variance $\bar v_g(x)$, $\Prob(G(x)\le\sqrt{\bar v_g(x)}\Phi^{-1}(\alpha)\mid\mathcal{F}_n)$). These rules target latent $\{p_t(x)\le\alpha\}$ without modeling downstream certification or dynamic admission into $\mathcal{D}_{n+1}$. When deployment requires passing a fresh finite-sample test, latent feasibility and operational pass probability $F_{K_0,k_0^\star}(p_t(x))$ diverge sharply near the boundary (Theorem~\ref{thm:cert_price}). We replace latent feasibility by finite-sample pass power, status-quo fallback payoff, and evaluated-menu admission inside both a one-draw-per-query backend (\texttt{CA-TS}) and an ordered multi-slot lookahead backend (\texttt{Cascade KG}).

\paragraph{Ranking and selection, clean-up, and finite-sample risk control.}
Classical ranking and selection (R\&S) separates exploratory search from a statistically valid terminal selection stage on fresh replications \citep{koenig1985procedure,nelson2001simple,boesel2003using}; \citet{boesel2003using} formalized clean-up procedures applying subset selection and indifference-zone R\&S across visited designs. Subsequent work extended R\&S to feasibility determination, multiple stochastic constraints, asymptotic allocation, chance-constrained selection of the best (CCSB), and gaps between nominal and attained first-stage selection error on a pre-specified finite set \citep{szechtman2008feasibility,batur2010finding,andradottir2010fully,hunter2013optimal,healey2014selection,hong2015chance,fan2025first}. Learn Then Test (LTT; \citealp{angelopoulos2025learn}) casts post-hoc finite-sample risk certification over candidate configurations as familywise-error-controlled multiple testing. Our terminal contract inherits exact finite-sample FWER control via binomial tests \citep{clopper1934use} with deterministic fixed-block curtailment alongside sequential testing \citep{wald1945sequential} (Theorem~\ref{thm:vkg_safety}). Whereas clean-up, CCSB, and LTT treat candidate generation as fixed or exogenous, each upstream query here can both sharpen beliefs and admit a new system into $\mathcal{D}_{n+1}$ (Section~\ref{sec:nominator} and Theorem~\ref{thm:consistency}), and we characterize when multi-slot verification outperforms single-slot testing (Theorem~\ref{thm:cascade_vs_single}).

\paragraph{Heteroscedastic metamodeling, operational summaries, and transfer.}
Stochastic kriging and heteroscedastic Gaussian processes leverage within-design replications to model policy-dependent simulation noise separately from response-surface uncertainty, including sparse-grid designs for high-dimensional inputs \citep{ankenman2010stochastic,binois2018practical,ding2024sample}. Multi-task and archive-based Bayesian optimizers borrow strength across related tasks via coregionalization, discrepancy models, ranking-weighted ensembles, or pre-trained GP priors \citep{swersky2013multi,poloczek2017multi,feurer2018scalable,wang2024pretrained}, whereas domain-agnostic high-dimensional optimizers rely on local trust regions or sparse axis-aligned subspaces \citep{eriksson2019scalable,eriksson2021high,eriksson2021scalable}. Our framework separates representation from acquisition: a zero-leakage public operational summary maps variable-dimension policies ($d_k \in [18, 336]$) into a compact feature space shared across target-only, archive-informed, and external baselines, enabling crossed comparisons of input representation and query rule alongside multi-slot verification and optional archive transfer.

```


## FILE: `sections/03_problem_and_legacy_logs.tex`
```latex
\section{Decision problem and information available before search}\label{sec:prior}

\subsection{Search, nomination and certification}\label{sec:domain_invariant_psi}

Consider an unseen target simulation-optimization task $t$ that optimizes $h_t \ge 1$ control channels over a horizon or network size $H_t$ on $\cX_t = [0,1]^{d_t}$. Simulating a candidate policy $x \in \cX_t$ for $r \ge 1$ independent replications under the unknown shock law $\mathbb{Q}_t$ yields paired observations
\begin{equation}\label{eq:obs_model}
  Y_{t,f,\ell}(x) = J_t(x) + \varepsilon_{t,f,\ell}(x),
  \qquad
  Y_{t,g,\ell}(x) = g_t(x) + \varepsilon_{t,g,\ell}(x)
  \qquad (\ell = 1,\dots,r),
\end{equation}
with $\E[\varepsilon_{t,c,\ell}(x)] = 0$, state-dependent variances $v_{t,c}(x) = \Var_{\mathbb{Q}_t}(Y_{t,c,\ell}(x))$ ($c \in \{f, g\}$), and violation probability $p_t(x) \coloneqq \Prob_{\mathbb{Q}_t}(Y_{t,g,\ell}(x) > 0)$, where $Y_{t,g,\ell}(x)$ is centered at the operational threshold $\tau_t$ (or equals $I_{t,\ell}(x) - \alpha$ when the simulator outputs only binary violation indicators $I_{t,\ell}(x) \in \{0,1\}$). On target task $t$, we seek
\begin{equation}\label{eq:main_ccp}
  \min_{x \in \cX_t} \; J_t(x)
  \qquad \text{subject to} \qquad p_t(x) \le \alpha
\end{equation}
at target risk level $\alpha \in (0, 1)$ ($\alpha = 0.05$ in our experiments). Each target task provides a status-quo policy $x_t^{\mathrm{sq}} \in \cX_t$, paid search budget $B_{\mathrm{search}} = (N_0 + N)m_{\mathrm{batch}}$ ($N_0 = 8$, $m_{\mathrm{batch}} = 2$), and independent terminal verification cap $B_{\mathrm{ver}}$. Freezing search history $\mathcal{F}_N$ over evaluated policies $\mathcal{D}_N \subset \cX_t$, the certification procedure \citep{boesel2003using} returns either a certified deployment ($C$, deploying $\hat{x}_t \in \mathcal{D}_N$) or abstention ($C^c$, $\hat{x}_t = \varnothing$). Restricting terminal nomination to previously simulated policies $\mathcal{D}_N$ reflects change-control governance and avoids nominating unvisited points with zero replication variance information ($r_i = 0$; compare \citealp{scott2011correlated}, who approximate continuous KG over sampled designs while optimizing the terminal mean globally); Section~\ref{sec:results} tests relaxing $\hat{x}_t \in \mathcal{D}_N$ directly on frozen terminal states.

Operating $X_t^{\mathrm{op}} = \hat{x}_t$ on $C$ and $X_t^{\mathrm{op}} = x_t^{\mathrm{sq}}$ on $C^c$ incurs the following deployed cost
\begin{equation}\label{eq:sq_loss}
  \calL_{\mathrm{SQ}}(C, \hat{x}_t) \coloneqq J_t(X_t^{\mathrm{op}}) =
  \begin{cases}
    J_t(\hat{x}_t), & \text{if certified } (C), \\
    J_t(x_t^{\mathrm{sq}}), & \text{if abstained } (C^c).
  \end{cases}
\end{equation}
Under verification law $\mathbb{Q}_t^{\mathrm{ver}}$, conditional unsafe-operation risk decomposes into false certification and retained status-quo non-compliance:
\begin{equation}\label{eq:unsafe_operation}
  \Prob\big(p_t^{\mathrm{ver}}(X_t^{\mathrm{op}}) > \alpha \,\big|\, \mathcal{F}_N\big)
  = \Prob\big(C \cap \{p_t^{\mathrm{ver}}(\hat{x}_t) > \alpha\} \,\big|\, \mathcal{F}_N\big)
  + \mathbb{I}\{p_t^{\mathrm{ver}}(x_t^{\mathrm{sq}}) > \alpha\}\,\Prob(C^c \mid \mathcal{F}_N).
\end{equation}
Theorem~\ref{thm:vkg_safety} bounds the first term by $\delta = 0.05$. Abstention retains any status-quo non-compliance (as in traffic), and verification-law certification need not transfer across shifted historical blocks. Alongside $\calL_{\mathrm{SQ}}$, we evaluate $\calL_{10\%} = J_t(\hat{x}_t)\mathbb{I}_C + 1.10 J_t(x_t^{\mathrm{sq}})\mathbb{I}_{C^c}$, compliance-penalized loss $\calL_{\mathrm{comp}}(X_t^{\mathrm{op}}; \rho_{\rm pen}) = J_t(X_t^{\mathrm{op}}) + \rho_{\rm pen}|J_t(x_t^{\mathrm{sq}})|\max\{p_t(X_t^{\mathrm{op}}) - \alpha, 0\}$ ($\rho_{\rm pen} \in \{1, 2, 5, 10\}$), and gain ratios relative to an audited $400$-candidate reference (\texttt{Ref-400}).

\paragraph{Constructing a zero-leakage public summary.}
On a new domain, $\psi(x)$ uses only pre-simulation planning inputs (unit definitions, horizons, published forecasts, and nominal balance equations) to form dimensionless utilization, slack, and tail-exposure ratios across load regimes (or policy levels, dispersion, neighboring differences, and load groups $\psi^{\mathrm{generic}}(x)$ when no nominal balance model exists). Freezing the feature map and scaling rule before target simulation prevents outcome leakage while making explicit when public features determine expected cost (as in facility installation) or aggregate distinct failure modes; Section~\ref{sec:matched_results} quantifies sensitivity against raw-input and same-summary target-only controls.

\paragraph{Example and feature map.}
Prior to paid simulation on any task $k$ (source or target), the learner observes only public planning inputs $\cI_k^{\mathrm{pub}}$ (published forecasts, capacities, cost rates, or phase bounds)---never private shock laws $\mathbb{Q}_k$. Deterministic rollout of $x \in [0,1]^{d_k}$ under $\cI_k^{\mathrm{pub}}$ yields exposure bundle
\begin{equation}\label{eq:nominal_exposure}
  x \in [0,1]^{d_k} \;\longmapsto\; \cT_k^{\mathrm{nom}}(x) \;\longmapsto\;
  \Xi_k(x) = \big(\psi(x),\, A_{\mathrm{local}}(x),\, N_{\mathrm{shared}}(x)\big) \in \R^{\PsiDim} \times \R_+^{4} \times \R_+^{3},
\end{equation}
combining normalized operational ratios $\psi(x) \in \R^{\PsiDim}$ with local and forecast-tertile volatility bases $(A_{\mathrm{local}}(x), N_{\mathrm{shared}}(x))$. For dual-sourcing inventory ($d_k = 2 H_k$, forecast $\hat{d}_{1:H_k}$ with total $D_{\mathrm{tot}} = \sum_{h=1}^{H_k}\hat{d}_h$, normalized profile $\tilde{d}_h = H_k\hat{d}_h/D_{\mathrm{tot}}$, empirical tertiles $\mathcal{R}_{1:3}$, capacity $u_{\max}$, initial stock $I_0 \in [0,u_{\max}]$ and pipeline $P_0 = 0$, nominal yield $\bar{\eta} = 0.90$, expedited cap $u_{\exp} = 0.35 u_{\max}$, targets $S_h^{\mathrm{reg}} = (0.10 + 0.85 x_{2h-1}) u_{\max}$ and $S_h^{\mathrm{exp}} = 0.70 x_{2h} S_h^{\mathrm{reg}}$), deterministic rollout updates ($h = 1,\dots,H_k$):
\begin{equation}\label{eq:inv_nominal_recursion}
  \begin{aligned}
    a_h^{\mathrm{pre}} &= \min\{u_{\max},\, I_{h-1} + \bar{\eta} P_{h-1}\}, \quad
    q_h^{\mathrm{exp}} = \min\{\max\{S_h^{\mathrm{exp}} - a_h^{\mathrm{pre}},\, 0\},\, u_{\exp}\}, \\
    a_h &= \min\{u_{\max},\, a_h^{\mathrm{pre}} + q_h^{\mathrm{exp}}\}, \quad
    s_h = \max\{\hat{d}_h - a_h,\, 0\}, \quad
    I_h = \max\{a_h - \hat{d}_h,\, 0\}, \\
    q_h^{\mathrm{reg}} &= \max\{\min\{S_h^{\mathrm{reg}} - I_h,\, u_{\max} - I_h\},\, 0\}, \quad
    P_h = q_h^{\mathrm{reg}}.
  \end{aligned}
\end{equation}
The buffer $b_h = I_h / \max\{\hat{d}_h, 10^{-6}\}$ and lean exposure $\ell_h = \exp(-1.5 b_h)$ enter $\Xi_k(x)$ (Companion Table~\ref*{tab:psi_inventory} and Section~\ref*{ec:psi_specs}, with staffing, grid, traffic, \texttt{SimOpt} facility sizing, and tandem queueing--newsvendor specifications). Each simulated batch records sample means $\bar{Y}_{k,c}(x)$, centered sums of squares $S_{k,c}^2(x) = \sum_{\ell=1}^r (Y_{k,c,\ell}(x) - \bar{Y}_{k,c}(x))^2$, and violation counts $V_k(x)$, merging revisits via parallel updates.

\subsection{Optional archive model}
When $M_{\mathrm{src}}$ historical optimization logs from related tasks $m \in \{1,\dots,M_{\mathrm{src}}\}$ (possibly with different dimensions $d_m \neq d_t$ across horizons, facility counts, or subnetworks) are available, every archived and target policy maps through the same public exposure bundle~\eqref{eq:nominal_exposure}:
\[
\begin{gathered}
\left.
\begin{array}{@{}l@{\;\longrightarrow\;}l@{}}
 \psi+\text{target records} & \text{target response features}\\
 \psi+\text{archive} & \text{active basis and source coefficient prior}\\
 (A_{\mathrm{local}},N_{\mathrm{shared}})+\text{replicates} & \text{within-policy variance model}
\end{array}
\right\}\;\text{posterior}\\[2pt]
 \text{posterior cost and test power}\;\longrightarrow\;
 \text{query or nomination}\;\longrightarrow\;\text{fresh certification at deployment}.
\end{gathered}
\]
The archive model retains eight active smooth modes plus an intercept, uses its cross-task coefficient covariance to share information across policies, and extracts feasible discrete cosine transform (DCT) templates for warm initialization and proposals, while downweighting densely sampled archive clusters on observed support. The archive-free backend (\texttt{CA-TS}) uses only public planning inputs and target replications. Section~\ref{sec:model} specifies online adaptive shrinkage and template release; complete prior-fitting and posterior equations appear in Electronic Companion Sections~\ref*{ec:posterior_spec} and~\ref*{ec:archive_fit}.

```


## FILE: `sections/04_tempered_hvd_vkg.tex`
```latex
\section{Certification-Aligned Search Framework}\label{sec:model}\label{sec:vkg}

Because deployment requires passing an independent certification test over policies visited during search ($\mathcal{D}_N$), each query both sharpens beliefs on $\mathcal{D}_n$ and can admit a new primary or backup into $\mathcal{D}_{n+1}$. We specify the certification contract and working utility first, followed by lightweight \texttt{CA-TS}, multi-slot \texttt{Cascade KG}, and an optional archive-prior extension.

\subsection{Certification contract, generalized risk link, and multi-slot utility}

For verification slot $i \in \{0,\dots,L-1\}$, let $K_i \ge 1$ be the fresh replication budget and $\delta_i \in (0,1)$ its share of the familywise error cap $\delta = \sum_{i=0}^{L-1}\delta_i$. Write $F_{K,k}(u) = \Prob\{\mathrm{Bin}(K,u) \le k\}$ with $F_{K,-1}(u) \equiv 0$. The exact binomial critical count is
\[
 k_i^\star = \max\big(\{-1\} \cup \{k \in \{0,\dots,K_i\} : F_{K_i,k}(\alpha) \le \delta_i\}\big).
\]
On fresh verification replications from $\mathbb{Q}_t^{\mathrm{ver}}$, slot $i$ passes (event $A_i$) when at most $k_i^\star$ replications violate the constraint ($Y_{t,g,\ell}(x_i) > 0$). For a nominated list $S = (x_0,\dots,x_{L-1})$ of distinct evaluated policies ($L \le 3$), error shares are $\delta(1)$, $\delta(.625,.375)$, or $\delta(.50,.30,.20)$ for $L=1,2,3$. At $\alpha=\delta=0.05$ and $k_i^\star=1$, the minimal valid sample counts are $(110,121,130)$; our main experiments use the slightly conservative contract $(K_0,K_1,K_2)=(112,128,140)$ (per-slot boundary pass probabilities $0.0221, 0.0109, 0.0064$, summing to $0.0393 \le 0.05$).

Without a guard, the operator deploys the first passing policy in $S$, or falls back to the status quo $x_t^{\mathrm{sq}}$ if all slots fail. A guard is active only when slot~1 holds the empirical comparison policy defined in Section~\ref{sec:nominator}. Under an active guard, both slots~0 and~1 are evaluated: if exactly one passes, it is deployed; if both pass, the one with lower verification-block mean objective is deployed (breaking ties in favor of slot~0); if neither passes, slot~2 is tested if present and deployed upon passing, otherwise $x_t^{\mathrm{sq}}$ remains in service.

During search, letting $P(x) \in [0,1]$ denote the posterior random violation probability (distinguished from the true deterministic risk $p_t(x)$ in Section~\ref{sec:domain_invariant_psi} and probability measure $\Prob$), the predicted slot-$i$ pass probability is
\begin{equation}\label{eq:gate_link}
 \pi_i(x) = F_{K_i, k_i^\star}\big(P(x)\big),
 \qquad
 a_i(x) = \E\big[\pi_i(x) \mid \mathcal{F}_n\big].
\end{equation}
This formulation is agnostic to the observation link. When the simulator outputs binary violation indicators $I_\ell(x) \in \{0,1\}$, a direct binomial likelihood yields a conjugate Beta--Binomial posterior (Model~B of Theorem~\ref{thm:consistency}) or a correlated Laplace Probit-GP posterior (Section~\ref{sec:native_sensitivity}). In our continuous-margin experiments, let $\hat v_c(x)$ denote the nonnegative least squares (NNLS) within-policy variance fit ($c \in \{f,g\}$), $\bar v_g(x)$ its degrees-of-freedom-buffered counterpart, and $r_{\perp,g}(x) \ge 0$ a small diagonal residual floor ($10^{-10}$ in archive-release fits, where pruned archive modes enter the GP kernel directly, and $10^{-4}$ in target-only fits; Companion Sections~\ref*{ec:posterior_spec}--\ref*{ec:archive_fit}). The surrogate models $G(x) \sim N(\mu_g(x), s_g^2(x) + r_{\perp,g}(x)/4)$ with $P(x) = \Phi(G(x)/\sqrt{\bar v_g(x)})$, approximating $a_i(x)$ via nine Gauss--Hermite nodes. On skewed margins or binary indicators, this Gaussian link can misestimate tail risk even when first two moments are exact (Section~\ref{sec:native_sensitivity}); physical certification counts observed violations directly and requires no Gaussian assumption.

For any posterior and candidate list $S = (x_0,\dots,x_{L-1})$, let $d_i = \mu_f(x_t^{\mathrm{sq}}) - \mu_f(x_i)$ for occupied slots (zero if absent). Under independent objective and constraint heads, conditionally independent verification cost shocks and violation indicators across draws and heads given the latents, joint Gaussian latent draws within each head, and Gaussian verification-block sample-mean cost differences $\widehat\Delta \mid \Delta \sim N(\Delta, \hat v_f(x_0)/K_0 + \hat v_f(x_1)/K_1)$ for $\Delta = f(x_0) - f(x_1)$, the working expected deployment saving is
\begin{equation}\label{eq:working_cascade_utility}
 U(S) = d_0\E[\pi_0] + d_1\E[(1-\pi_0)\pi_1] + d_2\E[(1-\pi_0)(1-\pi_1)\pi_2]
        + \mathbf{1}_{\mathrm{guard}}\, h\,\E[\pi_0\pi_1],
 \qquad U(\varnothing)=0.
\end{equation}
Under an active guard, writing $D = \mu_f(x_0)-\mu_f(x_1)$, $v = \Var(f(x_0)-f(x_1))$, and $s^2 = v + \hat v_f(x_0)/K_0 + \hat v_f(x_1)/K_1$, integrating $h = \E[\Delta\mathbf{1}\{\widehat\Delta > 0\}]$ under the working Gaussian law of $(\Delta,\widehat\Delta)$ yields $h = D\Phi(D/s) + (v/s)\phi(D/s)$ for $s > 0$ and $h = \max\{D,0\}$ for $s = 0$, with standard normal density $\phi$ (used only in working acquisition; Theorem~\ref{thm:vkg_safety} requires neither Gaussian costs nor head independence). The expectations in~\eqref{eq:working_cascade_utility} retain posterior dependence among $\pi_0,\pi_1,\pi_2$.

\subsection{Nomination rule and two certification-aligned search backends}\label{sec:nominator}

\paragraph{Ordered nomination $\widehat S(E)$.}
Given an eligible evaluated set $E$, let $f_x = \mu_f(x)$, $s_E = \max\{\operatorname{sd}_E(f), 10^{-8}\}$, $u_x = (f_x - \min f)/\max\{\max f - \min f, s_E\}$, and $\epsilon = 10^{-4} s_E$. Let $J^{\mathrm{sq}}_n \coloneqq \tfrac12(\hat J_0^{\mathrm{sq}} + \mu_f(x_t^{\mathrm{sq}}))$ denote the pre-floor status-quo reference averaging the initial step-$0$ observed mean $\hat J_0^{\mathrm{sq}}$ and current posterior mean $\mu_f(x_t^{\mathrm{sq}})$, define the floored nomination reference $J = \max\{J^{\mathrm{sq}}_n, \min_E f + .20 s_E\}$ (falling back to $Q_{.85}(f) + .25 s_E$ if $J^{\mathrm{sq}}_n$ is unavailable), and set $J_{\mathrm{hi}} = \max\{J, Q_{.85}(f) + .25 s_E\}$. Using the three-slot pass powers $(a_0, a_1, a_2)$ prior to deduplication:
\begin{enumerate}
\item \emph{Backup ordering.} Sort $E$ by increasing $-a_2(x) + .02 u_x$; let $b$ be first and set $J_2 = J - a_2(b)(J - f_b)_+$.
\item \emph{Empirical comparison policy.} For $x \in E$ with $r$ replications and centered constraint sum of squares $S_g^2(x)$, let $v_x = \bar v_g(x)$, $w_x = \max\{.65 v_x, (S_g^2(x) + 2v_x)/(r+1)\}$, $e_x = (\bar Y_f(x) + f_x)/2$, and upper bound
\[
 b_x = \bar Y_g(x) + \Big[\Phi^{-1}(1-t) + .08\sqrt{\log(\max\{|E|,2\})/r}\Big]\sqrt{w_x},
 \quad
 t = \min\big\{\alpha, \max\{.006, (\max\{k_1^\star,0\}+.7)/K_1\}\big\}.
\]
Minimize $(e_x, b_x)$ lexicographically over zero-violation policies with $b_x \le 0$ and $a_1(x) \ge .55$ (falling back to minimizing $(b_x, e_x)$ over zero-violation policies, then over $E$). Call this policy $e$ and set $J_1 = J_2 - a_1(e)(J_2 - f_e)_+$.
\item \emph{Primary selection.} With $H = \{x \in E : a_0(x) \ge .55\}$, select the primary via the first applicable branch:
\[
\begin{array}{l@{\quad:\quad}l}
\exists x\in H: f_x < J_1-\epsilon & \arg\max_{x\in H:\, f_x < J_1-\epsilon} a_0(x)(J_1 - f_x),\\
\exists x\in H: f_x < J-\epsilon   & \arg\max_{x\in H:\, f_x < J-\epsilon} a_0(x)(J - f_x),\\
H \ne \varnothing                  & \arg\min_{x\in H} f_x,\\
\max_E a_0 \ge .10                 & \arg\max_{x\in E} a_0(x)(J_{\mathrm{hi}} - f_x)_+ \text{ (or }\arg\max_E a_0\text{ if all gains vanish)},\\
\text{otherwise}                   & \arg\max_{x\in E} [a_0(x) - .02 u_x].
\end{array}
\]
\end{enumerate}
Form $\widehat S(E)$ by taking the primary, then $e$ if distinct, then distinct policies in backup order up to three slots (five-decimal deduplication; tie-break and Model~B shortlist rules in Section~\ref*{ec:impl_details}). Running in $O(|E|\log|E|)$ via one backup sort without enumerating triples, $\widehat S(E)$ executes inside every \texttt{Cascade KG} fantasy rollout; Section~\ref{sec:theory} compares $\widehat S(\mathcal{D}_N)$ against restricted triple maximization of~\eqref{eq:working_cascade_utility} ($+0.013$ SD across 86 tasks, $p=0.594$).

\paragraph{Backend 1: Certification-Aligned Thompson Sampling (\texttt{CA-TS}).}
\texttt{CA-TS} instantiates certification alignment with no fantasy rollouts and no historical archive. Fitting a target-only GP and within-policy variance model on $\psi(x)$ over the same $160$-policy pool $\mathcal{C}_n$, it draws one joint Cholesky realization $(\tilde J, \tilde G)$ from the uninflated GP covariances, maps $\tilde G$ to sampled pass power $\tilde c(x) = F_{K_0,\max\{k_0^\star,0\}}(\Phi(\tilde G(x)/\sqrt{\bar v_g(x)+r_{\perp,g}(x)/4}))$, and maximizes realized primary saving over $\{\tilde c(x)\ge .50\}$ (fallback rules in Section~\ref*{ec:impl_details}). It shares the identical nomination $\widehat S(\mathcal{D}_N)$ and three-slot verifier while running $1.8$--$4.3\times$ faster in online wall time than multi-slot lookahead.

\begin{figure}[!t]
\phantomsection\label{fig:alg1}\label{alg:unified}%
\begin{minipage}{\linewidth}\small
\hrule height 0.9pt\vspace{3pt}
\noindent\textbf{Algorithm 1: Certification-Aligned Search (\texttt{CA-TS} and \texttt{Cascade KG})}\par\vspace{2pt}
\hrule height 0.4pt\vspace{3pt}
\textbf{Inputs:} Public summary $\Xi_t(x)$, status quo $x_t^{\mathrm{sq}}$, budget $(N_0, N, m_{\mathrm{batch}})$, contract $\{(K_i, \delta_i)\}_{i=0}^{L-1}$, backend $\in\{\texttt{CA-TS}, \texttt{Cascade KG}\}$, optional archive prior.\\
\textbf{1. Initialize:} Evaluate $N_0=8$ initial policies (including $x_t^{\mathrm{sq}}$; Section~\ref*{ec:impl_details}) with $m_{\mathrm{batch}}=2$ replications each to form $\mathcal{D}_0$.\\
\textbf{2. For} $n = 0, 1, \dots, N-1$ ($N=60$):
\begin{enumerate}\setlength{\itemsep}{1pt}\setlength{\topsep}{2pt}
  \item[(a)] Fit objective/constraint GPs on $\psi(x)$ and within-policy variance models on $(A_{\mathrm{local}}, N_{\mathrm{shared}})$ (or a Probit-GP / Beta--Binomial constraint model on binary violation indicators; applying optional archive shrinkage if enabled).
  \item[(b)] Form $160$-policy pool $\mathcal{C}_n$ (evaluated policies plus multi-scale DCT/local proposals; Section~\ref*{ec:impl_details}) and compute pass powers $a_i(x)$ via~\eqref{eq:gate_link}.
  \item[(c)] \textbf{If \texttt{CA-TS}:} draw one joint posterior sample $(\tilde J, \tilde P)$ on $\mathcal{C}_n$, set $\tilde c(x) = F_{K_0,\max\{k_0^\star,0\}}(\tilde P(x))$, and select $q_{n+1} \in \arg\max_{x \in \mathcal{C}_n : \tilde c(x)\ge .50,\, \tilde J(x) < \tilde J_{\mathrm{ref}}-\tilde\epsilon} \tilde c(x)(\tilde J_{\mathrm{ref}} - \tilde J(x))$ (or $\arg\max_{\mathcal{C}_n}\tilde c(x)(J^{\mathrm{sq}}_n - \tilde J(x))_+$ under Model~B Probit-GP; fallbacks in Section~\ref*{ec:impl_details}).
  \item[(d)] \textbf{If \texttt{Cascade KG}:} screen $\mathcal{C}_n$ to $\le 16$ contenders $\mathcal{K}_n$ via $S_{\mathrm{scr}}(q)$ in~\eqref{eq:stage_a_proxy}, evaluate $16$ Sobol fantasies $\times$ $128$ common inner draws for $V(q)$ in~\eqref{eq:eckg_score} (or exact $v_{\mathrm{new}} \in \{0,1,2\}$ count weighting under Probit-GP), and pick $q_{n+1} \in \arg\max_{q \in \mathcal{K}_n} V(q)$ (tiebreak fallback in Section~\ref*{ec:impl_details}).
  \item[(e)] Simulate $m_{\mathrm{batch}}=2$ replications at $q_{n+1}$ and merge sufficient statistics into $\mathcal{D}_{n+1} = \mathcal{D}_n \cup \{q_{n+1}\}$.
\end{enumerate}
\textbf{3. Nominate and certify:} Freeze $\mathcal{F}_N$, compute shortlist $S = \widehat S(\mathcal{D}_N)$, and execute independent binomial verification on fresh draws (with optional pathwise-equivalent sequential curtailment). Return certified $\hat x_t$ or abstain to $x_t^{\mathrm{sq}}$.
\vspace{3pt}\hrule height 0.9pt
\end{minipage}
\end{figure}

\paragraph{Backend 2: Single-Slot and Cascade Knowledge Gradient (\texttt{Cascade KG}).}
For one-step value-of-information search, let $s_f = \max\{\operatorname{sd}_{\mathcal{C}_n}(\mu_f), 10^{-8}\}$, $J_{\mathrm{ref}} = \max\{J^{\mathrm{sq}}_n, \min_{\mathcal{C}_n}\mu_f + .20 s_f\}$ (or $Q_{.85}(\mu_f)+.25 s_f$ if unavailable), and $u(x) = (J_{\mathrm{ref}} - \mu_f(x))_+ a_0(x)$. The single-slot rule scores $V_{\mathrm{single}}(q)$, the expected increase in $\max_x u(x)$ after a rank-one GP update \citep{frazier2009correlated,scott2011correlated} over up to $64$ targets from $\mathcal{C}_n$ maximizing $u(x)+.12 s_f\,a_0(x)(1-a_0(x))$ (whereas \texttt{Marginal KG} uses $\Pr\{G(x)\le\sqrt{\bar v_g(x)}\Phi^{-1}(\alpha)\}$ on cost-sorted targets; \texttt{Matched screen} fixes those targets). Over the $5\times 5$ outer Gauss--Hermite grid of $(f,g)$ innovations (with seven conditional inner nodes per constraint node), rescaling raw fantasy powers $\{z_\ell\}_{\ell=1}^5$ to $\{z'_\ell\}_{\ell=1}^5 \subset [0,1]$ preserves $\sum_{\ell=1}^5 w_\ell^{\mathrm{GH}} z'_\ell = a_0(x)$ (Section~\ref*{ec:impl_details}).

\texttt{Cascade KG} extends one-step lookahead to the active certification contract in two stages. First, letting $S^\star$ be $\widehat S(\mathcal{D}_n)$ if $U(\widehat S(\mathcal{D}_n))>0$ (else $\varnothing$), $J_c = \mu_f(x_t^{\mathrm{sq}}) - U(S^\star)$, and $u_c(x) = (J_c - \mu_f(x))_+ a_0(x)$, it scores every $q \in \mathcal{C}_n$ over the $25$ outer product nodes $j = (\ell_f,\ell_g)$ with weights $w_j = w_{\ell_f}^{\mathrm{GH}} w_{\ell_g}^{\mathrm{GH}}$ and post-update utilities $u_j(x) = (J_c - \mu_{f,\ell_f}(x))_+ z'_{\ell_g}(x)$, both referenced at $J_c$:
\begin{equation}\label{eq:stage_a_proxy}
 S_{\mathrm{scr}}(q) = \Big[\sum_j w_j \max_{x \in \mathcal{D}_n \cup \{q\}} u_j(x) - \max_{x \in \mathcal{D}_n} u_c(x)\Big]_+
        + .0016\,[\mu_f(x_t^{\mathrm{sq}}) - \mu_f(q)]_+ a_2(q).
\end{equation}
It appends the current shortlist policies, the single-slot and marginal-feasibility winners, up to six revisits, and up to eight new proposals ranked by $S_{\mathrm{scr}}(q)$, deduplicating in that priority order and truncating at $16$ contenders $\mathcal{K}_n$. Second, for each $q \in \mathcal{K}_n$, it evaluates $16$ antithetic four-dimensional Sobol fantasies of the two-replication batch $(y_f, y_g)$ (updating GP moments by rank-one conditioning with fixed hyperparameters and merging both observations into sufficient statistics) and $128$ common three-dimensional inner draws for~\eqref{eq:working_cascade_utility}. Writing $S_{\mathrm{old}}^j = \widehat S_j(\mathcal{D}_n)$ and $S_{\mathrm{new}}^j = \widehat S_j(\mathcal{D}_n \cup \{q\})$, define nested menus $\mathfrak{M}_0^j = \{\varnothing, S^\star, S_{\mathrm{old}}^j\}$ (retaining $S^\star$'s original guard indicator) and $\mathfrak{M}_1^j = \mathfrak{M}_0^j \cup \{S_{\mathrm{new}}^j\}$. The cascade query score is
\begin{equation}\label{eq:eckg_score}
 V(q) = \tfrac{1}{16}\sum_{j=1}^{16}\Big[\max_{S \in \mathfrak{M}_1^j} U_j(S) - U_j(S^\star)\Big].
\end{equation}
The intermediate maximum over $\mathfrak{M}_0^j$ separates belief refinement on $\mathcal{D}_n$ from admission of a new policy $q$ (fallback and reference details appear in Electronic Companion Section~\ref*{ec:impl_details}).

\subsection{Optional archive prior extension}
When historical logs from related tasks exist, the framework optionally initializes the summary-space GP with an occupancy-debiased eight-mode spectral prior and source-regularized within-policy variance model (Companion Sections~\ref*{ec:posterior_spec} and~\ref*{ec:archive_fit}). Given variance-weighted residual projections $R \in \R^m$ onto $m$ identifiable target directions, a positive-part Mallows-type weight $\eta = (1 - m/\|R\|^2)_+$ \citep{mallows1973some} shrinks the source slope prior as target residual energy grows; at each fit where $\max(\eta_f,\eta_g) \ge .65$ (recomputed dynamically as data arrive), the next proposal pool omits source templates and the variance model refits target-only once four replicated policies exist. Section~\ref{sec:results} evaluates target-only and archive-informed configurations separately.

```


## FILE: `sections/05_theory.tex`
```latex
\section{Mathematical Analysis of Certification-Aligned Search}\label{sec:theory}\label{sec:cascade_value}

We establish four structural properties that govern optimization under independent finite-sample certification: (i)~the optimal interior safety back-off and irreducible price of certification on a smooth cost--risk frontier (Theorem~\ref{thm:cert_price}); (ii)~two sufficient regimes comparing a multi-slot cascade against an equal-budget single-slot test for a fixed primary and backup (Theorem~\ref{thm:cascade_vs_single}); (iii)~almost-sure asymptotic consistency of unscreened \texttt{Cascade KG} and single-draw \texttt{CA-TS} on finite candidate sets (Theorem~\ref{thm:consistency}); and (iv)~distribution-free finite-sample safety with pathwise-equivalent sequential curtailment (Theorem~\ref{thm:vkg_safety}). Full proofs for Theorems~\ref{thm:cert_price} and~\ref{thm:consistency} appear in Companion Section~\ref*{ec:theory_proofs}.

\subsection{Price of finite-sample certification and optimal interior back-off}

Let $J^\star(p) \coloneqq \inf\{J(x) : x \in \cX,\, p(x) \le p\}$ denote the Pareto cost--risk frontier, assumed nonincreasing and bounded below on $[0,1]$, with status-quo saving $d(p) \coloneqq (J(x^{\mathrm{sq}}) - J^\star(p))_+$. For fixed risk cap $\alpha \in (0,1)$, false-certification error $\delta \in (0,1)$, and single-slot sample size $K \ge 1$, let $k^\star = k^\star(K,\delta) = \max(\{-1\}\cup\{k \in \{0,\dots,K\} : F_{K,k}(\alpha) \le \delta\})$ and define the single-slot expected saving $V_K(p) \coloneqq F_{K,k^\star}(p)\,d(p)$ and deployed cost $J_{\mathrm{deploy}}(K,p) \coloneqq J(x^{\mathrm{sq}}) - V_K(p)$. Write $\sigma_\alpha \coloneqq \sqrt{\alpha(1-\alpha)}$ and $z_\delta \coloneqq \Phi^{-1}(1-\delta)$.

\begin{theorem}[Finite-sample log-concavity and price of certification]\label{thm:cert_price}
Fix $\alpha, \delta \in (0,1)$.
\begin{enumerate}
\item[(a)] \emph{Finite-$K$ uniqueness and exact elasticity.} For every $K \ge 1$ with $0 \le k^\star < K$, $p \mapsto F_{K,k^\star}(p)$ is strictly log-concave on $(0,1)$. If $J^\star$ is continuous on $[0,\alpha]$ and convex and continuously differentiable on $(0,1)$ with $d(\alpha) > 0$, then $V_K(p)$ is strictly log-concave on $\{p \in (0,1) : d(p) > 0\}$ and admits a unique maximizer $p_K^\star \in [0,\alpha]$ over feasible risks. Whenever $p_K^\star \in (0,\alpha)$, it is the unique root in $\{p \in (0,\alpha) : d(p) > 0\}$ of
\begin{equation}\label{eq:exact_elasticity}
 -\frac{(J^\star)'(p)}{d(p)}
 = \frac{K\binom{K-1}{k^\star} p^{k^\star}(1-p)^{K-1-k^\star}}{\sum_{j=0}^{k^\star}\binom{K}{j} p^j(1-p)^{K-j}}.
\end{equation}
\item[(b)] \emph{Asymptotic back-off and certification price as $K \to \infty$.} Suppose $J^\star$ is twice continuously differentiable in a neighborhood of $\alpha$ with $d_0 \coloneqq d(\alpha) > 0$ and boundary shadow price $\lambda \coloneqq -(J^\star)'(\alpha) > 0$. Then:
\begin{itemize}
\item Let $p_K \in [0,1]$ satisfy $p_K \to \alpha$. If $\sqrt{K}(\alpha - p_K)/\sigma_\alpha \to c \in \R$, then $\lim_{K\to\infty} F_{K,k^\star}(p_K) = \Phi(c - z_\delta)$ and $\lim_{K\to\infty}[J_{\mathrm{deploy}}(K,p_K) - J^\star(\alpha)] = d_0\,\bar\Phi(c - z_\delta) > 0$. In particular, any boundary-chasing sequence with $\limsup_{K\to\infty}\sqrt{K}(\alpha - p_K) \le 0$ (including $p_K \equiv \alpha$ and $p_K = \alpha - o(K^{-1/2})$) incurs $\liminf_{K\to\infty}[J_{\mathrm{deploy}}(K,p_K) - J^\star(\alpha)] \ge (1-\delta)d_0 > 0$, while evaluating at the critical rate $\hat p_K = k^\star/K = \alpha - z_\delta\sigma_\alpha K^{-1/2} + O(K^{-1})$ ($c = z_\delta$, an interior shift for $\delta < \tfrac12$) yields $\lim_{K\to\infty} F_{K,k^\star}(\hat p_K) = \tfrac{1}{2}$ and regret $\tfrac{1}{2}d_0 > 0$.
\item For all sufficiently large $K$, $\arg\max_{p\in[0,1]} V_K(p)$ consists of a unique maximizer $p_K^\star \in (0,\alpha)$, which satisfies
\begin{equation}\label{eq:backoff_scaling}
 \alpha - p_K^\star = \sigma_\alpha\frac{\sqrt{\log K} + z_\delta}{\sqrt{K}} + O\!\left(\frac{1}{\sqrt{K\log K}}\right),
 \qquad
 1 - F_{K,k^\star}(p_K^\star) = \Theta\!\left(\frac{1}{\sqrt{K\log K}}\right),
\end{equation}
with irreducible \emph{price of finite-sample certification} relative to the uncertified frontier optimum $J^\star(\alpha)$:
\begin{equation}\label{eq:cert_price_scaling}
 J_{\mathrm{deploy}}(K, p_K^\star) - J^\star(\alpha)
 = \lambda\sigma_\alpha\sqrt{\frac{\log K}{K}} + \lambda\sigma_\alpha\frac{z_\delta}{\sqrt{K}} + O\!\left(\frac{1}{\sqrt{K\log K}}\right).
\end{equation}
\end{itemize}
\end{enumerate}
\end{theorem}

\proof{Proof sketch.}
For part~(a), the binomial--beta identity $F_{K,k^\star}(p) = \int_p^1 f_{\mathrm{B}}(u)\,du$ expresses $F_{K,k^\star}$ as the survival function of the log-concave $\mathrm{Beta}(k^\star+1, K-k^\star)$ density \citep{bagnoli2005log}, and differentiating $\log F_{K,k^\star}(p)$ via $F_{K,k^\star}(p)/f_{\mathrm{B}}(p) = \int_0^{1-p} [f_{\mathrm{B}}(p+t)/f_{\mathrm{B}}(p)]\,dt$ establishes strict log-concavity on $(0,1)$ whenever $0 \le k^\star < K$. Continuity on $[0,\alpha]$ and concavity of $d(p)$ on $\{p\in(0,1):d(p)>0\}$ yield a unique maximizer $p_K^\star \in [0,\alpha]$ satisfying~\eqref{eq:exact_elasticity} when interior. For part~(b), Berry--Esseen gives $\hat p_K = \alpha - z_\delta\sigma_\alpha/\sqrt{K} + O(K^{-1})$ and proves the fixed-$c$ limits. Hoeffding's inequality and moderate-deviation bounds \citep{petrov1975sums} localize every maximizer to $p = \alpha - \sigma_\alpha t/\sqrt{K}$ with $t \in [\tfrac12\sqrt{\log K}, C_1\sqrt{\log K}]$, where~\eqref{eq:exact_elasticity} and Stirling's expansion of $f_{\mathrm{B}}(p)$ pin down $u = t - z_\delta = \sqrt{\log K} + O(1/\sqrt{\log K})$ and give $V''_K(p) = -\Theta(\sqrt{K\log K}) < 0$, establishing uniqueness and~\eqref{eq:backoff_scaling}--\eqref{eq:cert_price_scaling} (Section~\ref*{ec:theory_proofs}).
\Halmos\endproof

Theorem~\ref{thm:cert_price} explains why finite-sample certification reshapes boundary search whenever the active constraint carries a positive shadow price $\lambda > 0$ (whereas on a finite menu whose cost-optimal policy already lies strictly inside $(0,\alpha)$, certification loss decays exponentially in $K$). Backing off by the confidence half-width $z_\delta\sigma_\alpha/\sqrt{K}$ ($\delta < \tfrac12$) still forfeits half of $d_0$, whereas adding the $\sigma_\alpha\sqrt{(\log K)/K}$ buffer lifts optimal pass power to $1 - \Theta((K\log K)^{-1/2}) \to 1$ and reduces deployment regret to $O(\sqrt{(\log K)/K})$. At modest primary budgets with small $k^\star$---such as $K_0=112$, $k_0^\star=1$, $\delta_0=0.025$, where the large-$K$ normal formula $\sigma_\alpha(\sqrt{\log K_0}+z_{\delta_0})/\sqrt{K_0}$ evaluates to $0.085 > \alpha = 0.05$---the exact Beta--Binomial elasticity~\eqref{eq:exact_elasticity} of part~(a) governs the finite-sample regime directly, lowering boundary pass power to $0.0221$ at $p=0.05$ and locating the 50\%-power median at $p=0.01494$. At discrete candidate pairs, the same binomial slope reverses policy rankings and governs one-step information value.

\begin{corollary}[Interior--boundary ranking reversal and single-slot value of information]\label{prop:gate_ranking}\label{cor:gate_ranking}
Suppose two feasible policies satisfy $p_A < p_B < \alpha$ with known savings $d_A, d_B > 0$ and fixed $0 \le k < K$. Marginal feasibility prefers $B$ while the finite test prefers $A$ precisely when $1 < d_B/d_A < F_{K,k}(p_A)/F_{K,k}(p_B)$. Moreover, for a query changing only the pass power of policy $x$ with fixed saving $d > 0$ against a fixed competing single-slot value $b \ge 0$ and mean-aligned fantasy powers $\{a_j\}$ of mean $a$ and positive weights $\{w_j\}$ ($\sum_j w_j = 1$), the single-slot KG score is
\[
 \tfrac12\Big\{\sum_j w_j |d a_j - b| - |d a - b|\Big\},
\]
which is strictly positive if and only if positive-weight fantasies lie strictly on both sides of $b/d$.
\end{corollary}

\proof{Proof.}
Since $F'_{K,k}(p) = -K\binom{K-1}{k}p^k(1-p)^{K-1-k} < 0$ on $(0,1)$, $F_{K,k}(p_A)/F_{K,k}(p_B) > 1$, yielding the ranking reversal. Subtracting $\max\{da, b\}$ from $\sum_j w_j\max\{da_j, b\}$ and applying $2\max\{u,0\} = u + |u|$ gives the second claim.
\Halmos\endproof

For example, at $K=112$ and $k=1$, policies with risks $0.01$ and $0.049$ are both feasible, yet their pass probabilities are $0.691$ and $0.0244$; a boundary policy offering twice the saving ranks first under marginal feasibility and second under the test.

\paragraph{Exact one-query mechanism illustration.}
Consider three eligible policies $A,B,C$ with known savings $(2,1,0.8)$ over a status quo costing $10$. Risks of $A$ and $B$ independently take equiprobable values $(.045,.055)$ and $(.025,.045)$, while $C$ has known risk $.03$. A query revisits one policy twice; exact Bayesian enumeration over all four states and three violation counts compares marginal-feasibility KG against test-power KG ($K=112, k=1$). Marginal KG queries $A$ (values $(.0095,0,0)$), whereas test-power KG queries $B$ (values $(0,.000892,0)$): under the finite test, observing $A$ never changes the nominee from $B$, whereas observing $B$ retains $B$ on zero violations and switches to $C$ on one or two. Under identical test-power nomination and fresh certification, expected deployed costs are $9.868317$ and $9.867425$ (query selection shifts expected cost by $0.000892$); dividing all risks by four sets both query scores to zero.

\subsection{Two sufficient regimes for a fixed primary and backup}

Splitting $(B_{\mathrm{ver}}, \delta)$ across slots dilutes the primary slot's sample size and error share; Theorem~\ref{thm:cascade_vs_single} compares an unguarded two-slot cascade on $(x_0, x_1)$ against testing $x_0$ alone with all $B_{\mathrm{ver}}$ draws (and against the better single nominee in $\{x_0, x_1\}$).

\begin{theorem}[Two sufficient regimes for a fixed primary and backup]\label{thm:cascade_vs_single}
Fix total verification cap $B_{\mathrm{ver}} \ge 2$, error budget $\delta \in (0,1)$, and two distinct candidates $(x_0, x_1)$ with known savings $d_0 \ge d_1 > 0$ and joint posterior risk distribution $(P_0, P_1)$ conditional on $\mathcal{F}_N$. Conditional on $(P_0, P_1, \mathcal{F}_N)$, fresh slot verification blocks consist of independent Bernoulli draws. Compare the single-slot test $(B_{\mathrm{ver}}, \delta)$ on $x_0$, with expected saving $U_{\mathrm{single}}(B_{\mathrm{ver}}) = d_0\E[F_{B_{\mathrm{ver}}, k^\star(B_{\mathrm{ver}},\delta)}(P_0)]$, against an equal-cap unguarded two-slot cascade with budgets $K_0 + K_1 = B_{\mathrm{ver}}$ ($K_0,K_1 \ge 1$) and error shares $\delta_0 + \delta_1 = \delta$ ($\delta_0,\delta_1 > 0$), whose expected saving is
\[
 U_{\mathrm{cascade}}(K_0, K_1) = d_0\E\big[F_{K_0,k_0^\star}(P_0)\big] + d_1\E\big[(1 - F_{K_0,k_0^\star}(P_0))\,F_{K_1,k_1^\star}(P_1)\big]
\]
and whose expected verification spend is $K_0 + K_1\E[1 - F_{K_0,k_0^\star}(P_0)] \le B_{\mathrm{ver}}$ (whereas Section~\ref{sec:model}'s active guard evaluates both $K_0$ and $K_1$ whenever slot~1 holds the comparison policy). Let $q_0 \coloneqq \Prob(P_0 > \alpha \mid \mathcal{F}_N)$ and $h_{01} \coloneqq \Prob(P_0 > \alpha,\, P_1 < \alpha \mid \mathcal{F}_N)$.
\begin{enumerate}
\item[(a)] \emph{Finite-budget criterion and single-slot ceiling.} Whenever $\E[(1-F_{K_0,k_0^\star}(P_0))F_{K_1,k_1^\star}(P_1)] > 0$, $U_{\mathrm{cascade}}(K_0,K_1) > U_{\mathrm{single}}(B_{\mathrm{ver}})$ if and only if
\begin{equation}\label{eq:equal_budget_iff}
 \frac{d_1}{d_0} > \frac{\E\big[F_{B_{\mathrm{ver}}, k^\star(B_{\mathrm{ver}},\delta)}(P_0) - F_{K_0, k_0^\star}(P_0)\big]}{\E\big[(1 - F_{K_0, k_0^\star}(P_0))\,F_{K_1, k_1^\star}(P_1)\big]}.
\end{equation}
Moreover, for every $B_{\mathrm{ver}} \ge 1$, the single-slot saving obeys the universal ceiling $U_{\mathrm{single}}(B_{\mathrm{ver}}) \le d_0(1 - q_0 + q_0\delta)$.
\item[(b)] \emph{Asymptotic interior vs.\ boundary-rescue regimes.} Suppose $\Prob(P_0=\alpha)=\Prob(P_1=\alpha)=0$, and let $K_0 = \lfloor\theta B_{\mathrm{ver}}\rfloor$, $K_1 = B_{\mathrm{ver}} - K_0$ with fixed $\theta \in (0,1)$ and fixed $\delta_0,\delta_1 > 0$ as $B_{\mathrm{ver}} \to \infty$.
\begin{itemize}
\item \emph{(Confident interior primary)} If $P_0 \le \alpha - \varepsilon$ almost surely for some $\varepsilon > 0$, $\Prob(P_0 > 0 \mid \mathcal{F}_N) > 0$, and $d_1 < d_0$, then $U_{\mathrm{single}}(B_{\mathrm{ver}}) > U_{\mathrm{cascade}}(K_0, K_1)$ for all sufficiently large $B_{\mathrm{ver}}$ (whereas if $P_0 = 0$ almost surely, both rules attain $d_0$ once $k_0^\star \ge 0$).
\item \emph{(Epistemic boundary risk with viable backup)} If $h_{01} > 0$, then
\begin{equation}\label{eq:cascade_limit_gap}
 \begin{aligned}
 \lim_{B_{\mathrm{ver}}\to\infty}\big[U_{\mathrm{cascade}}(K_0, K_1) - U_{\mathrm{single}}(B_{\mathrm{ver}})\big]
 &= d_1 h_{01} \\
 &= d_1\Big[q_0\Prob(P_1 < \alpha \mid \mathcal{F}_N) - \operatorname{Cov}\big(\mathbb{I}\{P_0 > \alpha\},\, \mathbb{I}\{P_1 > \alpha\} \,\big|\, \mathcal{F}_N\big)\Big] > 0,
 \end{aligned}
\end{equation}
and relative to the best single nominee in $\{x_0,x_1\}$, $\lim_{B_{\mathrm{ver}}\to\infty}[U_{\mathrm{cascade}}(K_0,K_1) - \max_{i\in\{0,1\}} U_{\mathrm{single},i}(B_{\mathrm{ver}})] = d_0(1-q_0) + d_1 h_{01} - \max\{d_0(1-q_0),\, d_1\Prob(P_1<\alpha\mid\mathcal{F}_N)\}$, which is strictly positive whenever $h_{01} > 0$ and $d_0(1-q_0) > d_1\Prob(P_0\le\alpha,\, P_1<\alpha \mid \mathcal{F}_N)$. The unguarded cascade uses at most $B_{\mathrm{ver}}$ expected draws, saving $(1-\theta)B_{\mathrm{ver}}(1-q_0) + o(B_{\mathrm{ver}})$ whenever $1-q_0 > 0$.
\end{itemize}
\end{enumerate}
\end{theorem}

\proof{Proof.}
Rearranging $U_{\mathrm{cascade}} > U_{\mathrm{single}}$ yields~\eqref{eq:equal_budget_iff}. On $\{P_0 > \alpha\}$, monotonicity of $F_{B,k^\star}$ gives $F_{B,k^\star}(P_0) \le F_{B,k^\star}(\alpha) \le \delta$, proving $U_{\mathrm{single}}(B_{\mathrm{ver}}) \le d_0\E[\mathbb{I}\{P_0\le\alpha\} + \mathbb{I}\{P_0>\alpha\}\delta] = d_0(1-q_0+q_0\delta)$. For part~(b), since $\hat p_K = k^\star(K,\delta)/K \to \alpha$, the strong law of large numbers yields $F_{K,k^\star}(p) \to \mathbb{I}\{p<\alpha\}$ for every $p \neq \alpha$. By dominated convergence, $U_{\mathrm{single},i}(B_{\mathrm{ver}}) \to d_i\Prob(P_i<\alpha\mid\mathcal{F}_N)$, $U_{\mathrm{cascade}}(K_0,K_1) \to d_0(1-q_0) + d_1 h_{01}$, and expected spend equals $K_0 + K_1\E[1 - F_{K_0,k_0^\star}(P_0)] = B_{\mathrm{ver}} - K_1(1-q_0) + o(B_{\mathrm{ver}})$, establishing~\eqref{eq:cascade_limit_gap} and the best-of-two gap. Finally, if $P_0 \le \alpha - \varepsilon$ a.s.\ with $\Prob(P_0 > 0) > 0$ and $d_1 < d_0$, let $p_{\max} \coloneqq \operatorname{ess\,sup} P_0 \in (0, \alpha-\varepsilon]$ and write $I(p) \coloneqq \alpha\log(\alpha/p) + (1-\alpha)\log((1-\alpha)/(1-p)) > 0$ for the continuous decreasing Bernoulli Kullback--Leibler divergence on $(0,\alpha)$. Choose $p_- \in (0, p_{\max}]$ close enough to $p_{\max}$ that $\theta I(p_-) < I(p_{\max})$ and $\pi_- \coloneqq \Prob(P_0 \ge p_-) > 0$. By binomial monotonicity and Sanov's theorem at the fixed scalars $p_{\max}$ and $p_-$, $d_0 - U_{\mathrm{single}}(B_{\mathrm{ver}}) \le d_0[1 - F_{B_{\mathrm{ver}},k^\star}(p_{\max})] = d_0\exp(-B_{\mathrm{ver}} I(p_{\max}) + o(B_{\mathrm{ver}}))$, whereas $d_0 - U_{\mathrm{cascade}}(K_0,K_1) \ge (d_0 - d_1)\E[1 - F_{K_0,k_0^\star}(P_0)] \ge (d_0 - d_1)\pi_-[1 - F_{K_0,k_0^\star}(p_-)] = (d_0 - d_1)\pi_-\exp(-\theta B_{\mathrm{ver}} I(p_-) + o(B_{\mathrm{ver}}))$. Since $\theta I(p_-) < I(p_{\max})$, $U_{\mathrm{single}}(B_{\mathrm{ver}}) > U_{\mathrm{cascade}}(K_0,K_1)$ for all sufficiently large $B_{\mathrm{ver}}$.
\Halmos\endproof

Theorem~\ref{thm:cascade_vs_single} is consistent with the domain split in Section~\ref{sec:contract_gates_results}: extra single-slot draws eliminate sampling error on a safe primary, but when finite search leaves epistemic boundary risk on an aggressive primary ($q_0 > 0$) alongside a viable safer backup ($h_{01} > 0$), backup hedging yields an $\Omega(1)$ advantage even against the better single nominee whenever $d_0(1-q_0) > d_1\Prob(P_0\le\alpha, P_1<\alpha \mid \mathcal{F}_N)$.

\subsection{Asymptotic consistency of \texttt{Cascade KG} and \texttt{CA-TS}}

We analyze the asymptotic behavior of the unscreened search backends on a finite candidate set $\cX = \{1,\dots,M\}$ under two observation models with mutually independent observation shocks across replications and across objective and constraint heads:
\begin{itemize}
\item \emph{Model~A (continuous Gaussian margins):} $Y_{f,\ell}(x) \sim N(J(x), v_f(x))$ and $Y_{g,\ell}(x) \sim N(g(x), v_g(x))$ (independent across $\ell$ and between $f,g$) with known $v_g(x) > 0$, independent priors on $J$ (either multivariate Gaussian with $\Sigma_{0,f} \succ 0$ and known $v_f(x) > 0$, or deterministic known $J$) and multivariate Gaussian prior on $g$ with $\Sigma_{0,g} \succ 0$, and $p(x) = \Phi(g(x)/\sqrt{v_g(x)})$.
\item \emph{Model~B (binary violation indicators):} $Y_{f,\ell}(x) \sim N(J(x), v_f(x))$ (independent of $I_\ell(x)$, with independent Gaussian prior $\Sigma_{0,f} \succ 0$ and $v_f(x) > 0$, or deterministic known $J$) and $I_\ell(x) \sim \mathrm{Bernoulli}(p(x))$ with independent $\mathrm{Beta}(a_x, b_x)$ priors ($a_x, b_x \in (0,\infty)$) on $p(x) \in (0,1)$.
\end{itemize}
For fixed $(L, \{K_i, k_i^\star\}_{i=0}^{L-1})$ with $0 \le k_i^\star < K_i$, let $U^{\mathrm{true}}(S) = \sum_{i=0}^{|S|-1} (J^{\mathrm{sq}} - J(x_i))\big[\prod_{j<i}(1 - F_{K_j,k_j^\star}(p(x_j)))\big] F_{K_i,k_i^\star}(p(x_i))$ ($U^{\mathrm{true}}(\varnothing) = 0$) and $U_n(S) = \E[U^{\mathrm{true}}(S) \mid \mathcal{F}_n]$ be the true and posterior unguarded cascade savings over ordered lists of distinct policies $|S|\le L$, and let $V^{\mathrm{true}}(x) = \max\{U^{\mathrm{true}}((x)), 0\} = F_{K_0,k_0^\star}(p(x))(J^{\mathrm{sq}} - J(x))_+$ denote the single-slot value.

\begin{theorem}[Asymptotic consistency of unscreened \texttt{Cascade KG} and \texttt{CA-TS}]\label{thm:consistency}
Consider a finite candidate set $\cX = \{1,\dots,M\}$ with known $J^{\mathrm{sq}}$, fixed batch size $r \ge 1$, and initial evaluated set $\mathcal{D}_0 \subseteq \cX$, where $\mathcal{F}_0$ incorporates all initial observations on $\mathcal{D}_0$ (so $(\mu_{0,c}, \Sigma_{0,c})$ and $\mathrm{Beta}(a_x, b_x)$ denote the post-initialization $\mathcal{F}_0$-posterior laws) and any posterior sampling or tie-breaking randomization at step $s$ is conditionally independent of $(J, g, p)$ and future simulation shocks given $\mathcal{F}_{s-1}$.
\begin{enumerate}
\item[(a)] \emph{Multi-slot \texttt{Cascade KG}.} Let $\mathcal{M}_n$ denote either all ordered lists $\{S \subseteq \cX : |S|\le L\}$ or the evaluated-only lists $\{S \subseteq \mathcal{D}_n : |S|\le L\}$ (with $\mathcal{M}_{n+1}(q)$ replacing $\mathcal{D}_n$ by $\mathcal{D}_n \cup \{q\}$), let $\E_n^{(q)}[\max_{S\in\mathcal{M}_{n+1}(q)} U_{n+1}^{(q)}(S)]$ denote the $\mathcal{F}_n$-conditional predictive expectation after a hypothetical $r$-replication batch at $q$, and set
\[
 q_{n+1} \in \arg\max_{q\in\cX}\Big\{\E_n^{(q)}\Big[\max_{S\in\mathcal{M}_{n+1}(q)} U_{n+1}^{(q)}(S)\Big] - \max_{S\in\mathcal{M}_n} U_n(S)\Big\},
 \qquad
 \hat S_n^\star \in \arg\max_{S\in\mathcal{M}_n} U_n(S).
\]
Under Model~A with non-degenerate objective prior $\Sigma_{0,f} \succ 0$ (for any $L \ge 1$ and arbitrary $\Sigma_{0,g} \succ 0$), or under deterministic $J$, $L=1$, $\mathcal{M}_n = \{S \subseteq \cX : |S|\le 1\}$, and diagonal $\Sigma_{0,g}$,
\[
 \lim_{n\to\infty} U^{\mathrm{true}}(\hat S_n^\star) = \max_{|S|\le L} U^{\mathrm{true}}(S) \qquad \text{almost surely}.
\]
\item[(b)] \emph{Unthresholded single-draw \texttt{CA-TS} and backup allocation.} On the event that $x_K^\star = \arg\max_{x\in\cX} V^{\mathrm{true}}(x)$ is unique with $V^{\mathrm{true}}(x_K^\star) > 0$, under either Model~A or Model~B (with random or deterministic $J$), the unthresholded single-draw posterior-sampling policy $q_{n+1} \in \arg\max_{x\in\cX} F_{K_0,k_0^\star}(\tilde p_n(x))(J^{\mathrm{sq}}-\tilde J_n(x))_+$ with $(\tilde J_n,\tilde p_n) \sim \mathcal{P}_n$ satisfies
\[
 \lim_{n\to\infty} \hat x_n^\star = x_K^\star
 \quad\text{and}\quad
 \lim_{n\to\infty} \frac{N_n(x_K^\star)}{n} = 1 \qquad \text{almost surely},
\]
for $N_n(x) = \sum_{s=1}^n \mathbb{I}\{q_s=x\}$ and both unrestricted $\hat x_n^\star \in \arg\max_{x\in\cX} \max\{U_n((x)), 0\}$ and evaluated-only $\hat x_n^\star \in \arg\max_{x\in\mathcal{D}_n} \max\{U_n((x)), 0\}$. In particular, $N_n(b)/n \to 0$ almost surely for every $b \neq x_K^\star$.
\end{enumerate}
\end{theorem}

\proof{Proof sketch.}
Posterior moments converge a.s.\ to a limiting law $\mathcal{P}_\infty$ that collapses to $(J(x),p(x))$ on the set $\mathcal{O} \subseteq \cX$ sampled infinitely often, while retaining strictly positive conditional variance on $\cX \setminus \mathcal{O}$. In part~(a), queries in $\mathcal{O}$ have vanishing KG, forcing $\max_{q\in\cX} \nu_n^{\mathrm{CKG}}(q) \to 0$. Under $\Sigma_{0,f} \succ 0$, independent head innovations make $U_{\infty+1}(S)$ affine in the objective innovation $Z_f$ at $q \notin \mathcal{O}$ given $Y_g(q)$: since $(q), \varnothing \in \mathcal{M}_{n+1}(q)$ with $\beta_{(q)}(Y_g(q)) < 0$ and $U_{\infty+1}(\varnothing) = 0$, no fixed list stays optimal across $Z_f \in \R$, forcing $\nu_\infty^{\mathrm{CKG}}(q) > 0$ and $\mathcal{O} = \cX$. For deterministic $J$, $L=1$, and diagonal $\Sigma_{0,g}$, zero or one profitable arm ($d(x)>0$) immediately yields an optimal $\hat S_n^\star$, while with at least two profitable arms any unvisited maximizer crosses a strictly positive competing value across $Y_g \in \R$ (whereas correlated $\Sigma_{0,g}$ can exhibit simultaneous competitor shifts with zero KG). In part~(b), positive residual Gaussian or Beta variance on $x_K^\star \notin \mathcal{O}$ yields a positive conditional selection floor, contradicting $x_K^\star \notin \mathcal{O}$ by L\'evy's conditional Borel--Cantelli lemma, and the martingale strong law yields $N_n(x_K^\star)/n \to 1$ (Section~\ref*{ec:theory_proofs}).
\Halmos\endproof

Theorem~\ref{thm:consistency} clarifies three boundaries relative to Algorithm~1: (i)~Theorem~\ref{thm:consistency}(a) covers both unrestricted and evaluated-only menus ($S \subseteq \mathcal{D}_n \to \mathcal{D}_n \cup \{q\}$) under $\Sigma_{0,f} \succ 0$, whereas the deterministic-$J$ case requires $L=1$, independent margins, and an unrestricted menu (adding $10^{-4}$ jitter to a deterministic cost surface sustains numerical GP updates in practice but does not instantiate a true non-degenerate prior); (ii)~Algorithm~1's $0.50$/$0.55$ pass-power filters and state-dependent reference $J_1$ are finite-budget heuristics that can exclude or reorder the unthresholded fixed-reference optimum $x_K^\star$ on discrete menus lacking high-power policies or containing extreme-cost outliers, so Theorem~\ref{thm:consistency}(b) applies strictly to the unthresholded fixed-reference rule; and (iii)~Model~B in Theorem~\ref{thm:consistency}(b) uses independent Beta priors, whereas proving consistency for correlated Laplace Probit-GP, continuous $[0,1]^d$, or multi-slot Top-Two sampling \citep{russo2020simple} remains open.

\paragraph{Backup covariance and the implemented finite screen.}
Theorem~\ref{thm:consistency} omits the 16-contender screen and heuristic nominator $\widehat S$. Proposition~\ref{prop:implemented_menu} records the exact backup-covariance preference and screened decomposition of~\eqref{eq:working_cascade_utility}--\eqref{eq:eckg_score}.

\begin{proposition}[Backup covariance and screened working-gain decomposition]\label{prop:implemented_menu}
Fix the working posterior in~\eqref{eq:working_cascade_utility}, the first two policies, their slot thresholds $(K_i, k_i^\star)_{i=0,1}$, and the guard role, and set $H = (1-\pi_0)(1-\pi_1)$. Appending backup $b$ in slot~2 changes $U$ by $d_b\E[H\pi_b]$; for equal savings $d_b = d_c > 0$, a lower-power backup $b$ is preferred to $c$ precisely when $\operatorname{Cov}(H,\pi_b) - \operatorname{Cov}(H,\pi_c) > \E[H](\E\pi_c - \E\pi_b)$. Moreover, on the positive-score branch of \texttt{Cascade KG} over contender set $\mathcal{K}_n$, letting $S_{\mathrm{op}}^j$ be the deployment shortlist on fantasy $j$ with the original status-quo reference, $W(q) = \sum_j w_j U_j(S_{\mathrm{op}}^j) - U(\widehat S(\mathcal{D}_n))$, and $B(q) = \sum_j w_j[\max_{\mathfrak{M}_1^j} U_j - U_j(S_{\mathrm{op}}^j) - U_j(S^\star)] + U(S^\star)$, any $\hat q \in \arg\max_{\mathcal{K}_n} V(q)$ satisfies $0 \le \max_{q\in\mathcal{K}_n} W(q) - W(\hat q) \le \max_{q\in\mathcal{K}_n} B(q) - \min_{q\in\mathcal{K}_n} B(q)$.
\end{proposition}

\proof{Proof.}
Expanding $\E[H\pi_b] = \E[H]\E[\pi_b] + \operatorname{Cov}(H,\pi_b)$ gives the backup condition, and writing $V(q) = W(q) + B(q) + U(\widehat S(\mathcal{D}_n)) - U(S^\star)$ yields the screened bound on $\mathcal{K}_n$.
\Halmos\endproof

Empirically, on $24$ frozen staffing and traffic states rescored with $24$ independent scrambles, \texttt{Cascade KG} captured $86.7\%$--$98.4\%$ of the full-pool reference query's mean single-nomination gain (Companion Table~\ref*{tab:prefix_census}). At deployment, directly maximizing $U$ over restricted triples (\texttt{T-MaxU}) differed from paired \texttt{Cascade KG} records by $+0.004$ SD on the $72$ discrete-event simulation (DES) tasks ($p = 0.878$) and $+0.013$ SD across all $86$ tasks ($95\%$ CI $[-0.036, 0.063]$, $p = 0.594$; $-0.005$ and $+0.006$ SD vs.\ the coupled streaming reference), matching the primary on $85/172$ streams and yielding lower, equal, and higher audited cost on $35$, $27$, and $25$ of the $87$ changed streams.

\subsection{Distribution-free finite-sample safety and curtailment}

\begin{theorem}[Safety under the verification law]\label{thm:vkg_safety}
Conditional on search history $\mathcal{F}_N$, suppose the fresh verification violation indicators of each frozen nominated policy $x_i$ form a potential $K_i$-replication i.i.d.\ Bernoulli block with verification-law risk $p_i$. For the certification procedure in Section~\ref{sec:model} (including the guard objective comparison and sequential curtailment \citep{wald1945sequential}),
\begin{equation}\label{eq:fwer_safety}
 \Prob\big\{\text{operate a certified policy } x_i \text{ with } p_i > \alpha \;\big|\; \mathcal{F}_N\big\}
 \le \sum_{i=0}^{L-1} \delta_i \le \delta.
\end{equation}
Stopping slot $i$ immediately if $k_i^\star = -1$, or after $m \le K_i$ replications as soon as its violation count exceeds $k_i^\star$ or its count plus $K_i - m$ is at most $k_i^\star$, preserves the full-block decision on every realization, provided dual-pass guard comparisons use both complete cost blocks.
\end{theorem}

\proof{Proof.}
Let $\tilde A_i$ be the event that slot $i$'s potential $K_i$-draw block contains at most $k_i^\star$ violations. Operating $x_i$ as certified implies $\tilde A_i$; for $p_i > \alpha$, $\Prob(\tilde A_i \mid \mathcal{F}_N) = F_{K_i,k_i^\star}(p_i) \le F_{K_i,k_i^\star}(\alpha) \le \delta_i$, and the union bound holds under arbitrary cross-slot dependence. At each stopping boundary, every completion of the remaining $K_i - m$ draws yields the identical pass indicator while dual-pass slots retain complete cost means.\Halmos
\endproof

```


## FILE: `sections/06_experimental_design.tex`
```latex
\section{Experimental design}\label{sec:experiments}
\subsection{Operational tasks}
The first four families form the main 86-task panel ($\alpha = \delta = 0.05$). Two additional benchmarks probe joint-failure networks and simulator-free generic summaries.
\begin{enumerate}
  \item \textbf{Dual-sourcing inventory control ($24$ targets, safe anchors).} Regular and expedited ordering ($h_k=2$, $d_s\in\{72,96\}\to d_t\in\{192,240\}$) under autocorrelated demand and stochastic supply yield ($24/24$ anchors feasible).
  \item \textbf{Nonstationary staffing and surge diversion ($24$ targets, safe anchors).} Staffing \citep{halfin1981heavy} and surge thresholds ($h_k=2$, $d_s \in \{72, 96\} \to d_t \in \{192, 240\}$) under overdispersed arrivals and abandonment ($24/24$ anchors feasible).
  \item \textbf{European power-grid battery storage ($14$ markets, temporal block shift).} Using 2017--2019 ENTSO-E OPSD series \citep{opsd2020timeseries}, $6$ source markets ($d_s\in\{168,240\}$) transfer to $14$ target markets ($d_t=336$ hourly state-of-charge (SOC) targets), rotating $48$-hour buffered blocks across search, verification, and disjoint audit pools ($8{,}000$-draw rechecks on both pools).
  \item \textbf{Urban arterial signal timing ($24$ targets, non-compliant legacy anchors).} On the RESCO \texttt{Ingolstadt21} corridor \citep{ault2021reinforcement}, $6$ source subnetworks ($d_s \in \{22, 30\}$) transfer to $21$-intersection targets ($d_t = 44$ green phases) under an HBEFA3 $\mathrm{CO}_2$ cap violated by the legacy plan on all $24/24$ targets ($63.50\%$ mean violation on the active panel; live microscopic \texttt{SUMO} in Section~\ref*{ec:live_sumo_sub}).
  \item \textbf{Facility sizing with joint stockouts ($24$ networks).} Adapting the \texttt{SimOpt} facility-sizing model \citep{eckman2023diagnostic,eckman2023simopt} from $6$ source networks ($d_s\in\{6,9\}$) to $24$ target networks ($d_t\in\{18,24\}$), all eight compared arms share identical target networks and seed streams ($24/24$ anchors feasible). Because three public load-group features determine expected installation cost (observed with $10^{-4}$ Gaussian noise SD), simulation primarily resolves joint stockout risk across facilities (Section~\ref*{ec:psi_specs}).
  \item \textbf{Tandem queueing--newsvendor benchmark (\texttt{TandemQueueNv}, $24$ targets, $\psi^{\mathrm{generic}}$).} Author-constructed four-channel serial queueing--replenishment system ($d_s \in \{24, 32\} \to d_t \in \{48, 64\}$) under finite-buffer blocking and stochastic service-level agreement (SLA) constraints, observed solely through the simulator-free summary $\psi^{\mathrm{generic}}(x)$.
\end{enumerate}
\paragraph{Upstream binary-indicator software benchmark.}
To test an unmodified external simulator with binary stockout feedback, we run eight paired \texttt{MRG32k3a} streams (independent search, verification, and $4{,}000$-draw audit substreams measuring solver-seed variation on one problem) on upstream three-facility \texttt{SimOpt FACSIZE-1} \citep{eckman2023simopt} over $x \in [160,300]^3$ around status quo $(300,300,300)$ (deterministic cost $900$), initializing archive arms from the six-source constructed prior.

\subsection{Comparisons and interpretation}\label{sec:independent_design}
Every task in the 86-task panel and 24-network facility study uses two matched simulation streams, $136$ paid search replications ($N_0=8$ initial and $N=60$ adaptive batches of $m_{\mathrm{batch}}=2$), and a common three-slot verification cap of $380$ draws (realized spend depends on reached slots and curtailment boundaries; audit draws are metered separately). For inference, we average the two stream differences within each task first ($n=86$, $\mathrm{df}=85$; $n=24$, $\mathrm{df}=23$), scale four-domain pooled contrasts by within-domain task-mean status-quo SD, weight tasks equally, and report paired two-sided $t$-intervals with within-family Holm adjustments. Positive differences against \texttt{Cascade KG} favor \texttt{Cascade KG}.

The original 72-task DES study specified four contrasts against \texttt{Cascade KG}---\texttt{Marginal KG}, \texttt{Single-slot KG}, \texttt{Target-LOO KG} (leaving out one target policy at a time to weight source vs.\ target predictions), and \texttt{CA-TS}---and the 14-market grid extension ran the same arms. Table~\ref{tab:rq_roadmap} also summarizes the 86-task pool, 24-network facility study (comparing search acquisitions under a shared three-slot verifier across warm and cold target-only backbones), equal-budget full-$\delta$ single-slot verification controls (frozen replays across $K \in \{59,\dots,386\}$, fair frozen single-slot re-nominations, and closed-loop co-designed single-slot KG at $K \in \{253,260\}$ both unthresholded and safeguarded at $a_0\ge 0.55$), and tightened marginal KG ($\alpha' \in \{0.01494, 1/112\}$) under the three-slot verifier. These test distinct mechanisms rather than one prospective family; the factorial, call-pricing curves, upstream \texttt{FACSIZE-1}, and stratum splits are exploratory (Companion Table~\ref*{tab:ec_protocol_diff}).

\paragraph{Compared procedures.}
\texttt{Marginal KG}, \texttt{Single-slot KG}, and \texttt{Cascade KG} share the same archive model and three-slot certification contract while valuing latent feasibility, primary-slot pass power, and three-slot cascade utility, respectively (a matched-screen variant holds cost-sorted targets fixed between marginal and single-slot KG, \texttt{Lite} pairs diagonal coefficient covariance with single-slot lookahead, and \texttt{Latent NEI} adapts noisy expected improvement \citep{letham2019constrained} as an internal warm-stack acquisition substitution using $32$ antithetic joint posterior draws and a nominal $p\le 0.05$ threshold under the identical archive model, proposal generator, and three-slot verifier). \texttt{CA-TS} (Table~\ref*{tab:method_names}) fits a target-only GP and within-policy variance model on $\psi(x)$ from cold-DCT initial points, selects queries via single-draw primary pass power, and uses the identical proposal generator and three-slot verifier without historical archives. External comparators include full-pool adapted \texttt{cKG} \citep{ungredda2024bayesian} on raw controls or $\psi(x)$, within-leave-one-out ranking ensembles (\texttt{RGPE}; \citealp{feurer2018scalable}) and bootstrap-ranked GP ensembles (\texttt{Bootstrap rank GP}) on $\psi(x)$, fixed-archive discrepancy GP (\texttt{MISO}; \citealp{poloczek2017multi}) on $\psi(x)$, and raw-space trust-region \texttt{SCBO} \citep{eriksson2021scalable}.

\paragraph{Fixed algorithmic constants and sensitivity.}
Regularization and acquisition constants were fixed across all four operational domains before generating the Section~\ref{sec:results} evaluation seeds, rather than tuned on a disjoint cross-domain validation split (some grid series also appeared in preliminary scoping checks). To assess sensitivity without retuning defaults, Section~\ref{sec:native_sensitivity} varies the source-release cutoff ($0.50, 0.65, 0.80$), variance buffer ($0.175, 0.35, 0.70$), and contender cap ($8, 16, 32$) one factor at a time on held-out upstream \texttt{SimOpt}, and Section~\ref{sec:matched_results} evaluates calibration on $72$ newly generated unseen DES tasks.

```


## FILE: `sections/07_results.tex`
```latex
\section{Results}\label{sec:results}
\subsection{Which search backend lowers deployed cost?}\label{sec:independent_results}

Tables~\ref{tab:prospective_main} and~\ref{tab:prospective_contrasts} report closed-loop performance and task-paired contrasts across the four operational domains (\texttt{Cascade KG} lowered status-quo cost by $4.83\%$ in Inventory, $22.80\%$ in Staffing, $9.82\%$ in Grid, and $9.87\%$ in Traffic; Section~\ref{sec:contract_gates_results} prices simulation spend). In the original 72-task DES comparison, \texttt{Marginal KG} had higher deployed cost than \texttt{Cascade KG} by $0.169$ SD (Holm $p=0.039$). The other three planned contrasts---against \texttt{Single-slot KG}, \texttt{Target-LOO KG}, and \texttt{CA-TS}---did not resolve pooled cost differences (Holm $p\ge0.382$).

Adding the 14 grid markets gave a pooled advantage for \texttt{Cascade KG} of $0.159$ SD over \texttt{Marginal KG} (95\% interval $[0.052,0.266]$, Holm $p=0.017$; in Staffing, where warm safe archives and $\widehat S(\mathcal{D}_N)$ already certify $48/48$ runs, the contrast was $+0.0016$, $p=0.859$). Decomposing via the single-slot intermediate arm gave $0.098$ SD for \texttt{Marginal KG} versus \texttt{Single-slot KG} (unadjusted $p=0.069$; holding cost-sorted targets fixed in \texttt{Matched screen} gave $+0.053$ SD, $[-0.034,0.140]$, $p=0.229$, which did not resolve the contribution of scoring alone) and $0.060$ SD for \texttt{Single-slot KG} versus \texttt{Cascade KG} (Holm $p=0.296$; $+0.0605$ in Table~\ref{tab:prospective_contrasts}). To test whether a fixed interior cap approximates finite-test alignment at $K_0=112$, we ran \texttt{Marginal KG} with its search cap tightened to two interior targets while holding the prior, proposal generator, and $\alpha=0.05$ three-slot verifier fixed (Table~\ref{tab:prospective_contrasts}, Panel~A; at small $k_0^\star=1$, Beta$(2,111)$ right-skewness places $k_0^\star/K_0 = 1/112 = 0.00893$, pass power $0.736$, below the 50\%-power median $0.01494$). Tightening to $\alpha' = 0.01494$ recovered $+0.125$ SD (an estimated $79\%$ of the nominal-cap gap; $[-0.002,+0.252]$, $p=0.054$; $156/172$ certified; Grid $+0.172$ SD, $p=0.021$), leaving $+0.034$ SD versus \texttt{Cascade KG} ($[-0.062,+0.130]$, $p=0.484$), whereas tightening further to $\alpha' = 1/112$ overshot on tight-margin tasks, recovering $+0.043$ SD ($p=0.415$) and leaving \texttt{Cascade KG} ahead by $+0.116$ SD ($[+0.003,+0.229]$, diagnostic $p=0.045$). Thus median-power tightening captures most of the nominal-cap gap, while pass-power embedding integrates over posterior risk without a surrogate cap.

The clearest closed-loop evidence for multi-slot lookahead comes from the 24 constructed facility-sizing networks (\texttt{FACSIZE-Ext}, status-quo anchor $2.7980$, finite $400$-candidate reference \texttt{Ref-400} $=2.3324$; all arms share $136$ search calls and the identical three-slot terminal verifier while differing in realized verification calls, distinguishing this acquisition comparison from the single-slot verifier controls in Section~\ref{sec:contract_gates_results}; Companion Tables~\ref*{tab:frontier_oracle} and~\ref*{tab:facsize_diagnostics}). Under the warm archive backbone, \texttt{Cascade KG} ($2.7055$, $19.9\%$ anchor-to-\texttt{Ref-400} gap closure, $250.5$ verification calls, $47/48$ certified) reduced native installation cost by $0.0737$ relative to \texttt{Single-slot KG} ($2.7793$, $4.0\%$ closure, $190.3$ verification calls, $47/48$ certified; 95\% CI $[0.0227,0.1248]$, $17$ Cascade / $6$ Single-slot / $1$ tie, raw $p=0.007$, Holm $p=0.013$ in the five-arm benchmark block and $p=0.020$ in the four-arm diagnostic block, breaking even up to $0.00122$ installation units per extra verification call). Unlike the four-domain panel, tightening marginal KG to the 50\%-power cap $\alpha'=0.01494$ did not close this gap ($2.7931$, $1.1\%$ closure, $176.5$ verification calls, $+0.0028$ vs.\ nominal marginal KG's $2.7959$, $p=0.714$; trailing warm \texttt{Cascade KG} by $+0.0875$, $[0.0446,0.1305]$, $18/5/1$, four-arm Holm $p=0.001$). Re-running both acquisitions under the archive-free cold target-only backbone produced an advantage of similar magnitude: cold \texttt{Cascade KG} ($2.6804$, $25.3\%$ \texttt{Ref-400} gap closure or $4.20\%$ native reduction from anchor, $48/48$ certified, $250.0$ verification calls) lowered cost by $0.0749$ relative to cold \texttt{Single-slot KG} ($2.7553$, $9.2\%$ closure, $47/48$ certified, $204.7$ verification calls; $[0.0334,0.1164]$, $20/4/0$, raw $p=0.001$), with an unresolved backbone-by-acquisition interaction ($-0.0012$, $[-0.0632,0.0608]$, $p=0.969$). Thus the multi-slot acquisition gain is observed under both tested backbones with no detected interaction. Bundled warm-versus-cold backbone shifts ($+0.0240$, $p=0.342$ for single-slot; $+0.0252$, $p=0.224$ for cascade) remain statistically unresolved, while cold \texttt{Cascade KG} ($2.6804$, $24.2$\,s descriptive wall time) and archived \texttt{CA-TS} ($2.6829$, $24.7\%$ closure, $46/48$ certified, $7.1$\,s; consuming additional online Cholesky draws) show close observed means ($-0.0025$, $[-0.0547,0.0496]$, $12/12/0$, $p=0.921$) alongside a clear runtime advantage for \texttt{CA-TS}. Search telemetry is consistent with multi-slot lookahead reducing anchor stall: relative to single-slot KG, \texttt{Cascade KG} cut status-quo re-queries from $12.81$ to $2.23$ per $60$ steps under the warm backbone ($5.7\times$) and from $18.44$ to $2.75$ under the cold backbone ($6.7\times$), raised step-$59$ modeled eligible evaluated counts ($a_0\ge 0.55$) from $3.79$ to $7.96$ (warm) and $4.67$ to $9.29$ (cold), and maintained positive refinement ($0.0072$/$0.0073$) and admission ($0.0056$/$0.0062$) score components (Table~\ref*{tab:facsize_diagnostics}).

\paragraph{Lightweight \texttt{CA-TS}, warm-stack \texttt{Latent NEI}, and multi-slot \texttt{Cascade KG}.}
Across all 86 tasks, archive-free \texttt{CA-TS} yielded an unresolved pooled deployed-cost difference versus \texttt{Cascade KG} ($+0.012$ SD, $[-0.101,0.126]$, $p=0.830$) at $3.5$--$4.3\times$ lower online time in Inventory, Staffing, and Grid ($8.0$--$9.4$\,s vs.\ $32.8$--$34.1$\,s) and $1.8\times$ lower in Traffic ($28.5$\,s vs.\ $52.2$\,s; Table~\ref{tab:prospective_main}). Yet the backends divided by regime: warm \texttt{Cascade KG} led in \textbf{Staffing} ($+0.0643$, Holm $p=0.002$) and \textbf{Inventory} ($+0.0171$, raw $p=0.029$, Holm $p=0.116$), whereas in \textbf{Traffic}---where all $24$ legacy anchors are non-compliant ($63.50\%$ mean violation)---\texttt{CA-TS} led the six main procedures in certification ($41/48$ vs.\ $35/48$ for \texttt{Cascade KG}, $30/48$ for \texttt{Marginal KG} and \texttt{Lite}), deployed cost ($1.0598$ vs.\ $1.0790$, Holm $p=0.463$), operating violation ($12.91\%$ vs.\ $21.07\%$--$31.66\%$, including $22.63\%$ for \texttt{Cascade KG}), and compliance-penalized loss $\calL_{\mathrm{comp}}(\rho_{\rm pen}=2)$ ($1.3622$ vs.\ $1.5644$--$1.8423$; Companion Table~\ref*{tab:surge_compliance}).

Warm-stack \texttt{Latent NEI} (substituting $32$-draw nominal $p\le 0.05$ noisy expected improvement inside the identical warm archive prior, proposal pool, and three-slot verifier) likewise proved competitive and faster ($16.2$\,s vs.\ $38.9$\,s pooled online time; Table~\ref*{tab:frontier_oracle}). Pooled across $86$ tasks, \texttt{Latent NEI} minus \texttt{Cascade KG} averaged $+0.099$ SD ($[-0.005,+0.202]$, raw/Holm $p=0.061$, Wilcoxon $p=0.487$; $42$ tasks favoring \texttt{Latent NEI}, $41$ \texttt{Cascade KG}, $3$ ties). It posted slightly lower observed means in Staffing ($2.5501$ vs.\ $2.5649$) and Grid ($0.0565$ vs.\ $0.0575$), but certified fewer Traffic streams ($30/48$ vs.\ $35/48$, $+0.0271$, $[0.0019,0.0523]$, raw $p=0.036$, Holm $p=0.073$), driving $+0.104$ SD of the pooled gap versus $-0.005$ SD across the other $62$ tasks. Abstention under non-compliant Traffic anchors ($8.45\%$--$97.50\%$ risk) pushed \texttt{Latent NEI}'s all-stream operating violation to $31.34\%$ versus $22.63\%$ for \texttt{Cascade KG} and $12.91\%$ for \texttt{CA-TS} despite zero certified audit exceedances---consistent with a $2.21\%$ Slot-0 pass rate at nominal $5\%$ risk. Section~\ref{sec:matched_results} isolates the cold-start acquisition contrast directly.

Among external baselines sharing $\psi(x)$, \texttt{MISO} had higher pooled deployed cost than \texttt{Cascade KG} ($+0.168$ SD, Holm $p=0.007$), while pooled intervals for summary \texttt{cKG} and \texttt{RGPE} included zero (Companion Table~\ref*{tab:frontier_oracle}). Summary \texttt{cKG} trailed \texttt{Cascade KG} in inventory ($24/48$ vs.\ $47/48$ certified) and staffing, whereas in traffic external summary \texttt{cKG} certified $43/48$ runs at mean cost $1.0421$ ($371.5$ calls). The larger gain over raw-input \texttt{cKG} ($+0.628$ SD) combines representation and search changes.

\paragraph{Representation and acquisition.}
A crossed factorial held initialization, proposals, fitting, nomination, and three-slot verification fixed, crossing GP input (raw vs.\ $\psi$) with query rule (full-pool \texttt{cKG} vs.\ myopic utility). Across 86 tasks, summary inputs reduced cost by $0.448$ SD averaged over rules, and \texttt{cKG} reduced cost by $0.343$ SD averaged over inputs, with a positive interaction of $0.249$ SD ($[0.052,0.446]$, Holm $p=0.014$). Within full-pool \texttt{cKG}, switching from raw controls to public summaries lowered deployed cost by $0.572$ SD ($[0.412,0.733]$), whereas switching between summary \texttt{cKG}, \texttt{CA-TS}, and \texttt{Cascade KG} at fixed $\psi$ produced much smaller differences (Table~\ref{tab:decision_factor}).

\begin{figure}[!htbp]\centering
\includegraphics[width=\linewidth]{figures/fig1_prospective_eckg.pdf}
\caption{(a)~Task-paired four-domain deployed-cost comparisons against \texttt{Cascade KG} across $n=86$ tasks (within-domain status-quo SD, 95\% CI; terminal checks cover 72 DES tasks). (b)~Task-paired ($n=86$, 172 streams) equal-budget single-slot verification across minimal-sample full-$\delta$ landmarks $K \in \{59,\dots,386\}$ on frozen trajectories (solid line and shaded 95\% CI; hollow diamonds at budget matches $K=253, 380$) overlaid with fair single-slot re-nominations (filled orange diamonds) and safeguarded closed-loop co-designed single-slot KG ($a_0\ge 0.55$, green squares) at $K=253, 260$.}\label{fig:prospective_eckg}
\end{figure}

\subsection{Equal-budget multi-slot verification and simulation pricing}\label{sec:contract_gates_results}
Theorem~\ref{thm:cascade_vs_single} predicts that extra single-slot draws eliminate sampling error on safe primaries, but cannot rescue an epistemically unsafe primary ($q_0 > 0$) when a viable backup exists ($h_{01} > 0$). Fixing all $172$ \texttt{Cascade KG} trajectories and primary nominees ($n=86$, $\mathrm{df}=85$), we evaluated full-$\delta$ ($\alpha = \delta = 0.05$) single-slot tests across $K \in \{59,\dots,386\}$ on identical verification streams (Table~\ref{tab:equal_budget_terminal}, Figure~\ref{fig:prospective_eckg}(b)). The three-slot cascade ($155/172$ certified; $389.1$ fixed-block / $342.0$ prefix-curtailed calls, $341.5$ in live coupled streaming) outperformed frozen single-slot tests across all landmarks: by $+0.201$ SD at $K=93$ ($229$ calls, $129/172$, $p<0.001$), $+0.106$ SD at $K=234$ ($370$ calls, $p=0.003$), $+0.124$ SD at mean-matched $K=253$ ($389$ calls, $140/172$, $p<0.001$), $+0.087$ SD at tight $K=260$ ($396$ calls, size $0.0498$, $p=0.005$), and $+0.070$ SD at the worst-case cap $K=380$ ($516$ calls, $146/172$, $p=0.017$; $k^\star=11$ enters at $K=361$). Decomposing $S_{253,6}-G = (S_{253,6}-S_{112,1}) + (S_{112,1}-U) + (U-G)$ isolates the $28$ unguarded fallback rescues ($U$) and $35$ dual-pass guard overrides ($G$): holding $(112,1)$ fixed, unguarded rescue $U$ ($304.3$ mean calls) lowers cost by $+0.198$ SD ($p<0.001$) and retains $+0.110$ SD over $S_{253,6}$ ($p=0.003$) in $84.7$ fewer mean calls, while the Slot-1 guard adds $+0.015$ SD ($p=0.009$). Independent primary-risk audits on the $28$ rescued streams ($2{,}000$ DES / $8{,}000$ Grid draws; Section~\ref*{ec:terminal_replay}) spanned $0.275\%$--$6.400\%$ (median $2.475\%$, $18/28$ above $1.494\%$, $5/28$ above $5\%$), reflecting both finite-sample rejections and boundary misses.

Domain curves mirror Theorem~\ref{thm:cascade_vs_single}(b). Frozen primaries exceeded $5\%$ audit risk on $3/48$ Inventory and $1/48$ Staffing streams versus $6/28$ Grid and $10/48$ Traffic streams. Raising $K$ from $93$ to $380$ lifted Inventory ($34/48 \to 42/48$, $+0.143 \to +0.045$ SD) and Staffing ($45/48 \to 47/48$, $+0.170 \to +0.058$ SD), whereas Grid stayed at $21/28$ across every Table~\ref{tab:equal_budget_terminal} budget from $K=93$ to $386$ ($+0.131$ SD behind $25/28$; momentarily $22/28$ at $K=153$--$162$), and Traffic preserved a $+0.073$ SD cascade edge at $K=380$ ($36/48$ vs.\ $35/48$).

To remove two asymmetries in these initial controls---reusing backup-discounted three-slot primaries on frozen paths, and omitting the $a_0\ge 0.55$ safeguard in closed-loop co-design---we ran four paired fair single-slot controls across all $172$ streams ($n=86$ task-weighted contrasts, $\mathrm{df}=85$, weights $24/86$ per DES domain and $14/86$ Grid; Table~\ref{tab:equal_budget_terminal}, Figure~\ref{fig:prospective_eckg}(b)). Re-nominating a single-slot primary on frozen $\mathcal{F}_N$ with $a_0 \ge 0.55$ against $J$ changed $18/172$ nominees ($17/86$ tasks), shifting pooled cost by $-0.005$ SD ($[-0.014,+0.004]$, $p=0.285$) at $K=253$ and $-0.003$ SD ($[-0.010,+0.004]$, $p=0.378$) at $K=260$ versus the frozen replay. The cascade retained $+0.119$ SD at $K=253$ ($[+0.048,+0.190]$, raw $p=0.001$; $141/172$; $+0.105$ SD vs.\ $U$, $p=0.005$) and $+0.084$ SD at $K=260$ ($[+0.023,+0.145]$, raw $p=0.007$; $143/172$; $+0.070$ SD vs.\ $U$, $p=0.026$), with lower observed cascade mean loss in all four domains (all four individual domain CIs crossed zero). In closed-loop single-slot KG co-designed from step $n=0$, adding the $a_0\ge 0.55$ safeguard changed $12/172$ ($K=253$) and $10/172$ ($K=260$) nominees versus unthresholded co-design (pooled shifts $+0.001$ SD, $[-0.017,+0.018]$, $p=0.935$, and $-0.009$ SD, $[-0.021,+0.003]$, $p=0.157$), leaving safeguarded co-design behind the cascade by $+0.202$ SD at $K=253$ ($[+0.082,+0.322]$, raw $p=0.001$; $139/172$; $+0.187$ SD vs.\ $U$, $p=0.002$) and $+0.169$ SD at $K=260$ ($[+0.058,+0.281]$, raw $p=0.003$; $143/172$; $+0.155$ SD vs.\ $U$, $p=0.007$; Holm sensitivity across all eight focal fair-control tests keeps $p < 0.027$). Safeguarded co-design trailed in Staffing ($+0.204, +0.203$ SD, raw $p\le 0.040$), Traffic ($+0.472, +0.400$ SD, raw $p\le 0.027$), and Grid ($21/28, 20/28$), whereas Inventory at $K=260$ gave an unresolved point estimate favoring single-slot ($-0.027$ SD, $[-0.098,+0.043]$, $p=0.434$; both $47/48$ certified). Consistent with Theorem~\ref{thm:cert_price}, mean certified audit risk edged higher at larger $K$ ($0.58\%$--$0.79\%$, 90th pct.\ $1.54\%$--$2.10\%$, vs.\ $0.54\%$ and $1.46\%$ for cascade), with $0$ verification-law exceedances across all four controls alongside $4, 4, 3, 6$ disjoint historical-block Grid operating-audit exceedances (max $10.94\%$ at safeguarded $K=260$; ledger fees in Section~\ref*{ec:terminal_replay}).

Table~\ref{tab:decision_price} prices search and verification together via $100L/A + uB/100$, charging $u\%$ of the domain's mean status-quo cost $A$ per $100$ calls (noting that abstention can retain an unsafe status quo). At $u=1\%$, the staffing difference between \texttt{Marginal KG} and \texttt{Cascade KG} changes sign, while \texttt{Cascade KG}'s advantage over \texttt{CA-TS} in staffing remains near two percentage points. Against the shorter $K=93$ single-slot test ($229$ calls), break-even prices per $100$ calls for the cascade ($389.1$ calls) are $0.78\%$ in Inventory, $1.15\%$ in Staffing, $2.39\%$ in Grid, and $1.12\%$ in Traffic. At $K=253$ ($389.0$ calls vs.\ $389.1$ pooled for the cascade), Staffing uses $23.2$ fewer cascade calls and favors three slots at every positive price, while Traffic ($408.6$ calls), Inventory ($390.8$), and Grid ($392.7$) retain positive priced gains up to $5.08\%$, $44.6\%$, and $105.5\%$ per $100$ calls, respectively (wall time in Companion Table~\ref*{tab:contract_gates}).

An exploratory reallocation using $100$ adaptive search steps and a shorter zero-violation test lowered staffing cost from $2.565$ to $2.549$ (Holm $p=0.002$) but certified fewer traffic runs ($33$ vs.\ $35$ of $48$). Confirming Theorem~\ref{thm:vkg_safety}, sequential curtailment saved $3.1\%$--$33.0\%$ of verification calls on frozen-block prefix replays and $4.8\%$--$33.5\%$ in live coupled streaming runs across domains while matching full-block decisions on all $172/172$ streams.

\subsection{What do the archives and summaries contribute?}\label{sec:matched_results}\label{sec:terminal_replay}\label{sec:two_mechanisms_results}
On $72$ newly generated unseen DES tasks, learned mode-specific variances improved constraint-shape prediction relative to an isotropic prior, and the archive prior reduced primary pass-power mean squared error (MSE) by roughly $5\%$ relative to a target-only GP (Holm $p=0.042$ under two-replication probes and $0.087$ under four; replacing $\psi(x)$ with generic policy features raised pass-power MSE by $0.0273$ vs.\ $0.00558$ from dropping the prior, while diagonal and full covariance were indistinguishable at $M_{\mathrm{src}}=6$; Companion Table~\ref*{tab:direct_prop}).

After the eight initial policies ($16$ replications), the release condition $\max(\eta_f,\eta_g)\ge 0.65$ suppressed source templates in the first adaptive pool on $145$ of $172$ runs (recomputed dynamically at each fit) while retaining continuous weights $1-\eta$ in the posterior (e.g., $47.1\%$ mean objective-slope weight in Inventory; Section~\ref*{ec:posterior_spec} shows how slope shift and variance misspecification raise $\|R\|^2$). Holding the cold-start inventory basis fixed, the full prior saved $0.0129$ units over a weak prior ($[-0.0044,0.0303]$, Holm $p=0.136$); in staffing, the warm configuration saved $0.0453$ units over the cold prior (unadjusted $p=0.0026$) by jointly changing initial points, templates, and variance priors. Comparing archive-free \texttt{CA-TS} directly against target-only cold-start \texttt{Cascade KG} across all $86$ tasks isolates acquisition without archive transfer: \texttt{CA-TS} minus cold \texttt{Cascade KG} averaged $-0.025$ SD ($[-0.116,+0.066]$, $p=0.585$; staffing $2.6293$ vs.\ $2.6082$, compared with $2.5649$ for warm \texttt{Cascade KG}), so neither contrast isolates an independent closed-loop gain for coefficient covariance (Table~\ref*{tab:metaprior_decomp}). A cross-budget sweep across $N \in \{8,15,30,60\}$ likewise favored the complete warm configuration at $N=15$ in staffing ($2.535$ in $254.4$ calls vs.\ $2.596$ in $385.1$ calls for $N=60$ \texttt{CA-TS}), while longer target-only search achieved lower mean cost in the other three domains (Tables~\ref*{tab:ablations} and~\ref*{tab:amortization}).

\subsection{Upstream binary-indicator facility model, Model~B validation, and sensitivity}\label{sec:native_sensitivity}
The single-instance upstream \texttt{SimOpt FACSIZE-1} benchmark ($8$ paired streams) probes the binary-indicator likelihood regime of Section~\ref{sec:model}. Because each replication returns $I_\ell \in \{0,1\}$, feeding $Y_g = I_\ell - 0.05$ into the continuous Gaussian-margin link maps even an exact mean at $q = 0.05$ to $\Phi(0) = 0.50$ (and $q=0.01$ to $\Phi(-0.402) = 0.344$), collapsing predicted pass power near zero. Consequently, Gaussian-link \texttt{Cascade KG} ($897.70$, $8/8$ certified, five retaining status quo $900$), \texttt{CA-TS} ($899.81$, $8/8$ certified), and single-slot/marginal KG ($871.30$, $5/8$ certified) stayed near the status quo, and one-at-a-time sensitivity sweeps over the release threshold ($0.50, 0.65, 0.80$), variance buffer ($0.175, 0.35, 0.70$), and contender cap ($8, 16, 32$) shifted Gaussian-link \texttt{Cascade KG} by at most $1.65$ units (Table~\ref{tab:native_facility}).

Pairing Model~B's binomial likelihood with a Laplace Probit-GP constraint surrogate $V_i \sim \mathrm{Binomial}(r_i, \Phi(Z(x_i)))$, target-only Mat\'ern-$5/2$ objective GP, and probit-adapted scoring on the matched cold-DCT \texttt{CA-TS} streams, pool generator, budget, and certification contract (Section~\ref*{ec:impl_details}) removes this distortion across both backends. Probit-GP \texttt{CA-TS} lowered mean cost to $734.31$ ($-163.39$ vs.\ Gaussian \texttt{Cascade KG}, $[-224.50,-102.27]$, $p=0.0004$, $7/0/1$ W/L/T, exact sign-flip $p=0.0156$; $-165.49$ vs.\ matched Gaussian \texttt{CA-TS}), certifying $7/8$ streams with $0/7$ audit point estimates above $5\%$ ($0.07\%$--$0.92\%$, four rescues). Probit-GP \texttt{Cascade KG} attained $734.86$ ($-162.85$ vs.\ Gaussian \texttt{Cascade KG}, $[-237.29,-88.40]$, $p=0.0013$, $8/0/0$, sign-flip $p=0.0078$; $-164.95$ vs.\ Gaussian \texttt{CA-TS}; $+0.54$ vs.\ Probit \texttt{CA-TS}, $p=0.991$), certifying $8/8$ streams with $0/8$ audit exceedances ($0.00\%$--$1.57\%$, three rescues) in $209.5$ vs.\ $241.5$ test calls (Table~\ref{tab:native_facility}; replacing nine-node with $97$-node quadrature or adaptive integration across all $16$ terminal states changed $0/16$ nominees or shortlists, Section~\ref*{ec:impl_details}). A $16{,}000$-draw audit across $21$ equal-capacity points ($165$--$215$ units/site) illustrates Corollary~\ref{cor:gate_ranking}: the cheapest point with audit risk $\le 5\%$ ($192.5$ units, risk $4.90\%$) had $2.44\%$ pass power, whereas maximizing saving times pass power selected $215$ units ($1.33\%$ risk, $55.97\%$ pass power), matching the interior capacities certified online ($216.6$--$294.3$ mean units/site).

\subsection{Limitations and operating risk}\label{sec:eligible_queries}\label{sec:broad_results}
Three limits warrant emphasis. First, heuristic nomination and screening can match restricted maximization via decision agreement or flat surfaces (Section~\ref{sec:theory}): a $16$-contender cap retained $99.8\%$ of cap-$64$ mean single-slot value on $24$ frozen states while admitting the unrestricted winner on only $1/6$ late staffing states, and diagonal single-slot \texttt{Lite} saved $26$ s per run on safe-anchor inventory and staffing at $+0.053$ SD higher pooled cost, with an unresolved contrast across initial $\mathcal{F}_0$-median pass-power strata ($\hat a_{0,\mathrm{med}} < 0.25$ evaluated on both the $160$-policy production pool $\mathcal{C}_0$ and a fixed-template diagnostic pool; Table~\ref{tab:prospective_contrasts}, Panel~B). Second, certification guarantees apply strictly to the verification law $\mathbb{Q}_t^{\mathrm{ver}}$: on Grid, $0/25$ certified runs exceeded $5\%$ on the verification pool, whereas $4/25$ exceeded $5\%$ in point estimate ($2/25$ in full CI) on a disjoint historical block pool; in Traffic, microscopic \texttt{SUMO} checks at $N=15$ favored the single-slot archive configuration \texttt{Archive KG} ($0.9439$ vs.\ $0.9696$ for \texttt{CA-TS}, $8/16$ vs.\ $5/16$ certified; Table~\ref*{tab:live_sumo}), and abstention on non-compliant status-quo plans retains legacy violation risk. Third, domain summaries encode structural knowledge (on the 24 facility networks, three load-group features determine expected nominal cost with $10^{-4}$ observation noise SD), only Grid uses measured field series, and the binary Probit-GP test covers a single three-facility \texttt{SimOpt} instance ($8$ streams) in which likelihood, objective fit, and probit-adapted nomination change jointly, bounding claims of universal gains from archive transfer or multi-slot lookahead without informative summaries.

```


## FILE: `sections/08_conclusion.tex`
```latex
\section{Conclusion}\label{sec:conclusion}

Requiring an independent finite-sample certification test reshapes chance-constrained simulation optimization. On smooth cost--risk frontiers with positive boundary saving and shadow price, $O(K^{-1/2})$ boundary sequences incur $\Omega(1)$ deployment regret as $K\to\infty$, whereas certification-optimal risk backs off by $\Theta(\sqrt{(\log K)/K})$ (Theorem~\ref{thm:cert_price}, with exact Beta--Binomial elasticity governing small-$k^\star$ finite budgets). Under epistemic primary boundary risk and a viable backup, an unguarded two-slot cascade asymptotically outperforms primary-only testing and obeys an exact finite-budget threshold (Theorem~\ref{thm:cascade_vs_single}). Idealized unscreened \texttt{Cascade KG} and unthresholded single-draw \texttt{CA-TS} are almost surely consistent on finite menus (Theorem~\ref{thm:consistency}), while pathwise-curtailed binomial verification guarantees verification-law familywise error control (Theorem~\ref{thm:vkg_safety}).

Empirically, public operational summaries deliver the largest gain over raw-space constrained BO ($+0.572$ SD within \texttt{cKG}), and \texttt{Cascade KG} saves $0.159$ SD over nominal \texttt{Marginal KG} across $86$ tasks (Holm $p=0.017$; $\alpha'=0.0149$ tightening recovers an estimated $79\%$, whereas $1/112$ overshoots). Archive-free \texttt{CA-TS} offers a fast, robust default ($1.8$--$4.3\times$ lower runtime, $+0.012$ SD pooled, $p=0.830$), excelling on binary-indicator \texttt{SimOpt FACSIZE-1} ($734.31$, $7/8$, alongside $734.86$, $8/8$ for Probit-GP \texttt{Cascade KG}) and non-compliant Traffic anchors ($41/48$ certified, $12.91\%$ operating violation vs.\ $22.63\%$ for \texttt{Cascade KG}; warm \texttt{Latent NEI} is likewise fast and competitive at $+0.099$ SD, $p=0.061$, yet certifies $30/48$ in Traffic). Conversely, \texttt{Cascade KG} leads under warm Staffing ($2.5649$ vs.\ $2.6293$) and outperforms single-slot lookahead on $24$ joint-stockout facility networks under both warm ($+0.0737$, Holm $p=0.020$) and cold ($+0.0749$, $p=0.001$) backbones where $\alpha'=0.0149$ tightening falls short ($+0.0875$, Holm $p=0.001$), reaching observed proximity to \texttt{CA-TS} under the cold backbone ($2.6804$ vs.\ $2.6829$, $p=0.921$, $24.2$ vs.\ $7.1$\,s). Across $86$ tasks, three-slot certification outperforms equal-budget full-$\delta$ single-slot controls on fair frozen re-nominations ($+0.119$ and $+0.084$ SD, $p\le 0.007$), safeguarded co-design ($+0.202$ and $+0.169$ SD, $p\le 0.003$; Inventory $K=260$ unresolved at $-0.027$ SD), and the $K=380$ cap ($+0.070$ SD, $p=0.017$).

```


## FILE: `sections/09_electronic_companion.tex`
```latex
\ECSwitch
\ECHead{Electronic Companion: Notation, Proofs, Exposure Specifications, Audit Provenance, and Extended Benchmarks}

\section{Summary of Principal Notation and Complete Mathematical Proofs}\label{ec:proofs}

Table~\ref{tab:ec_notation} summarizes principal notation across problem formulation, offline prior, online posterior, and certification.

\begin{table}[!htbp]
\centering
\caption{Summary of principal notation across problem formulation, offline prior, online posterior, and certification.}\label{tab:ec_notation}
\scriptsize
\setlength{\tabcolsep}{4.5pt}
\renewcommand{\arraystretch}{0.96}
\begin{tabular}{llp{9.2cm}}
\toprule
\textbf{Symbol} & \textbf{Domain / Value} & \textbf{Definition} \\
\midrule
$m \in \{1,\dots,M_{\mathrm{src}}\}, t$ & Task indices & Historical source tasks ($M_{\mathrm{src}}=6$ baseline) and unseen target task $t$ ($d_m \neq d_t$; $k$ indexes any task). \\
$x \in \cX_k = [0,1]^{d_k}$ & Policy vector & Continuous control schedule ($d_k = h_k H_k$, facility capacities, or signal phases); status quo $x_t^{\mathrm{sq}}$. \\
$J_k(x), g_k(x), v_{k,c}(x)$ & Real / $\R_+$ & True mean cost, centered constraint mean, and state-dependent variance ($c \in \{f, g\}$) under $\mathbb{Q}_k$. \\
$p_t(x), \alpha, \delta$ & $[0,1]$ ($0.05, 0.05$) & True violation probability $\Prob_{\mathbb{Q}_t}(Y_{t,g,\ell}(x) > 0)$, risk cap $\alpha$, and familywise certification error budget $\delta$. \\
$\mathcal{D}_n, \mathcal{F}_n, r_i, \nu_n$ & Online history & Evaluated policy set at step $n$ ($N_0=8, N=60, m_{\mathrm{batch}}=2$), filtration, replication count, and $\sum_{r_i\ge 2}(r_i-1)$. \\
$\Xi_k(x) = (\psi, A_{\mathrm{local}}, N_{\mathrm{shared}})$ & $\R^{12}\times\R_+^4\times\R_+^3$ & Public nominal rollout summary (or simulator-free $\psi^{\mathrm{generic}}$) and local/regime volatility bases. \\
$\tilde{\phi}(x), \mu_{0,c}, \widehat{\Sigma}_{0,c}^{\mathrm{stab}}$ & $\R^{d_\phi}$ ($d_\phi=9$) & Active orthonormal spectral basis (eight slopes plus intercept), source prior mean, and $\omega_{\mathrm{src}}$-shrunk covariance. \\
$\hat{\gamma}_{t,c}, \hat{v}_c(x), \bar{v}_g(x)$ & $\R_+^{14}$, $\R_+$ & Within-policy NNLS heteroscedastic variance decomposition (HVD) weights~\eqref{eq:hvd_map}, variance fit, and buffered constraint variance. \\
$r_{\perp,c}(x), S_{k,c}^2(x)$ & $\R_+$ & Diagonal residual variance floor ($10^{-10}$ on active archive-release fits, $10^{-4}$ on target-only fits) and centered sum of squares. \\
$\mathcal{I}_{n,c}, \eta, \eta_I$ & Subspace, $[0,1]$ & Identifiable target Fisher eigenspace~\eqref{eq:fisher_whitening} and positive-part Mallows slope/intercept weights~\eqref{eq:sure_closed_form}. \\
$(K_0,K_1,K_2), k^\star, \tau_i$ & $(112,128,140), 1$ & Fresh verification slot caps, allowed violations per slot, and sequential curtailment stopping time. \\
$F_{K_i,k_i^\star}(p), a_i(x)$ & $[0,1]$ & Exact binomial pass probability $\operatorname{BinomCDF}(k_i^\star; K_i, p)$ and posterior expected pass power. \\
$\widehat S(E), U(S), V(q)$ & Cascade lookahead & Ordered nomination from the eligible set, working-model expected saving~\eqref{eq:working_cascade_utility}, and one-step query score~\eqref{eq:eckg_score} (up to 16 contenders). \\
$\widehat{F}_U(V)$ & $[0,1]$ & Minimum-variance unbiased hypergeometric U-statistic for $F_{112,1}(p_t(x))$ from $400$ audit draws. \\
\bottomrule
\end{tabular}
\end{table}

\subsection{Fitted variance and coefficient updates}\label{ec:posterior_spec}
We give the construction for each head $c\in\{f,g\}$. An evaluated policy $x_i$ with a nonrandom replication count $r_i \ge 2$ (conditional on design choice) has centered sum of squares $S_{i,c}^2$ and unbiased sample variance $s_{i,c}^2 = S_{i,c}^2/(r_i-1)$. Over the nonnegative heteroscedastic variance decomposition (HVD) basis $u_{\mathrm{HVD}}(x_i) \in \R_+^{14}$ (Section~\ref*{ec:archive_fit}), the fitted coefficients solve
\begin{equation}\label{eq:hvd_map}
 \min_{\gamma\ge0}\ \sum_{i:r_i\ge2}(r_i-1)\big(s_{i,c}^2 - u_{\mathrm{HVD}}(x_i)^\top\gamma\big)^2 + \rho_{\mathrm{var}}\|\gamma-\gamma_{0,c}\|^2,
\end{equation}
yielding $\hat v_c(x) = \max\{u_{\mathrm{HVD}}(x)^\top\hat\gamma_{t,c}, 10^{-10}\}$. Here $\nu = \sum_{r_i\ge 2}(r_i-1)$ and $N_{\mathrm{rep}}^{\mathrm{src}}$ counts replicated source records ($\ge 6$ required for source regularization). On the archive-prior branch, $\rho_{\mathrm{var}} = (1-\eta_g)\min\{3, .5 + 2.5 N_{\mathrm{rep}}^{\mathrm{src}}/36\}/(1 + .10\nu)$; on the target-only branch, $\rho_{\mathrm{var}} = .5$ with $\gamma_{0,c} = [\operatorname{med}_i(s_{i,c}^2), 0,\dots,0]^\top$ when $\ge 1$ policy has $r_i \ge 2$ (before any policy has $r_i \ge 2$, the target-only fallback sets $\hat\gamma_{t,c} = [\max\{0.05\widehat{\Var}(y_c), 10^{-8}\}, 0,\dots,0]^\top$ for $|\mathcal{D}_n|\ge 2$ and $[10^{-4},0,\dots,0]^\top$ for $|\mathcal{D}_n|=1$). After NNLS, $\hat\gamma_{t,c,0}$ is floored at $\max\{.02\operatorname{med}_i(s_{i,c}^2), 10^{-10}\}$. For constraint link evaluation, the degrees-of-freedom-buffered variance is $\bar v_g(x) = \max\{\hat v_g(x)(1 + .35/\sqrt{\max(1,\nu)}) + b_g, 10^{-8}\}$, where $b_g$ equals the archive residual floor $\underline{b}_{0,g}$ (capped at $.20\operatorname{med}_{x\in\mathcal{C}_n}\hat v_g(x)$ once $\nu \ge 4$) on un-released archive fits and $.05\operatorname{med}_{x\in\mathcal{C}_n}\hat v_g(x)$ on target-only or released fits.

With precision $W=\operatorname{diag}(r_i/\hat v_c(x_i))$, let $\bar y,\bar\phi$ be the precision-weighted policy means of the response and active slope features, $X$ the centered active-feature matrix, and $\tilde y=y-\bar y\mathbf1-X\mu_{0,s}$ the residual from the source slope mean. Suppressing $n,c$:
\begin{align}
 X^\top W X=Q\Lambda Q^\top,\qquad
 R_j&=\Lambda_j^{-1/2}q_j^\top X^\top W\tilde y,
 \quad \Lambda_j>\max\{10^{-5}\operatorname{tr}(\Lambda_+),10^{-8}\},\label{eq:fisher_whitening}\\
 \eta&=(1-m/\|R\|^2)_+,\qquad
 \eta_I=\left(1-\{(\mathbf1^\top W\mathbf1)(\bar y-\mu_{0,I}-\bar\phi^\top\mu_{0,s})^2\}^{-1}\right)_+ .\label{eq:sure_closed_form}
\end{align}
Here $m$ counts retained directions ($\eta = 0$ when $|\mathcal{D}_n| < 4$ or $m = 0$; $\eta_I = 0$ when $|\mathcal{D}_n| < 2$ or the denominator vanishes). With active slope vector $\phi_s(x)$, intercept-augmented vector $\tilde\phi(x)$, and pruned-mode feature vector $w_{\perp,c}(x) = \tfrac12\tilde\varphi_{S_{\mathrm{act}}^c}(\psi(x))\odot\sqrt{\hat e_{\perp,c}}$ (empty on target-only fits), the prior mean and covariance kernel are
\begin{align}
 m_c(x)&=(1-\eta_I)\mu_{0,I}
       +\eta_I[\bar y-(1-\eta)\bar\phi^\top\mu_{0,s}]
       +(1-\eta)\phi_s(x)^\top\mu_{0,s},\label{eq:sure_mean}\\
 \kappa_c(x,x')&=(1-\eta)
   [\tilde\phi(x)^\top\widehat\Sigma_{0,c}^{\mathrm{stab}}\tilde\phi(x')
     +w_{\perp,c}(x)^\top w_{\perp,c}(x')]
  +\eta\tau_c^2\phi_{\mathrm{tgt}}(x)^\top\phi_{\mathrm{tgt}}(x')
  +\sigma_c^2 k_{5/2}(x,x';\ell_c),\label{eq:sure_kernel}
\end{align}
where $\phi_{\mathrm{tgt}}(x)$ stacks $1$ and the first eight target-standardized coordinates of $\psi(x)$, and the Mat\'ern-$5/2$ kernel $k_{5/2}$ uses source-standardized $\psi$ when $\eta < .50$ and target-standardized $\psi$ otherwise. Hyperparameters $(\tau_c^2, \sigma_c^2, \ell_c)$ are selected by exact Gaussian marginal likelihood over the finite grid $\ell_c \in \{0.45, 0.85, 1.50\}$, $\tau_c^2 / \hat s_y^2 \in \{0.15, 0.60, 1.50\}$ ($\{0.15\}$ when $\eta \le 10^{-6}$), and $\sigma_c^2 / \hat s_y^2 \in \{0.04, 0.20, 0.65, 1.40\}$, where $\hat s_y^2 = \max\{\widehat{\Var}(y), \operatorname{med}_i(\hat v_c(x_i)/r_i), 10^{-8}\}$ (in the archive-free target-only and weak-prior branches used by \texttt{CA-TS} and cold-start controls, exact marginal likelihood selects $(\ell_c, \tau_c^2/\hat s_y^2, \sigma_c^2/\hat s_y^2) \in \{0.45, 0.85, 1.50\}\times\{0.15, 0.60, 1.50\}\times\{0.10, 0.50, 1.50\}$ on $y - \phi\mu_0$ with $\hat s_y^2 = \max\{\widehat{\Var}(y), 10^{-3}\}$, or $0.25$ when $|\mathcal{D}_n|<2$). At each iteration $n$, the posterior update first solves~\eqref{eq:hvd_map} using the prior step's shrinkage weight, updates $(\eta, \eta_I)$ and $(\tau_c^2, \sigma_c^2, \ell_c)$, and then resolves~\eqref{eq:hvd_map} whenever at least four policies have $r_i \ge 2$ (switching to target-only variance regularization at any step where $\max(\eta_f, \eta_g) \ge .65$). Because $w_{\perp,g}(x)$ enters~\eqref{eq:sure_kernel} directly in the active archive-release posterior so Bayesian conditioning shrinks pruned-mode uncertainty at observed policies, its separate diagonal floor is set to $r_{\perp,g}(x) = 10^{-10}$ (whereas target-only fits use $r_{\perp,g}(x) = 10^{-4}$ and unconditioned archive diagnostics evaluate $\sum_{j \in S_{\mathrm{act}}^c} [\tilde\varphi_j(\psi(x))]^2 \hat e_{\perp,g,j} + \underline{\sigma}_{\perp,g}^2$).

\begin{lemma}[Gaussian reference risk and finite-moment bound for Mallows shrinkage]\label{thm:sure_uniform}\label{lem:ec_shrinkage}
(a)~In the canonical Gaussian shift model $R = \theta + \xi$ with $\xi \sim N(0, I_m)$ ($m > 2$), minimizing the fixed-weight Mallows proxy $\widehat r(\eta) = (1-\eta)^2\|R\|^2/m + 2\eta - 1$ over $\eta \in [0,1]$ yields~\eqref{eq:sure_closed_form} (omitting the Stein divergence of data-dependent $\eta$; \citealp{stein1981estimation}), while the untruncated estimator $(1 - c/\|R\|^2)R$ has exact normalized risk
\begin{equation}\label{eq:stein_dominance}
 1 + m^{-1}[c^2-2(m-2)c]\,\E_\theta[\|R\|^{-2}],\qquad m>2,
\end{equation}
minimized at $c = m-2$ \citep{james1961estimation,baranchik1970family} and strictly below $1$ at $c = m$ for $m > 4$ (equal to $1$ at $m=4$). Positive-part clipping strictly lowers risk at both constants, and at $\theta = 0$, $\|(1-m/\|R\|^2)_+ R\|^2 \le \|(1-(m-2)/\|R\|^2)_+ R\|^2$ pointwise with strict inequality on $\{m-2 < \|R\|^2 < m\}$, so $m-2$ does not uniformly dominate $m$ after truncation.
(b)~For arbitrary mean-zero errors $R_j = \theta_j + \xi_j$ with variances $\sigma_j^2$, $\bar\sigma^2 = m^{-1}\sum_j\sigma_j^2$, $B = m^{-1}\sum_j\theta_j^2$, $A = m^{-1}\sum_j\theta_j\xi_j$, $L(\eta) = m^{-1}\|\eta R - \theta\|^2$, and $\widehat r(\eta) = m^{-1}(1-\eta)^2\|R\|^2 + (2\eta-1)\bar\sigma^2$ \citep{mallows1973some}, every selector $\hat\eta \in [0,1]$ satisfying $\widehat r(\hat\eta) \le \widehat r(1)$ obeys
\begin{equation}\label{eq:sure_uniform_path}
 L(\hat\eta) - L(1) \le 3\bar\sigma^2 + \frac{9A^2}{2B}\mathbb{I}\{B>0\} \qquad (\text{interpreting } 0/0 \coloneqq 0 \text{ when } B = 0)
\end{equation}
pathwise, and $\E[L(\hat\eta)-L(1)] \le (3 + \frac{9}{2m})\sigma_{\max}^2$ under pairwise uncorrelated errors with $\sigma_j^2 \le \sigma_{\max}^2$.
\end{lemma}

\proof{Proof.}
For~(a), $\operatorname{div}(R/\|R\|^2) = (m-2)/\|R\|^2$ gives~\eqref{eq:stein_dominance}, and pairing $\pm u$ conditional on $\|R\|$ shows $\E[\theta^\top R \mid \|R\|] \ge 0$, proving positive-part improvement. For~(b), setting $u = 1-\hat\eta \in [0,1]$ and subtracting $\tfrac32[\widehat r(\hat\eta)-\widehat r(1)] \le 0$ from $L(\hat\eta)-L(1)$ gives $-\tfrac12 u^2 B - u(2+u)A - (2u + \tfrac12 u^2)m^{-1}\sum_j\xi_j^2 + 3u\bar\sigma^2$, and completing the square in $u\sqrt{B}$ proves~\eqref{eq:sure_uniform_path}.\Halmos
\endproof

Setting $c = m$ retains larger source weight at fixed $\|R\|^2$ and serves as a moment-calibrated heuristic inside the hierarchical GP~\eqref{eq:sure_mean}--\eqref{eq:sure_kernel} rather than a minimax guarantee for the refitted posterior. Because $\E\|R\|^2 = \|\theta+b\|^2 + \operatorname{tr}\Omega$ when $\E R = \theta + b$ and $\operatorname{Cov} R = \Omega$, either slope shift or understated noise variance can trigger $\eta \ge .65$ ($\|R\|^2 \ge m/.35$): in a $2{,}000$-draw calibration at eight design points ($m=3$), a single head released on $3.7\%$ of draws under calibrated zero-shift noise, $54.5\%$ under fourfold understated variance, $41.3\%$ under a mean-zero correlated residual, and $15.8\% \to 59.1\%$ as RMS slope shift rose from $0.5$ to $1.0$ observation SDs.

\subsection{Complete Proofs of Theorems~\ref{thm:cert_price} and~\ref{thm:consistency}}\label{ec:theory_proofs}

\paragraph{Proof of Theorem~\ref{thm:cert_price}.}
\emph{Part (a).} For any $K \ge 1$ and $0 \le k^\star < K$, repeated integration by parts yields the standard binomial--beta identity
\[
 F_{K,k^\star}(p) = \sum_{j=0}^{k^\star}\binom{K}{j}p^j(1-p)^{K-j}
 = \frac{1}{B(k^\star+1, K-k^\star)}\int_p^1 u^{k^\star}(1-u)^{K-k^\star-1}\,du,
 \qquad p \in (0,1).
\]
Let $f_{\mathrm{B}}(u) = [B(k^\star+1,K-k^\star)]^{-1}u^{k^\star}(1-u)^{K-k^\star-1}$ be the $\mathrm{Beta}(k^\star+1, K-k^\star)$ density on $(0,1)$. For $K=1$ and $k^\star=0$, $F_{1,0}(p) = 1-p$ satisfies $(\log F_{1,0})''(p) = -(1-p)^{-2} < 0$ directly. For $K \ge 2$ and $0 \le k^\star < K$, $(\log f_{\mathrm{B}})''(u) = -k^\star/u^2 - (K-k^\star-1)/(1-u)^2 < 0$ on $(0,1)$ since $k^\star \ge 0$, $K-k^\star-1 \ge 0$, and $K-1 \ge 1$. Thus $(\log f_{\mathrm{B}})'$ is strictly decreasing on $(0,1)$ (compare \citealp{bagnoli2005log}): for every fixed $t \in (0, 1-p)$, $p \mapsto \log f_{\mathrm{B}}(p+t) - \log f_{\mathrm{B}}(p) = \int_p^{p+t}(\log f_{\mathrm{B}})'(s)\,ds$ strictly decreases with $p$. Because the upper limit $1-p$ also strictly decreases with $p$ and $f_{\mathrm{B}}(p+t)/f_{\mathrm{B}}(p) > 0$,
\[
 \frac{F_{K,k^\star}(p)}{f_{\mathrm{B}}(p)} = \int_0^{1-p}\frac{f_{\mathrm{B}}(p+t)}{f_{\mathrm{B}}(p)}\,dt
\]
is strictly decreasing on $(0,1)$. Hence $(\log F_{K,k^\star})'(p) = -f_{\mathrm{B}}(p)/F_{K,k^\star}(p)$ is strictly decreasing, proving strict log-concavity of $F_{K,k^\star}$ on $(0,1)$. Continuity of $J^\star$ on $[0,\alpha]$ implies continuity of $V_K(p) = F_{K,k^\star}(p)d(p)$ on compact $[0,\alpha]$ with $V_K(\alpha) = F_{K,k^\star}(\alpha)d(\alpha) > 0$, ensuring at least one maximizer on $[0,\alpha]$, each with $V_K(p) > 0$. On the open interval $I_+ \coloneqq \{p \in (0,1) : d(p) > 0\}$, $d(p) = J(x^{\mathrm{sq}}) - J^\star(p) > 0$ is concave (though $(J(x^{\mathrm{sq}})-J^\star)_+$ can kink where $d=0$), so $\log d(p)$ is concave and $\log V_K(p) = \log F_{K,k^\star}(p) + \log d(p)$ is strictly concave on $I_+$. Because $P_+ \coloneqq \{p \in [0,\alpha] : V_K(p) > 0\}$ is a subinterval containing $\alpha$ on which $\log V_K$ is continuous and strictly concave on its interior, any $p_1 < p_2$ in $P_+$ has midpoint $m = (p_1+p_2)/2 \in I_+$ satisfying $\log V_K(m) > \tfrac12\log V_K(p_1) + \tfrac12\log V_K(p_2)$, proving uniqueness of $p_K^\star \in [0,\alpha]$. Differentiating $\log V_K(p)$ when $p_K^\star \in (0,\alpha)$ yields~\eqref{eq:exact_elasticity}.

\emph{Part (b).} By the Berry--Esseen theorem for $\mathrm{Bin}(K,\alpha)$, $F_{K,k^\star}(\alpha) \le \delta < F_{K,k^\star+1}(\alpha)$ yields
\[
 \hat p_K \coloneqq \frac{k^\star(K,\delta)}{K} = \alpha - \frac{z_\delta\sigma_\alpha}{\sqrt{K}} + O(K^{-1}),
\]
so $0 < k^\star < K$ for large $K$. If $p_K \in [0,1]$ satisfies $\sqrt{K}(\alpha - p_K)/\sigma_\alpha \to c \in \R$, then $p_K \to \alpha$, $d(p_K) \to d_0$, and $(k^\star - Kp_K)/\sqrt{Kp_K(1-p_K)} \to c - z_\delta$; Berry--Esseen on $\mathrm{Bin}(K,p_K)$ gives $F_{K,k^\star}(p_K) \to \Phi(c-z_\delta)$ and $J_{\mathrm{deploy}}(K,p_K) - J^\star(\alpha) \to d_0\bar\Phi(c-z_\delta) > 0$ (equal to $\tfrac12 d_0$ at $p_K = \hat p_K$). If $\limsup_{K\to\infty}\sqrt{K}(\alpha - p_K) \le 0$ with $p_K \to \alpha$, monotonicity against $\alpha - \varepsilon\sigma_\alpha/\sqrt{K}$ as $\varepsilon \downarrow 0$ gives $\limsup_{K\to\infty} F_{K,k^\star}(p_K) \le \delta$ and $\liminf_{K\to\infty}[J_{\mathrm{deploy}}(K,p_K) - J^\star(\alpha)] \ge (1-\delta)d_0 > 0$.

Now consider $\arg\max_{p\in[0,1]} V_K(p)$ for large $K$. Let $\bar d \coloneqq \sup_{p\in[0,1]} d(p) < \infty$, set $C_0 \coloneqq \max\{2\sigma_\alpha, 2\}$, and test $p_K^{\mathrm{ref}} \coloneqq \alpha - C_0\sqrt{(\log K)/K}$: for large $K$, $\hat p_K - p_K^{\mathrm{ref}} \ge \tfrac12 C_0\sqrt{(\log K)/K} \ge \sqrt{(\log K)/K}$, so Hoeffding's inequality gives $1 - F_{K,k^\star}(p_K^{\mathrm{ref}}) \le \exp(-2K(\hat p_K - p_K^{\mathrm{ref}})^2) \le K^{-2}$ and $V_K(p_K^{\mathrm{ref}}) = d_0 - C_0\lambda\sqrt{(\log K)/K} + o(\sqrt{(\log K)/K})$. Three outer regions are strictly suboptimal for large $K$: (i)~picking $\eta > 0$ in the $C^2$ neighborhood of $\alpha$ with $d(\alpha+\eta) \le \frac{1+\delta}{2\delta}d_0$ (valid for all $\delta \in (0,1)$ since $\frac{1+\delta}{2\delta} > 1$), monotonicity gives $V_K(p) \le \delta d(\alpha+\eta) \le \frac{1+\delta}{2}d_0 < V_K(p_K^{\mathrm{ref}})$ on $[\alpha,\alpha+\eta]$, while Hoeffding gives $V_K(p) \le \bar d\exp(-K\eta^2/2) \to 0$ on $(\alpha+\eta,1]$; (ii)~for $C_1 \coloneqq (C_0 + 2\sigma_\alpha)/\sigma_\alpha$, $C^2$ regularity near $\alpha$ and monotonicity of $J^\star$ give $V_K(p) \le d(p) \le d_0 - (C_0+\sigma_\alpha)\lambda\sqrt{(\log K)/K} < V_K(p_K^{\mathrm{ref}})$ on $[0, \alpha - \sigma_\alpha C_1\sqrt{(\log K)/K}]$; and (iii)~on $t \in [\tfrac14\sqrt{\log K}, C_1\sqrt{\log K}]$ with $p = \alpha - \sigma_\alpha t/\sqrt{K}$ and $u \coloneqq t - z_\delta \to +\infty$ ($u = O(\sqrt{\log K}) = o(K^{1/6})$), Stirling's expansion of $\log f_{\mathrm{B}}(p)$ around $\hat p_K$ yields
\[
 f_{\mathrm{B}}\!\left(\alpha - \frac{\sigma_\alpha t}{\sqrt{K}}\right)
 = \frac{\sqrt{K}}{\sigma_\alpha}\phi(u)\exp\!\left(O\!\left(\frac{1 + u^3}{\sqrt{K}}\right)\right)
 = \frac{\sqrt{K}}{\sigma_\alpha}\phi(u)\big(1 + o(1)\big)
\]
uniformly over $t \in [\tfrac14\sqrt{\log K}, C_1\sqrt{\log K}]$, and Laplace integration of $\int_0^p f_{\mathrm{B}}(v)\,dv$ (compare \citealp[Chapter~VIII]{petrov1975sums}) gives $1 - F_{K,k^\star}(\alpha - \sigma_\alpha t/\sqrt{K}) = \frac{\phi(u)}{u}(1 + O(u^{-2}) + o(1))$ uniformly on the same range. Evaluating at $t_0 = \tfrac12\sqrt{\log K}$ gives, for every fixed $\delta \in (0,1)$,
\[
 1 - F_{K,k^\star}\!\left(\alpha - \frac{\sigma_\alpha t_0}{\sqrt{K}}\right)
 = \exp\!\left(-\tfrac18\log K + \tfrac{z_\delta}{2}\sqrt{\log K} - \tfrac12\log\log K + O(1)\right)
 = K^{-1/8 + o(1)},
\]
so by monotonicity across $p \in [\alpha - \tfrac12\sigma_\alpha\sqrt{(\log K)/K},\, \alpha]$, $d_0 - V_K(p) \ge d_0(1 - F_{K,k^\star}(p)) = \Omega(K^{-1/8+o(1)}) \gg C_0\lambda\sqrt{(\log K)/K}$, eliminating $[\alpha - \tfrac12\sigma_\alpha\sqrt{(\log K)/K},\, \alpha]$.

Consequently, for large $K$, $V_K$ attains its global maximum on the open interior interval $\{p = \alpha - \sigma_\alpha t/\sqrt{K} : t \in (\tfrac12\sqrt{\log K}, C_1\sqrt{\log K})\} \subset (0,\alpha)$, where $V_K$ is $C^2$, $F_{K,k^\star}(p) = 1 - O(K^{-1/8+o(1)}) = 1 + o(1)$, $d(p) = d_0 + O(\sqrt{(\log K)/K})$, and $-(J^\star)'(p) = \lambda + O(\sqrt{(\log K)/K})$. Every global maximizer therefore satisfies the interior first-order condition~\eqref{eq:exact_elasticity}, $f_{\mathrm{B}}(p) = [-(J^\star)'(p)/d(p)]F_{K,k^\star}(p) = (\lambda/d_0)(1 + o(1))$. Substituting the uniform Stirling representation of $f_{\mathrm{B}}(p)$ gives $\frac{\sqrt{K}}{\sqrt{2\pi}\sigma_\alpha}e^{-u^2/2}(1+o(1)) = \frac{\lambda}{d_0}(1+o(1))$, whence
\[
 u^2 = \log K + 2\log\frac{d_0}{\sqrt{2\pi}\lambda\sigma_\alpha} + o(1)
 \quad\Longrightarrow\quad
 u = \sqrt{\log K} + O\!\left(\frac{1}{\sqrt{\log K}}\right).
\]
Thus every global maximizer lies inside the single compact interval $J_K \coloneqq \{p = \alpha - \sigma_\alpha(u+z_\delta)/\sqrt{K} : |u - \sqrt{\log K}| \le M_0/\sqrt{\log K}\}$ for a fixed constant $M_0 > |\log(d_0/(\sqrt{2\pi}\lambda\sigma_\alpha))| + 1$. Across all $p \in J_K$, $f_{\mathrm{B}}(p) = \Theta(1)$ and $f'_{\mathrm{B}}(p) = f_{\mathrm{B}}(p)\frac{k^\star - (K-1)p}{p(1-p)} = \Theta(\sqrt{K\log K}) \to +\infty$, while $|d'(p)|, |d''(p)| = O(1)$; hence $V''_K(p) = -f'_{\mathrm{B}}(p)d(p) - 2f_{\mathrm{B}}(p)d'(p) + F_{K,k^\star}(p)d''(p) = -\Theta(\sqrt{K\log K}) + O(1) < 0$ uniformly on $J_K$. Strict concavity on $J_K$ implies that $J_K$ contains at most one critical point, proving global uniqueness of $p_K^\star$ for large $K$. Finally, on $J_K$, $1 - F_{K,k^\star}(p_K^\star) = \frac{\phi(u)}{u}(1+o(1)) = \frac{\lambda\sigma_\alpha}{d_0\sqrt{K\log K}}(1+o(1)) = \Theta((K\log K)^{-1/2})$ and $J_{\mathrm{deploy}}(K,p_K^\star) - J^\star(\alpha) = [d_0 - d(p_K^\star)] + d(p_K^\star)[1 - F_{K,k^\star}(p_K^\star)] = \lambda(\alpha - p_K^\star) + O((K\log K)^{-1/2})$, establishing~\eqref{eq:backoff_scaling} and~\eqref{eq:cert_price_scaling}.\Halmos

\paragraph{Proof of Theorem~\ref{thm:consistency}.}
Because $\mathcal{F}_0$ incorporates all initial observations on $\mathcal{D}_0$, $(\mu_{0,c}, \Sigma_{0,c})$ and $\mathrm{Beta}(a_x,b_x)$ denote the post-initialization $\mathcal{F}_0$-posterior laws, and $N_n(x) = \sum_{s=1}^n \mathbb{I}\{q_s=x\}$ counts adaptive batches after step~$0$ (with any sampling or tie-breaking randomization at step~$s$ conditionally independent of latent parameters and future shocks given $\mathcal{F}_{s-1}$). Under mutually independent observation shocks across replications and between $(f,g)$, Gaussian posterior means $\mu_{n,c} = \E[c \mid \mathcal{F}_n]$ form bounded-$L^2$ martingales and precision-updated covariances $\Sigma_{n,c} = (\Sigma_{0,c}^{-1} + \Lambda_{n,c})^{-1}$ ($\Lambda_{n,c} = \operatorname{diag}(N_n(x)r/v_c(x))$) form nonincreasing positive-definite sequences, so $(\mu_{n,c}, \Sigma_{n,c}) \to (\mu_{\infty,c}, \Sigma_{\infty,c})$ almost surely. Fix a sample path in the probability-one event where martingale convergence and the strong law of large numbers hold for all arms visited infinitely often. Partition $\cX$ into $\mathcal{O} \coloneqq \{x \in \cX : N_n(x) \to \infty\} \neq \varnothing$ and $\mathcal{U} \coloneqq \cX \setminus \mathcal{O}$ ($N_\infty(x) < \infty$ on $\mathcal{U}$), noting that $\mathcal{D}_n$ stabilizes after finitely many steps to $\mathcal{D}_\infty \supseteq \mathcal{O}$. On $\mathcal{O}$, SLLN collapses $\mathcal{P}_\infty$ to the true $(J(x), p(x))$ (in Model~B, Beta means converge to $p(x)$ and Beta variances are at most $[4(a_x + b_x + N_n(x)r)]^{-1} \to 0$). On $\mathcal{U}$, block inversion of $\Sigma_{0,c}^{-1} + \Lambda_{n,c}$ as $\Lambda_{n,c,\mathcal{O}} \to \infty$ shows that the $\mathcal{U}$-block of $\Sigma_{n,c}$ converges to $([\Sigma_{0,c}^{-1}]_{\mathcal{U},\mathcal{U}} + \Lambda_{\infty,c,\mathcal{U}})^{-1} \succ 0$ whenever $\Sigma_{0,c} \succ 0$, giving strictly positive limiting variance $\sigma_{\infty,c}^2(q) > 0$ for every $q \in \mathcal{U}$; under Model~B, for $q \in \mathcal{U}$, once $n$ exceeds the last visit to $q$, its constraint posterior stays fixed at a static $\mathrm{Beta}(a_q + V_{\infty,q}, b_q + N_\infty(q)r - V_{\infty,q})$ law with finite positive counts and full support on $(0,1)$. Thus $\mathcal{P}_n \Rightarrow \mathcal{P}_\infty$ weakly almost surely, with independent objective and constraint posteriors at every $n$ and in the limit.

\emph{Part (a).} Write $\nu_n^{\mathrm{CKG}}(q) \coloneqq \E_n^{(q)}[\max_{S\in\mathcal{M}_{n+1}(q)} U_{n+1}^{(q)}(S)] - \max_{S\in\mathcal{M}_n} U_n(S)$ under the $\mathcal{F}_n$-conditional predictive law of a hypothetical $r$-replication batch at $q$. For any $q \in \mathcal{O}$, $q \in \mathcal{D}_n$ eventually so $\mathcal{M}_{n+1}(q) = \mathcal{M}_n$, and the one-step posterior update vanishes as $N_n(q) \to \infty$, giving $\nu_n^{\mathrm{CKG}}(q) \to 0$. Because elements of $\mathcal{O}$ are selected infinitely often, $\max_{q\in\cX} \nu_n^{\mathrm{CKG}}(q) \to 0$. Suppose $\mathcal{U} \neq \varnothing$ under Model~A with $\Sigma_{0,f} \succ 0$, and fix $q \in \mathcal{U}$. By continuity of Gaussian conditioning and $\mathcal{D}_n = \mathcal{D}_\infty$ for large $n$, $\nu_\infty^{\mathrm{CKG}}(q) = \lim_{n\to\infty}\nu_n^{\mathrm{CKG}}(q) = 0$. Since $\mathcal{M}_\infty \subseteq \mathcal{M}_{\infty+1}(q)$ and $\E_{\infty}[U_{\infty+1}(S)] = U_\infty(S)$, $\nu_\infty^{\mathrm{CKG}}(q) = \E_\infty[\max_{S\in\mathcal{M}_{\infty+1}(q)} U_{\infty+1}(S)] - \max_{S\in\mathcal{M}_\infty} U_\infty(S) \ge \E_\infty[\max_{S\in\mathcal{M}_{\infty+1}(q)} U_{\infty+1}(S)] - \max_{S\in\mathcal{M}_{\infty+1}(q)} U_\infty(S) \ge 0$; by Jensen's inequality, equality requires a single fixed list $S_0 \in \mathcal{M}_{\infty+1}(q)$ achieving $\max_{S\in\mathcal{M}_{\infty+1}(q)} U_{\infty+1}(S)$ almost surely across $(Y_f(q), Y_g(q))$. Because objective and constraint innovations are independent, conditional on any $Y_g(q)$ each $U_{\infty+1}(S) = \alpha_S(Y_g(q)) + \beta_S(Y_g(q))Z_f$ is affine in the standardized objective innovation $Z_f \sim N(0,1)$. In both unrestricted and evaluated-only menus, $(q) \in \mathcal{M}_{\infty+1}(q)$ and $\varnothing \in \mathcal{M}_{\infty+1}(q)$. Since $\sigma_{\infty,f}^2(q) > 0$ and $a_{\infty+1,0}(q) \in (0,1)$, $\beta_{(q)}(Y_g(q)) = -\sigma_{\infty,f}^2(q)[\sigma_{\infty,f}^2(q)+v_f(q)/r]^{-1/2} a_{\infty+1,0}(q) < 0$: if $\beta_{S_0}(Y_g(q)) = 0$, $(q)$ outperforms $S_0$ as $Z_f \to -\infty$; if $\beta_{S_0}(Y_g(q)) \neq 0$, $\varnothing$ ($U_{\infty+1}(\varnothing)=0$) outperforms $S_0$ as $\operatorname{sign}(\beta_{S_0}(Y_g(q)))Z_f \to -\infty$. Hence $\nu_\infty^{\mathrm{CKG}}(q) > 0$, contradiction. Therefore $\mathcal{O} = \cX$ ($\mathcal{D}_n = \cX$ eventually) and $U^{\mathrm{true}}(\hat S_n^\star) \to \max_{|S|\le L} U^{\mathrm{true}}(S)$.

Now consider Model~A with deterministic $J$, $L=1$, $\mathcal{M}_n = \{S\subseteq\cX : |S|\le 1\}$, and diagonal $\Sigma_{0,g}$, letting $\cX_+ \coloneqq \{x \in \cX : d(x) > 0\}$ ($d(x) = J^{\mathrm{sq}} - J(x)$). If $\cX_+ = \varnothing$, then $U_n((x)) = d(x)a_{n,0}(x) \le 0 = U_n(\varnothing)$ (strictly negative when $d(x) < 0$), so every $\hat S_n^\star$ has $U^{\mathrm{true}}(\hat S_n^\star) = 0 = \max_{|S|\le 1} U^{\mathrm{true}}(S)$. If $\cX_+ = \{x_+\}$ is a singleton, then $a_{n,0}(x_+) \in (0,1)$ gives $U_n((x_+)) > 0 \ge U_n(S)$ for all $S \neq (x_+)$ and all $n$, so $\hat S_n^\star = (x_+)$ identically and $U^{\mathrm{true}}(\hat S_n^\star) = V^{\mathrm{true}}(x_+) = \max_{|S|\le 1} U^{\mathrm{true}}(S)$. Finally, suppose $|\cX_+| \ge 2$, and set $V^\star = \max_{x\in\cX} V^{\mathrm{true}}(x) > 0$ and $M_\infty = \max_{|S|\le 1} U_\infty(S)$. Because $U_\infty((x)) > 0$ for every $x \in \cX_+$, every arm $x \in \cX$ faces a strictly positive best competitor $B_{-x} \coloneqq \max_{S \in \mathcal{M}_n \setminus \{(x)\}} U_\infty(S) > 0$. If some $\hat x \in \arg\max_{x\in\cX} U_\infty((x))$ satisfied $\hat x \in \mathcal{U}$, then $\sigma_{\infty,g}^2(\hat x) > 0$ and $d(\hat x) > U_\infty((\hat x)) = M_\infty \ge B_{-\hat x} > 0$; under diagonal $\Sigma_{0,g}$, querying $\hat x$ holds $B_{-\hat x} > 0$ fixed while driving $U_{\infty+1}((\hat x)) \to d(\hat x) > B_{-\hat x}$ as $Y_g(\hat x) \to -\infty$ and $U_{\infty+1}((\hat x)) \to 0 < B_{-\hat x}$ as $Y_g(\hat x) \to +\infty$, forcing $\nu_\infty^{\mathrm{CKG}}(\hat x) > 0$, contradiction. Hence every maximizer of $U_\infty$ lies in $\mathcal{O}$, so $M_\infty \le \max_{x\in\mathcal{O}} V^{\mathrm{true}}(x) \le V^\star$. If $M_\infty < V^\star$, any $x^\star \in \arg\max_{x\in\cX} V^{\mathrm{true}}(x)$ satisfies $x^\star \in \mathcal{U}$ and $d(x^\star) > V^\star > M_\infty$, so $Y_g(x^\star) \to -\infty$ drives $U_{\infty+1}((x^\star)) \to d(x^\star) > M_\infty$ and $\nu_\infty^{\mathrm{CKG}}(x^\star) > 0$, contradiction. Thus $M_\infty = V^\star$ and every limiting maximizer belongs to $\mathcal{O}$ with $U^{\mathrm{true}}(\hat S_n^\star) \to V^\star$.

\emph{Part (b).} If $M = 1$, $q_n \equiv 1$ so $N_n(1)=n$, $1 \in \mathcal{O}$, and $\hat x_n^\star = 1$ eventually when $V^{\mathrm{true}}(1)>0$. Assume $M \ge 2$. For each fixed deterministic arm $i \in \{1,\dots,M\}$, let $\pi_{s-1}(i) \coloneqq \Prob(q_s = i \mid \mathcal{F}_{s-1})$, which is $\mathcal{F}_{s-1}$-measurable while $\{q_s = i\} \in \mathcal{F}_s$. By L\'evy's conditional Borel--Cantelli lemma applied to $\{q_s = i\}$, $\{i \in \mathcal{O}\} = \{N_n(i) \to \infty\}$ coincides almost surely with $\{\sum_{s=1}^\infty \pi_{s-1}(i) = \infty\}$, and $M_n^{(i)} \coloneqq \sum_{s=1}^n s^{-1}[\mathbb{I}\{q_s=i\} - \pi_{s-1}(i)]$ is a zero-mean $\mathcal{F}_n$-martingale with $\sum_{s=1}^\infty \E[(\Delta M_s^{(i)})^2] \le \tfrac14\sum_{s=1}^\infty s^{-2} < \infty$; Doob's $L^2$-martingale convergence theorem and Kronecker's lemma yield $N_n(i)/n - n^{-1}\sum_{s=1}^n \pi_{s-1}(i) \to 0$ almost surely. Intersect these $2M$ probability-one events with the posterior-convergence event across all fixed $i \in \{1,\dots,M\}$ to obtain a single probability-one set $\Omega_0$, and fix $\omega \in \Omega_0$ on the event where $x^\star \coloneqq x_K^\star(\omega) \in \{1,\dots,M\}$ is unique with $V^{\mathrm{true}}(x^\star) > \bar V_{-1} \coloneqq \max_{x \neq x^\star} V^{\mathrm{true}}(x)$ and $\gamma \coloneqq (V^{\mathrm{true}}(x^\star) - \bar V_{-1})/3 > 0$. If $x^\star \in \mathcal{U}(\omega)$, then on $\mathcal{O}(\omega)$, $\tilde V_n(x) \to V^{\mathrm{true}}(x) \le \bar V_{-1}$ conditionally in probability, while on $\mathcal{U}(\omega)$ the non-degenerate limiting law $\mathcal{P}_{\infty,\mathcal{U}}(\omega)$ has full product-open support on $\R^{|\mathcal{U}|}\times(0,1)^{|\mathcal{U}|}$ (or point $J$ with $d(x^\star) > \bar V_{-1}+3\gamma$ and $(0,1)^{|\mathcal{U}|}$), assigning positive probability to $\{\tilde V_\infty(x^\star) > \bar V_{-1}+2\gamma\}\cap\bigcap_{x\in\mathcal{U}\setminus\{x^\star\}}\{\tilde V_\infty(x) < \bar V_{-1}+\gamma\}$; weak convergence $\mathcal{P}_n(\omega) \Rightarrow \mathcal{P}_\infty(\omega)$ gives $\liminf_{n\to\infty}\pi_n(x^\star)(\omega) > 0$ so $\sum_s \pi_{s-1}(x^\star)(\omega) = \infty$, contradicting $x^\star \in \mathcal{U}(\omega)$ on $\Omega_0$. Thus $x^\star \in \mathcal{O}(\omega)$ (and $x^\star \in \mathcal{D}_n(\omega)$ eventually). For any $x \neq x^\star$, if $x \in \mathcal{O}(\omega)$ then $\max\{U_n((x)),0\}(\omega) \to V^{\mathrm{true}}(x) < V^{\mathrm{true}}(x^\star)$. Under random $J$ ($\Sigma_{0,f}\succ 0$), any $x \in \mathcal{U}(\omega)$ has $\sigma_{\infty,f}^2(x) > 0$ and unbounded lower $\tilde J$ tail, giving $\sum_s \pi_{s-1}(x)(\omega) = \infty$ and $\mathcal{O}(\omega) = \cX$. Under deterministic $J$, any $x \in \mathcal{U}(\omega)$ with $d(x) > V^{\mathrm{true}}(x^\star)$ similarly satisfies $\sum_s \pi_{s-1}(x)(\omega) = \infty$ as $\tilde p_n(x)\downarrow 0$, so every $x \in \mathcal{U}(\omega)$ obeys $d(x) \le V^{\mathrm{true}}(x^\star)$, giving $\max\{U_\infty((x)),0\}(\omega) < V^{\mathrm{true}}(x^\star)$ (since $\tilde p_\infty(x) \in (0,1)$ where $F_{K_0,k_0^\star} < 1$) and $\pi_n(x)(\omega) \to 0$. Hence $\hat x_n^\star(\omega) = x^\star$ eventually and $\pi_n(x^\star)(\omega) = 1 - \sum_{x \neq x^\star}\pi_n(x)(\omega) \to 1$; evaluating $N_n(i)/n - n^{-1}\sum_{s=1}^n \pi_{s-1}(i) \to 0$ on $\Omega_0$ at $i = x^\star$ yields $N_n(x_K^\star)/n \to 1$.\Halmos

\subsection{Supporting Identities, Algorithmic Specifications, and Model~B Details}\label{ec:kg_correction}\label{ec:cascade_rank}\label{ec:vkg_proof}\label{ec:impl_details}

\paragraph{Initialization $\mathcal{D}_0$, $160$-candidate pool $\mathcal{C}_n$, tie-breaks, and \texttt{CA-TS} / \texttt{Cascade KG} fallbacks.}
In Step~1 of Algorithm~1 ($N_0=8$), cold-DCT initialization sets point~0 to $x_t^{\mathrm{sq}}$ and cycles points $j=1,\dots,7$ across three deterministic-index branches: $j \equiv 1 \pmod 3$ adds a $12$-mode channel-wise DCT-II perturbation of radius $0.15$ around $x_t^{\mathrm{sq}}$ clipped to $[0,1]^{d_t}$; $j \equiv 2 \pmod 3$ maps $12$ normal DCT modes $\mathcal{N}(0, (0.22/k)^2)$ ($k=1,\dots,12$) into $[0,1]^{d_t}$; and $j \equiv 0 \pmod 3$ draws $\mathrm{Unif}(0.05,0.95)^{d_t}$. Balanced warm initialization forms four warm slots ($x_t^{\mathrm{sq}}$, two source DCT templates---with even-indexed templates modulated as $\operatorname{clip}(0.55 x_t^{\mathrm{sq}} + 0.45 b + 0.25(b-0.5), 0, 1)$---and one radius-$0.14$ anchor DCT perturbation) and fills the remaining four slots from indices $1,\dots,4$ of the cold-DCT sequence. In Step~2(b) ($|\mathcal{C}_n|=160$), $\mathcal{C}_n$ starts with all $|\mathcal{D}_n|$ unique evaluated policies (keyed at $5$-decimal rounding). Sorting $\mathcal{D}_n$ lexicographically by empirical safety indicator $\mathbb{I}\{\bar Y_g + 2.05 s_g > 0.01\}$ and then by $\bar Y_f$ among empirically safe policies and $\bar Y_g$ among empirically unsafe policies selects up to four elite parents $e_{0:3}$; $n_{\mathrm{loc}} = \max\{\lfloor 2(160-|\mathcal{D}_n|)/3\rfloor, 40\}$ local children cycle radii $(0.025, 0.06, 0.13)$ and three operators ($12$-mode DCT delta, channel-wise multiplicative scaling in $[0.80,1.15]$ for $h_t=1$ and odd/even coordinate scaling $(s_0,s_1)\sim\mathrm{Unif}(0.75,1.15)^2$ applied to $(x_{2h-1})_{h\ge 1}$ and $(x_{2h})_{h\ge 1}$ for $h_t \ge 2$---including four-channel \texttt{TandemQueueNv}---plus $8$-mode DCT delta, and sparse coordinate Gaussian step $\text{step}\sim\mathcal{N}(0,\text{radius}^2 I_{d_t})$ with mask probability $\min\{20/d_t, 0.55\}$, applying $\operatorname{clip}(\text{parent} + 0.5\,\text{step}, 0, 1)$ across all coordinates whenever the mask selects zero coordinates); when $d_t$ (or interleaved channel length $n_c \in \{\lceil d_t/2\rceil, \lfloor d_t/2\rfloor\}$) is smaller than the requested mode count $k_{\mathrm{modes}}$ (such as $d_t = 3$ on native \texttt{FACSIZE-1}), only the leading $\min(k_{\mathrm{modes}}, d_t)$ (or $\min(\lfloor k_{\mathrm{modes}}/2\rfloor, n_c)$) mode draws are retained, scaled by $\sqrt{d_t}$ (or $\sqrt{n_c}$), and mapped via orthonormal type-II inverse DCT (adding $0.5$ and clipping to $[0,1]^{d_t}$ for source templates); when source templates are active ($\max(\eta_f,\eta_g) < .65$), $20$ convex mixtures $w x_{\mathrm{src}} + (1-w)e_0$ ($w \sim \mathrm{Unif}(0.35,1)$) are appended using a $20$-point warm batch ($x_t^{\mathrm{sq}}$, up to $13$ source templates, and alternating radius-$0.14$ anchor / global DCT fillers); remaining slots alternate radius-$0.24$ anchor DCT deltas and global $12$-mode DCT draws, truncated at $160$.

In $\widehat S(E)$ (Section~\ref{sec:nominator}), duplicate policies are removed after $5$-decimal coordinate rounding; primary and empirical-comparison ties pick the first eligible policy in evaluation order, while continuous-margin backup sorting orders $-a_2(x)+.02 u_x$ over the evaluation-ordered array $E$ using the library's default unstable index sort (exact floating-point tie order follows the archived implementation; a duplicate primary or comparison policy places a backup in slot~1 and deactivates the guard). Single-slot $64$-target screening similarly takes the leading $64$ indices of the default unstable index sort over the candidate-pool sequence $\mathcal{C}_n$ (without partial partitioning) on $-u(x) - .12 s_f\,a_0(x)(1-a_0(x))$ with $s_f = \max\{\operatorname{sd}_{\mathcal{C}_n}(\mu_f), 10^{-8}\}$ and $u(x) = (J_{\mathrm{ref}}-\mu_f(x))_+ a_0(x)$ (whereas \texttt{Marginal KG} and \texttt{Matched screen} use stable index sorting on $\mu_f(x)$ preserving candidate-pool index order; when $k_0^\star = -1$, single-slot KG returns all zeros, whereas the coupled streaming diagnostic consumes one check draw before rejecting an impossible $k_i^\star=-1$ slot, preserving identical pass/fail outcomes). In \texttt{CA-TS}, given Cholesky draws $\tilde J = \mu_f + L_f z_f$, $\tilde G = \mu_g + L_g z_g$ from the uninflated GP covariances on $\mathcal{C}_n$, $\tilde s = \max\{\operatorname{sd}_{\mathcal{C}_n}(\tilde J), 10^{-8}\}$, $\tilde\epsilon = 10^{-4}\tilde s$, $\tilde J_{\mathrm{ref}} = \max\{J^{\mathrm{sq}}_n, \min \tilde J + .20\tilde s\}$ ($Q_{.85}(\tilde J)+.25\tilde s$ if $J^{\mathrm{sq}}_n$ unavailable), $\tilde J_{\mathrm{hi}} = \max\{\tilde J_{\mathrm{ref}}, Q_{.85}(\tilde J)+.25\tilde s\}$, and $\tilde c(x) = F_{K_0,\max\{k_0^\star,0\}}(\Phi(\tilde G(x)/\sqrt{\max\{\bar v_g(x)+r_{\perp,g}(x)/4, 10^{-8}\}}))$, let $\tilde H = \{x \in \mathcal{C}_n : \tilde c(x) \ge .50\}$: select $\arg\max_{x\in\tilde H:\, \tilde J(x)<\tilde J_{\mathrm{ref}}-\tilde\epsilon}(\tilde J_{\mathrm{ref}}-\tilde J(x))\tilde c(x)$ if nonempty, else $\arg\min_{\tilde H}\tilde J$, else $\arg\max_{\mathcal{C}_n}(\tilde J_{\mathrm{hi}}-\tilde J)_+\tilde c$ (or $\arg\max_{\mathcal{C}_n}\tilde c$ if zero) when $\max_{\mathcal{C}_n}\tilde c \ge .05$, and $\arg\min_{\mathcal{C}_n} \tilde G/\sqrt{\bar v_g + r_{\perp,g}/4}$ otherwise. In~\eqref{eq:eckg_score}, current and terminal nominations pass $J^{\mathrm{sq}}_n = \tfrac12(\hat J_0^{\mathrm{sq}} + \mu_f(x_t^{\mathrm{sq}}))$ into $\widehat S$ (which then applies its $\min_E f + .20 s_E$ floor), whereas fantasy $j$ passes $\tfrac12(\bar Y_f(x_t^{\mathrm{sq}}) + \mu_{f,j}(x_t^{\mathrm{sq}}))$ (pooling pre-query status-quo visits in $\bar Y_f(x_t^{\mathrm{sq}})$) into $\widehat S_j$ and evaluates $U_j$ against $\mu_{f,j}(x_t^{\mathrm{sq}})$. Revisits with both rank-one innovations below $10^{-14}$ receive $V(q)=0$; when $\max_{q\in\mathcal{K}_n} V(q) \le 10^{-14}$, the full pool is ranked by $10^{-9} S_{\mathrm{scr}}(q) + 10^{-11} V_{\mathrm{single}}(q)$ with zero-innovation revisits zeroed. In the $5\times 5$ outer Gauss--Hermite grid of~\eqref{eq:stage_a_proxy} and $V_{\mathrm{single}}(q)$, integrating pass probability across seven conditional inner Gauss--Hermite nodes at each outer constraint node yields raw powers $\{z_\ell\}_{\ell=1}^5$ with weighted mean $\bar z = \sum_{\ell=1}^5 w_\ell^{\mathrm{GH}} z_\ell$; setting $z'_\ell = [a_0(x)/\bar z]z_\ell$ when $\bar z > a_0(x)$ and $1 - z'_\ell = [(1-a_0(x))/(1-\bar z)](1-z_\ell)$ when $\bar z < a_0(x)$ preserves $z'_\ell \in [0,1]$ and exact mean alignment $\sum_{\ell=1}^5 w_\ell^{\mathrm{GH}} z'_\ell = a_0(x)$.

\paragraph{Model~B Laplace Probit-GP specification (\texttt{SimOpt FACSIZE-1}).}
On binary violation counts $V_i \sim \mathrm{Binomial}(r_i, \Phi(Z(x_i)))$ over standardized summaries $\tilde\psi(x) \in [-5,5]^{12}$, the target-only objective GP selects $(\sigma_f^2/\hat s_y^2, \ell_f) \in \{0.5, 1.0, 2.0\}\times\{0.75, 1.5, 3.0, 6.0\}$ by exact Mat\'ern-$5/2$ marginal likelihood, while the constraint Probit-GP places prior $Z \sim \mathcal{N}(m_0\mathbf{1}, \sigma_g^2 K_{5/2}(\tilde\psi,\tilde\psi;\ell_g))$ ($m_0 = -1.28 \approx \Phi^{-1}(0.10)$ in the matched-pool evaluation, with regularized $K_{\mathrm{reg}} = K_g + 10^{-5}I$). For each $(\sigma_g, \ell_g) \in \{1.5, 2.5\}\times\{0.75, 1.5, 3.0, 6.0\}$, damped Newton--Laplace mode finding computes $\hat z = \arg\max_z \{\ell(z) - \tfrac12(z-m_0)^\top K_{\mathrm{reg}}^{-1}(z-m_0)\}$ for $\ell(z) = \sum_i [V_i\log\Phi(z_i) + (r_i-V_i)\log\bar\Phi(z_i)]$ with negative log-likelihood Hessian $W_{\mathrm{Lap}}(\hat z)$ and Cholesky factor $L_B L_B^\top = I + W_{\mathrm{Lap}}^{1/2}K_{\mathrm{reg}}W_{\mathrm{Lap}}^{1/2}$, selecting $(\sigma_g, \ell_g)$ to maximize the Laplace log marginal likelihood $\ell(\hat z) - \tfrac12(\hat z-m_0)^\top K_{\mathrm{reg}}^{-1}(\hat z-m_0) - \sum_i\log(L_B)_{ii}$, with predictive covariance $K_{g,\star\star} - K_{g,\star}^\top(K_{\mathrm{reg}} + W_{\mathrm{Lap}}^{-1})^{-1}K_{g,\star}$. Nine-node Gauss--Hermite quadrature over $Z(x) \sim N(\mu_z(x), \sigma_z^2(x))$ numerically approximates $a_i(x) = \E[F_{K_i,k_i^\star}(\Phi(Z(x)))]$ inside search and nomination (across all $16$ terminal states and $1{,}473$ evaluated policy-slot integrals on the eight streams, replacing nine-node quadrature by $97$-node quadrature or adaptive integration shifted evaluated slot powers by at most $0.07063$ and $0.07068$, respectively---with maximum $97$-node vs.\ adaptive difference $2.414\times 10^{-4}$---altered primary $H = \{a_0 \ge .55\}$ membership on $2/8$ \texttt{CA-TS} runs and zero-violation Slot-1 $a_1 \ge .55$ membership on $3/8$, or $5/8$ \texttt{CA-TS} runs combined versus $0/8$ on \texttt{Cascade KG}, and changed $0/16$ primary nominees or ordered three-slot shortlists under both $97$-node and adaptive integration, while nine-node quadrature inside intermediate search steps remains part of the defined surrogate and physical certification uses exact binomial counts by Theorem~\ref{thm:vkg_safety}). In $\widehat S(E)$ (which floors $J^{\mathrm{sq}}_n = \tfrac12(\hat J_0^{\mathrm{sq}} + \mu_f(x_t^{\mathrm{sq}}))$ via $\max\{J^{\mathrm{sq}}_n, \min_E f + .20 s_E\}$), the binary empirical comparator replaces $b_x$ with the $90\%$ probit upper-risk quantile $\bar p_x = \Phi(\mu_z(x) + 1.28155\sigma_z(x))$, minimizing $(e_x, \bar p_x)$ over zero-violation policies with $a_1(x) \ge .55$ (falling back to $(\bar p_x, e_x)$ on zero-violation policies, then $E$), with stable merge-sort backup ordering preserving evaluation order on ties. Using the pre-floor reference $J^{\mathrm{sq}}_n$, Probit-GP \texttt{CA-TS} draws $(\tilde J, \tilde Z)$ on $\mathcal{C}_n$ via Cholesky factors with diagonal jitters $10^{-8}I$ and $10^{-7}I$, evaluates $\tilde c(x) = F_{112,1}(\operatorname{clip}(\Phi(\tilde Z(x)), 10^{-12}, 1-10^{-12}))$, and selects $\arg\max_{x\in\mathcal{C}_n} \tilde c(x)(J^{\mathrm{sq}}_n - \tilde J(x))_+$ (falling back to $\arg\max_{\mathcal{C}_n}\tilde c(x)$ when $\max_{\mathcal{C}_n}\tilde c(x)(J^{\mathrm{sq}}_n-\tilde J(x))_+ \le 10^{-14}$). Probit-GP \texttt{Cascade KG} screens up to $16$ contenders (current shortlist nominees when $U(\widehat S(\mathcal{D}_n)) > 0$, up to six revisits, and top new proposals ranked by $S_{\mathrm{scr}}^{\mathrm{prob}}(q) = [F_{112,1}(\Phi(\mu_z - 1.5\sigma_z)) - .3a_0](J^{\mathrm{sq}}_n-\mu_f)_+ + .10(J^{\mathrm{sq}}_n-\mu_f)_+ a_0(1-a_0) + .002(J^{\mathrm{sq}}_n-\mu_f)_+ a_2$), weights one-step count outcomes $v_{\mathrm{new}} \in \{0,1,2\}$ by normalized nine-node predictive $\mathrm{Binomial}(2,\Phi(Z(q)))$ probabilities (skipping outcomes with weight $<10^{-6}$), refits the Laplace constraint mode at fixed $(\sigma_g,\ell_g)$ while reusing the deterministic-cost objective GP prediction ($h = \max\{\mu_f(x_0)-\mu_f(x_1), 0\}$, evaluating cascade savings against $J^{\mathrm{sq}}_n$), and averages cascade utility over $128$ common $3$D Sobol normal draws (falling back to $\arg\max_{q\in\mathcal{C}_n} S_{\mathrm{scr}}^{\mathrm{prob}}(q)$ when $\max_{q\in\mathcal{K}_n} V(q) \le 10^{-12}$).

\paragraph{Archive weighting, variance centering, and screened query bounds.}\label{prop:subspace}\label{thm:transfer_boundary}\label{thm:eckg_dual_voi}\label{thm:sequential_bgpkg}\label{prop:consistency_boundary}
For a reference measure $\nu$ with density ratio $\rho=d\nu/d\pi$ relative to archive occupancy $\pi$, clipping at $\bar w$ removes mass $D=\int(\rho-\bar w)_+\,d\pi$; for $|fh|\le B$ and $D<1$,
\begin{equation}\label{eq:norm_clip_bias}
 |\langle f,h\rangle_{\mathrm{normalized\ clipped}}-\langle f,h\rangle_\nu|\le 2BD.
\end{equation}
Within a fixed policy at a nonrandom replication count $r_i \ge 2$, centering cancels additive mean shifts pathwise and $\E[S_{i,c}^2/(r_i-1)] = v_c(x_i)$ (whereas adaptive stopping can bias sample variance: stopping Rademacher draws at $r=2$ on agreement and $r=4$ otherwise yields $\E[s^2]=7/12 \neq 1$). Combining an unbiased target estimate of precision $h > 0$ with a fixed frozen archive anchor of assigned weight $s > 0$ and bias $b = \mu_{\mathrm{src}} - \theta$ lowers conditional MSE iff
\begin{equation}\label{eq:transfer_iff}
 (s^2 b^2+h)/(s+h)^2 < 1/h \quad\Longleftrightarrow\quad b^2 < 1/h + 2/s,
\end{equation}
whereas averaging unconditionally over an independent random source estimator of variance $1/s$ and bias $b$ adds $+s$ to the numerator and lowers MSE iff $(h + s + s^2 b^2)/(s+h)^2 < 1/h \iff b^2 < 1/h + 1/s$ (at $s = 0$, the estimator coincides with the target-only estimate of MSE $1/h$). Finally, in~\eqref{eq:eckg_score}, $\max_{\mathfrak{M}_0^j} U_j$ lies between $U_j(S^\star)$ and $\max_{\mathfrak{M}_1^j} U_j$ (coinciding on revisits), and on a fixed target menu under mean-aligned fantasies ($\E\mu'_f = \mu_f$, $\E a' = a$ with independent head innovations), single-slot one-step gains are nonnegative and pathwise changes satisfy $|\max(J-\mu'_f)_+ a' - \max(J-\mu_f)_+ a| \le \epsilon_f + B\epsilon_g$ when $|\mu'_f-\mu_f|\le\epsilon_f$, $|a'-a|\le\epsilon_g$, and $(J-\mu_f)_+\le B$.

\input{sections/10_archive_model}

\section{Complete Public Nominal Rollout and Generic Summary Specifications}\label{ec:psi_specs}

Table~\ref{tab:psi_inventory} defines $(\psi(x), A_{\mathrm{local}}(x), N_{\mathrm{shared}}(x))$ for dual-sourcing inventory from recursion~\eqref{eq:inv_nominal_recursion}. Below we record the deterministic recursions for staffing, European grid storage, and urban signal timing, followed by the simulator-free summary $\psi^{\mathrm{generic}}(x)$ and the two author-constructed benchmarks (a facility-sizing extension and a four-channel tandem queue). The separate native three-facility experiment uses the upstream \texttt{FACSIZE-1} model. Throughout, $\operatorname{RMS}(z_{1:M}) \coloneqq (M^{-1}\sum_{m=1}^M z_m^2)^{1/2}$.

\begin{table}[!htbp]
\centering
\caption{Reconstructible specification of $(\psi(x), A_{\mathrm{local}}(x), N_{\mathrm{shared}}(x))$ for dual-sourcing inventory from nominal recursion~\eqref{eq:inv_nominal_recursion} ($D_{\mathrm{tot}} = \sum_{h=1}^{H_k}\hat d_h$, $\tilde d_h = H_k\hat d_h/D_{\mathrm{tot}}$, demand tertiles $\mathcal{R}_{1:3}$, and $S_0^{\mathrm{reg}} \equiv S_1^{\mathrm{reg}}$ in $A_{\mathrm{local},4}$).}\label{tab:psi_inventory}
\scriptsize
\renewcommand{\arraystretch}{1.20}
\setlength{\tabcolsep}{4.8pt}
\begin{tabular}{llll}
\toprule
\textbf{Coord.} & \textbf{Summary Quantity} & \textbf{Formula from Rollout~\eqref{eq:inv_nominal_recursion}} & \textbf{Operational Meaning} \\
\midrule
$\psi_1(x)$ & Regular order share & $D_{\mathrm{tot}}^{-1}\sum_{h=1}^{H_k} q_h^{\mathrm{reg}}$ & Regular replenishment fraction of demand \\
$\psi_2(x)$ & Expedited order share & $D_{\mathrm{tot}}^{-1}\sum_{h=1}^{H_k} q_h^{\mathrm{exp}}$ & Emergency replenishment fraction of demand \\
$\psi_3(x)$ & Inventory utilization & $(H_k u_{\max})^{-1}\sum_{h=1}^{H_k} I_h$ & Mean post-demand warehouse stock fraction \\
$\psi_4(x)$ & Nominal shortage share & $D_{\mathrm{tot}}^{-1}\sum_{h=1}^{H_k} s_h$ & Unserved nominal demand fraction \\
$\psi_5(x)$ & Regular order frequency & $H_k^{-1}\sum_{h=1}^{H_k} \mathbb{I}\{q_h^{\mathrm{reg}} > 0.02 u_{\max}\}$ & Setup trigger frequency across periods \\
$\psi_6(x)$ & Mean relative buffer & $H_k^{-1}\sum_{h=1}^{H_k} b_h$ & Average post-demand safety stock in demand units \\
$\psi_7(x)$ & Tail lean exposure & $\operatorname{Quantile}_{0.85}(\{\ell_h\}_{h=1}^{H_k})$ & $85$th-percentile stockout vulnerability \\
$\psi_8(x), A_{\mathrm{local},1}$ & Lean exposure RMS & $(H_k^{-1}\sum_{h=1}^{H_k} \ell_h^2)^{1/2}$ & Root-mean-square lean-buffer exposure \\
$\psi_9(x), A_{\mathrm{local},2}$ & Regular order RMS & $(H_k^{-1}\sum_{h=1}^{H_k} (q_h^{\mathrm{reg}}/u_{\max})^2)^{1/2}$ & RMS regular order size (yield-noise scale) \\
$A_{\mathrm{local},3}$ & Expedited order RMS & $(H_k^{-1}\sum_{h=1}^{H_k} (q_h^{\mathrm{exp}}/u_{\max})^2)^{1/2}$ & RMS emergency replenishment size \\
$A_{\mathrm{local},4}$ & Target ramping RMS & $(H_k^{-1}\sum_{h=1}^{H_k} ((S_h^{\mathrm{reg}}\!-\!S_{h-1}^{\mathrm{reg}})/u_{\max})^2)^{1/2}$ & Period-to-period target oscillation scale \\
$\psi_{10..12}, N_{\mathrm{shared},1..3}$ & Tertile regime exposure & $|\mathcal{R}_r|^{-1}\sum_{h \in \mathcal{R}_r} \ell_h \tilde{d}_h \; (r = 1, 2, 3)$ & Off-peak / shoulder / peak forecast-weighted risk \\
\bottomrule
\end{tabular}
\end{table}

\paragraph{1. Nonstationary staffing and surge diversion.}
Public inputs $\cI_k^{\mathrm{pub}}$ comprise horizon $H_k$ ($d_k = 2 H_k$), arrival forecast $\hat{\lambda}_{1:H_k} > 0$ ($\Lambda_{\mathrm{tot}} = \sum_{h=1}^{H_k}\hat{\lambda}_h$, tertiles $\mathcal{R}_{1:3}$), staffing bounds $[c_{\min}, c_{\max}]$, and initial backlog $Q_0 \ge 0$. Policy $x \in [0,1]^{2 H_k}$ sets $c_h = c_{\min} + x_{2h-1}(c_{\max}-c_{\min})$ and $\theta_h^{\mathrm{div}} = (0.28 + 0.72 x_{2h})c_{\max}$. Fluid updates $\tilde{Q}_h = 0.95 Q_{h-1} + \hat{\lambda}_h$, $d_h^{\mathrm{div}} = \max\{\tilde{Q}_h - \theta_h^{\mathrm{div}}, 0\}$, $Q_h = \max\{\tilde{Q}_h - d_h^{\mathrm{div}} - c_h, 0\}$, $\rho_h = \hat{\lambda}_h / \max\{c_h, 10^{-6}\}$, and $\kappa_h = \min\{1/\max\{1.12 - \min\{\rho_h, 1.08\}, 0.04\}, 18.0\}(\theta_h^{\mathrm{div}}/c_{\max})$ define $N_{\mathrm{shared},r} = (10|\mathcal{R}_r|)^{-1}\sum_{h \in \mathcal{R}_r} \kappa_h$, $A_{\mathrm{local}} = [\operatorname{RMS}(\kappa/10),\allowbreak\, \operatorname{RMS}(Q/c_{\max}),\allowbreak\, \operatorname{RMS}(d^{\mathrm{div}}/c_{\max}),\allowbreak\, \operatorname{RMS}(\Delta c/c_{\max})]^\top$, and $\psi(x) = [\bar{c}/c_{\max},\allowbreak\, \Lambda_{\mathrm{tot}}^{-1}\sum_h d_h^{\mathrm{div}},\allowbreak\, \bar{Q}/c_{\max},\allowbreak\, \max_h Q_h/c_{\max},\allowbreak\, \bar{\rho},\allowbreak\, \operatorname{Quantile}_{0.90}(\rho),\allowbreak\, \bar{\theta}^{\mathrm{div}}/c_{\max},\allowbreak\, A_{\mathrm{local},1:2}^\top,\allowbreak\, N_{\mathrm{shared},1:3}^\top]^\top$.

\paragraph{2. European power-grid battery storage.}
Public inputs $\cI_k^{\mathrm{pub}}$ comprise hourly horizon $d_k$ ($h_k = 1$), battery ratings $(E_{\mathrm{cap}}, P_{\mathrm{cap}}, \eta, \underline{r}, \Delta r) = (0.42, 0.35, 0.92, 0.10, 0.85)$, and search-pool-calibrated tiled $48$-hour profiles of normalized load $\tilde{L}_{1:d_k} \in [0,1]$ (tertiles $\mathcal{R}_{1:3}$), ramp $\tilde{R}_{1:d_k} \in [0,3]$ (formed from one-step absolute forecast differences across the series before slicing and tiling the search blocks), and price $\tilde{P}_{1:d_k} \in [0,1]$. Policy $x \in [0,1]^{d_k}$ sets target SOC $u_h = \underline{r} + \Delta r\, x_h$ with $E_0 = \operatorname{clip}(u_1 E_{\mathrm{cap}}, 0, E_{\mathrm{cap}})$, updating $\Delta_h = u_h E_{\mathrm{cap}} - E_{h-1}$, $q_h^{\mathrm{ch}} = \min\{\Delta_h/\eta, P_{\mathrm{cap}}\}\mathbb{I}\{\Delta_h>0\}$, $q_h^{\mathrm{rel}} = \min\{-\eta\Delta_h, P_{\mathrm{cap}}, \eta E_{h-1}\}\mathbb{I}\{\Delta_h<0\}$, and $E_h = \operatorname{clip}(E_{h-1} + \eta q_h^{\mathrm{ch}} - q_h^{\mathrm{rel}}/\eta, 0, E_{\mathrm{cap}})$ ($h=1,\dots,d_k$) to form SOC $s_h = E_h / E_{\mathrm{cap}}$, deficit $\xi_h = \max\{1 - s_h, 0\}$, low-headroom $\zeta_h = \max\{0.28 - s_h, 0\}$, step change $\Delta s_h = |s_h - s_{\max\{1,h-1\}}|$, and centered moving-window average $\bar{\xi}_h^{(B)}$ of width $B = \min\{24, d_k\}$ (zero-padded at boundaries), giving $N_{\mathrm{shared}} = [|\mathcal{R}_1|^{-1}\sum_{h\in\mathcal{R}_1}\xi_h,\allowbreak\, |\mathcal{R}_2|^{-1}\sum_{h\in\mathcal{R}_2}\xi_h(0.5+\tilde{R}_h),\allowbreak\, |\mathcal{R}_3|^{-1}\sum_{h\in\mathcal{R}_3}\xi_h(0.5+\tilde{L}_h)]^\top$, $A_{\mathrm{local}} = [\operatorname{RMS}(\xi),\allowbreak\, \operatorname{RMS}(\zeta),\allowbreak\, \operatorname{RMS}(\Delta s),\allowbreak\, \operatorname{RMS}(\bar{\xi}^{(B)})]^\top$, and $\psi(x) = [\bar{s},\allowbreak\, \operatorname{mean}_h(q_h^{\mathrm{ch}}\tilde{P}_h)/P_{\mathrm{cap}},\allowbreak\, \operatorname{mean}_h(q_h^{\mathrm{ch}}+q_h^{\mathrm{rel}})/P_{\mathrm{cap}},\allowbreak\, \operatorname{Quantile}_{0.85}(\xi),\allowbreak\, \operatorname{mean}_h(\xi_h\tilde{L}_h),\allowbreak\, \operatorname{mean}_h(\xi_h\min\{\tilde{R}_h, 1.5\}),\allowbreak\, \min_h s_h,\allowbreak\, A_{\mathrm{local},1:2}^\top,\allowbreak\, N_{\mathrm{shared},1:3}^\top]^\top$.

\paragraph{3. Urban arterial signal timing.}
Public inputs $\cI_k^{\mathrm{pub}}$ comprise $n_{\mathrm{tls}}$ intersections, $d_k$ green phases $[\underline{g}_i, \overline{g}_i]$, intersection map $\tau(i)$, overhead $o_j$, $H=40$ cycles ($h = 0,\dots,H-1$) of public arrivals $\hat{A}_{h,i}$ (tertiles $\mathcal{R}_{1:3}$, with external inflow $0.68\hat{A}_{h,i}$), saturation flow $\mu_{\mathrm{sat}}=0.52\text{ veh/s}$, lane cap $C_{\mathrm{lane}}=38\text{ veh}$, and turning matrix $R$ ($R_{i,(i+2)\bmod d_k}=0.24$, $R_{i,(i+3)\bmod d_k}=0.08$, zero otherwise). Policy $x \in [0,1]^{d_k}$ sets green $g_i = \underline{g}_i + x_i(\overline{g}_i - \underline{g}_i)$, cycle $C_{\tau(i)} = o_{\tau(i)} + \sum_{i':\tau(i')=\tau(i)} g_{i'}$, split $\gamma_i = g_i / C_{\tau(i)}$, red fraction $r_i = \operatorname{clip}(1-\gamma_i, 0.10, 0.92)$, and capacity $\bar{c}_i = 90\mu_{\mathrm{sat}}\gamma_i$. Propagating queues $q_{h,i}$ across $h = 0,\dots,H-1$ from $q_{0,i}=0$ with available demand $a_{h,i} = q_{h,i} + 0.68\hat{A}_{h,i}$, spillback factor $\vartheta_{h,i} = \operatorname{clip}(1 - 0.35\max\{q_{h,i}/C_{\mathrm{lane}} - 0.65, 0\}, 0.45, 1)$, served flow $f_{h,i} = \min\{a_{h,i}, \bar c_i\vartheta_{h,i}\}$, residual queue $q_{h,i}^+ = \max\{a_{h,i}-f_{h,i}, 0\}$, stops $z_{h,i} = f_{h,i} r_i (90/\max\{C_{\tau(i)},35\}) + 0.65 q_{h,i}^+$, and $q_{h+1} = q_h^+ + R^\top f_h$ yields per-cycle metrics ($h=0,\dots,H-1$) $\bar{q}_h = (d_k C_{\mathrm{lane}})^{-1}\sum_i q_{h,i}^+$, $\tilde{s}_h = d_k^{-1}\sum_i\max\{q_{h,i}/C_{\mathrm{lane}}-0.55,0\}$, and $\bar{z}_h = (\sum_i z_{h,i})/\max\{\sum_i\bar c_i, 10^{-6}\}$, oversaturation $v_i^+ = \max\{(H^{-1}\sum_{h=0}^{H-1}\hat A_{h,i})/\max\{\bar c_i,10^{-6}\} - 0.80, 0\}$, and intersection queue dispersion $\mathrm{CV}_{\mathrm{tls}} = \operatorname{SD}_m(Q_{\mathrm{tls},m})/(\operatorname{mean}_m(Q_{\mathrm{tls},m})+10^{-6})$ with $Q_{\mathrm{tls},m} = \sum_{h=0}^{H-1}\sum_{i:\tau(i)=m} q_{h,i}^+$, forming $N_{\mathrm{shared},r} = |\mathcal{R}_r|^{-1}\sum_{h \in \mathcal{R}_r}(\bar{q}_h + \tilde{s}_h)$, $A_{\mathrm{local}} = [\operatorname{RMS}_h(\bar{q}),\allowbreak\, \operatorname{RMS}_i(v^+),\allowbreak\, \operatorname{RMS}_h(\bar{z}),\allowbreak\, \operatorname{RMS}_i((C_{\tau(i)}-90)/90)]^\top$, and $\psi(x) = [\operatorname{mean}_i(\gamma_i),\allowbreak\, \operatorname{mean}_i(C_{\tau(i)})/90,\allowbreak\, \operatorname{SD}_i(C_{\tau(i)})/90,\allowbreak\, \operatorname{mean}_h(\bar{q}_h),\allowbreak\, \max_h \bar{q}_h,\allowbreak\, \operatorname{mean}_h(\bar{z}_h),\allowbreak\, \mathrm{CV}_{\mathrm{tls}},\allowbreak\, A_{\mathrm{local},1:2}^\top,\allowbreak\, N_{\mathrm{shared},1:3}^\top]^\top$.

\paragraph{4. Author-constructed cross-dimension \texttt{FACSIZE-Ext} and \texttt{TandemQueueNv} benchmarks with $\psi^{\mathrm{generic}}(x)$.}
When no simulator fluid equation is available, reshaping $x \in [0,1]^{W h_k}$ as $X \in [0,1]^{W \times h_k}$ alongside public normalized profile $\tilde{\ell}_{1:W}$ (tertiles $\mathcal{R}_{1:3}$) defines simulator-free $\psi^{\mathrm{generic}}(x) \in \R^{12}$ from channel means $\mu_c$, period means $\bar{x}_w$, quantiles, dispersion $s_{\mathrm{disp}}(X) = \operatorname{mean}_w\operatorname{SD}_c(X_{w,\cdot})$ for $h_k > 1$ and $\operatorname{SD}_w(X_{\cdot,1})$ for $h_k = 1$, ramping norms, and tertile load-gap averages: $A_{\mathrm{local}}^{\mathrm{gen}} = [\operatorname{RMS}_w(\max\{0.65 - \bar{x}_w, 0\}),\allowbreak\, \operatorname{RMS}_{w,c}(X_{w+1,c} - X_{w,c}),\allowbreak\, \operatorname{RMS}_w(\max\{0.35 - \min_c X_{w,c}, 0\}),\allowbreak\, \operatorname{RMS}_{w,c}(X_{w,c} - \mu_c)]^\top$, $N_{\mathrm{shared},r}^{\mathrm{gen}} = \max\{0, |\mathcal{R}_r|^{-1}\sum_{w\in\mathcal{R}_r}\tilde{\ell}_w(1.05 - \bar{x}_w)\}$, and $\psi^{\mathrm{generic}}(x) = [\mu_1,\allowbreak\, \mu_{\min\{2,h_k\}},\allowbreak\, \bar{x},\allowbreak\, \operatorname{Quantile}_{0.15}(\bar{x}),\allowbreak\, \operatorname{Quantile}_{0.85}(\bar{x}),\allowbreak\, s_{\mathrm{disp}}(X),\allowbreak\, \operatorname{Quantile}_{0.15}(\bar{x} - 0.45\tilde{\ell}),\allowbreak\, (A_{\mathrm{local},1:2}^{\mathrm{gen}})^\top,\allowbreak\, (N_{\mathrm{shared},1:3}^{\mathrm{gen}})^\top]^\top$. We evaluate $\psi^{\mathrm{generic}}(x)$ across two variable-dimension families:
\begin{itemize}
  \item \emph{Cross-dimension facility sizing adapted from \texttt{SimOpt FACSIZE-1} (\citealp{eckman2023diagnostic,eckman2023simopt}):} Extending the demand and joint-stockout structure of \texttt{FACSIZE-1} beyond fixed $3$-facility presets, each generated task $k$ sizes $d_k$ regional facilities ($d_s \in \{6, 9\}$ across $M_{\mathrm{src}}=6$ source networks with seeds $910{,}000 + 521 s$, $s=0,\dots,5$; $d_t \in \{18, 24\}$ across $24$ disjoint target networks with seeds $950{,}000 + 521 t$, $t=0,\dots,23$, with matched initial, search-RNG, verification, and audit seeds across all eight arms; shared search RNGs couple proposal and replication draws within arms that consume identical RNG calls). Public demand means follow $b_k \sim \mathrm{Unif}(92, 112)$ modulated by $\hat{\mu}_i = b_k\big(1 + a_k\sin(2\pi(i-1)/d_k + \phi_k)\big)$ ($a_k \sim \mathrm{Unif}(0.12, 0.24)$, $\phi_k \sim \mathrm{Unif}(0, 2\pi)$), with unit costs $c_i \sim \mathrm{Unif}(0.85, 1.25)$, normalized public load profile $\tilde\ell_i = d_k c_i\hat\mu_i/\sum_{j=1}^{d_k} c_j\hat\mu_j$, and capacities $\kappa_i(x) = (0.95 + 2.10 x_i)\hat{\mu}_i$ around feasible status quo $x_i^{\mathrm{sq}} \equiv 0.88$ ($J_k(x^{\mathrm{sq}}) = 2.79800$). Private demand $D \in \R_+^{d_k}$ follows rejection-sampled nonnegative multivariate normal $D \sim \mathcal{N}(\mu^{\mathrm{true}}, \Sigma^{\mathrm{true}}) \mid \{D \ge 0\}$ ($\mu_i^{\mathrm{true}} = (1 + b_i)\hat{\mu}_i$, $b_i \sim \mathrm{Unif}(0.02, 0.07) s_{\mathrm{shift}}$, SDs $\hat{\mu}_i \cdot \mathrm{Unif}(0.38, 0.46)\sqrt{s_{\mathrm{shift}}}$, correlation $\rho_{ij} = \rho_0 + (1-\rho_0)\exp(-|i-j|/\ell_c)$ with $\rho_0 \sim \mathrm{Unif}(0.28,0.45)$ and $\ell_c \sim \mathrm{Unif}(2.0,4.5)$, $s_{\mathrm{shift}} = 1.0$ on sources and $1.25$ on targets). Each replication returns normalized installation cost $Y_f(x) = (\sum_{i=1}^{d_k} c_i \hat{\mu}_i)^{-1}\sum_{i=1}^{d_k} c_i \kappa_i(x) + 10^{-4}\varepsilon_f$ ($\varepsilon_f \sim \mathcal{N}(0, 1)$) and maximum relative stockout margin $Y_g(x) = \max_{1 \le i \le d_k} (D_i - \kappa_i(x))/\hat{\mu}_i$ ($\{Y_g(x) > 0\} = \{\exists\, i : D_i > \kappa_i(x)\}$ at $\alpha = 0.05$); on $d_t\in\{18,24\}$, the three equal-size tertiles of $\tilde\ell$ give the exact expected-cost identity $J_k(x) = 3.155 - 0.7(\psi_{10}^{\mathrm{generic}}(x)+\psi_{11}^{\mathrm{generic}}(x)+\psi_{12}^{\mathrm{generic}}(x))$ whenever $\max_{w\in\mathcal{R}_r}\bar x_w \le 1.05$, with $10^{-4}$ observation noise SD.
  \item \emph{Four-channel tandem queueing--newsvendor (\texttt{TandemQueueNv}):} Each task ($W_s \in \{6,8\} \to W_t \in \{12,16\}$, $d_k = 4 W_k$, $s_{\mathrm{shift}}=1.0$ on sources and $1.30$ on targets) draws base arrival rate $b_0 \sim \mathrm{Unif}(9.5, 13.5)$ with sinusoidal public forecast $\hat\lambda_w = b_0[1 + a_1\sin(2\pi(w-1)/W_k + \phi_1) + 0.10\cos(4\pi(w-1)/W_k)]$ ($w=1,\dots,W_k$, $a_1\sim\mathrm{Unif}(0.18,0.34)$, $\phi_1\sim\mathrm{Unif}(0,2\pi)$), capacity bounds $[\mu_{\min},\mu_{\max}]=[0.72,1.95]b_0$ ($c_{w,j}=\mu_{\min}+X_{w,j}(\mu_{\max}-\mu_{\min})$ for $j=1,2,3$), order bounds $[q_{\min},q_{\max}]=[0.65,1.75]b_0$ ($q_w=q_{\min}+X_{w,4}(q_{\max}-q_{\min})$), station cost weights $\omega_{1:3}\sim\mathrm{Unif}(0.85,1.25)^3$, order cost $\omega_{\mathrm{nv}}\sim\mathrm{Unif}(0.55,0.80)$, buffer cap $B_{\mathrm{cap}}=1.65 b_0$, and SLA cap $\tau_{\mathrm{sla}}\sim\mathrm{Unif}(1.25,1.52)$. Zero-initialized AR(1) shocks $z_1 = \sqrt{1-0.52^2}\,\varepsilon_1$, $z_w = 0.52 z_{w-1} + \sqrt{1-0.52^2}\,\varepsilon_w$ ($\varepsilon_w \stackrel{\mathrm{i.i.d.}}{\sim}\mathcal{N}(0,1)$, $\Var(z_w)=1-0.52^{2w}$) generate arrivals $D_w = \hat\lambda_w\exp(\mu_{\mathrm{reg}(w)}^{\mathrm{priv}} + \sigma_{\mathrm{arr}}z_w - \tfrac12\sigma_{\mathrm{arr}}^2)$ ($\sigma_{\mathrm{arr}}\sim\mathrm{Unif}(0.16,0.25)\sqrt{s_{\mathrm{shift}}}$, forecast-tertile drifts $\mu_{1:3}^{\mathrm{priv}}\sim\mathrm{Unif}(0.03,0.09)^3 s_{\mathrm{shift}}$) and effective service capacities $\tilde\mu_{w,j} = c_{w,j}\exp(\mathrm{CV}\eta_{w,j}-\tfrac12\mathrm{CV}^2)$ ($\mathrm{CV}\sim\mathrm{Unif}(0.22,0.32)\sqrt{s_{\mathrm{shift}}}$, $\eta_{w,j}\stackrel{\mathrm{i.i.d.}}{\sim}\mathcal{N}(0,1)$). Starting from $Q_{0,1:3}=0$ and upstream inventory $I_0 = 0.20\mu_{\max}$, each window $w=1,\dots,W_k$ updates $A_w = I_{w-1}+q_w$, shortage $S_w^{\mathrm{mat}}=\max\{D_w-A_w,0\}$, carryover $I_w = \min\{\max\{A_w-D_w,0\}, 0.60\mu_{\max}\}$, and station-1 inflow $R_{w,1}=D_w-S_w^{\mathrm{mat}}$; then for $j=1,2,3$ sequentially, load $L_{w,j}=Q_{w-1,j}+R_{w,j}$, downstream blocking $b_{w,j}=\operatorname{clip}(1 - 0.45\max\{Q_{w-1,j+1}/B_{\mathrm{cap}} - 0.55, 0\}, 0.45, 1)$ for $j\in\{1,2\}$ and unblocked exit $b_{w,3}\equiv 1$, served flow $F_{w,j}=\min\{L_{w,j},\tilde\mu_{w,j}b_{w,j}\}$, residual backlog $Q_{w,j}=\max\{L_{w,j}-F_{w,j},0\}$, $R_{w,j+1}=F_{w,j}$, and $\rho_{w,j}=L_{w,j}/\max\{\tilde\mu_{w,j}b_{w,j},10^{-4}\}$, accumulating window delay excess $\mathrm{excess}_w = 1.15 S_w^{\mathrm{mat}} + \sum_{j=1}^3[0.55\max\{\rho_{w,j}-0.86,0\}L_{w,j} + 0.45 Q_{w,j}]$. Each replication returns $Y_f = W_k^{-1}\sum_{w=1}^{W_k}[\sum_{j=1}^3\omega_j(c_{w,j}/\mu_{\max})^{1.35} + \omega_{\mathrm{nv}}(q_w/q_{\max}) + (0.18 I_w + 1.35 S_w^{\mathrm{mat}} + 0.42\sum_{j=1}^3 Q_{w,j})/\mu_{\max}] + 0.12\operatorname{mean}(\Delta X_{\cdot,1:3}^2)$ and centered SLA ratio $Y_g = (\sum_{w=1}^{W_k} \mathrm{excess}_w)/(\sum_{w=1}^{W_k} D_w + 10^{-6}) - \tau_{\mathrm{sla}}$ at $\alpha = 0.05$, using $\psi^{\mathrm{generic}}(x)$ with $\tilde\ell_w = \hat\lambda_w/\bar\lambda$.
\end{itemize}

\section{Parameter Choices and Blockwise Comparison Families}\label{ec:lean_map}\label{ec:provenance}

Section~\ref*{ec:proofs} collects the supporting variance, shrinkage, and stopping identities referenced in the main text; the anonymous replication supplement also provides Lean~4.31.0 formalizations of 24 supporting algebraic, finite-sum, moment, and pathwise curtailment identities, whereas Theorems~\ref{thm:cert_price}--\ref{thm:consistency} are proved analytically in Section~\ref{sec:theory} and Section~\ref*{ec:theory_proofs} (supplement documentation details the sealed execution snapshots and post-campaign split-routing verification utilities). Table~\ref{tab:method_names} summarizes all evaluated procedures, Table~\ref{tab:ec_hyperparams} lists fixed algorithmic parameters alongside one-at-a-time sensitivity checks (including variance buffer $\{0.15, 0.35, 0.55\}$ on $24$ frozen decision states and release cutoff, variance buffer, and contender cap on upstream \texttt{FACSIZE-1}), and Table~\ref{tab:ec_protocol_diff} documents the blockwise Holm comparison families.

\begin{table}[!htbp]
\centering\small
\caption{Summary of compared search and terminal procedures.}\label{tab:method_names}
\begin{tabular}{@{}>{\raggedright\arraybackslash}p{.26\textwidth}p{.68\textwidth}@{}}
\toprule
Procedure & Specification \\
\midrule
\texttt{Cascade KG} & Archive-prior GP with three-slot cascade lookahead~\eqref{eq:eckg_score} and guarded three-slot certification. \\
\texttt{Single-slot KG} & Scores queries by primary-slot pass-power improvement under the identical archive model and three-slot certification contract. \\
\texttt{Co-designed single-slot KG} & Closed-loop single-slot KG trained from step $n=0$ for the full-$\delta$ single-slot test $(K,\delta=0.05)$ ($K\in\{253,260\}$), evaluated under both unthresholded working-utility nomination and safeguarded $a_0\ge 0.55$ primary nomination over $\mathcal{D}_N$ (paired with fair single-slot re-nomination on frozen $\mathcal{F}_N$ without backup discounting). \\
\texttt{Latent NEI} & Internal warm-stack acquisition substitution using $32$ antithetic joint posterior draws and a nominal $p\le 0.05$ feasibility threshold under the identical archive model, proposal pool, and three-slot certification contract as \texttt{Cascade KG}. \\
\texttt{Marginal KG} & Replaces finite-test pass power in single-slot acquisition by latent feasibility probability $\Prob(p_t(x)\le\alpha)$ ($\alpha=0.05$). \\
\texttt{Tightened marginal KG} & Keeps marginal acquisition and $\alpha=0.05$ three-slot certification, tightening the search cap to $\alpha'=0.01494$ (50\%-power median) or $\alpha'=1/112$ (critical rate). \\
\texttt{Matched screen} & Holds cost-sorted candidate targets fixed while replacing marginal feasibility with primary-test pass power. \\
\texttt{Pooled GP} & Fits a pooled GP to historical observations and a residual GP to target discrepancies. \\
\texttt{CA-TS} & Lightweight archive-free backend fitting a target-only GP and within-policy variance model on $\psi(x)$ from cold-DCT initial points, querying via single-draw primary pass power, and certifying via the three-slot contract. \\
\texttt{Target-LOO KG} & Selects source vs.\ target weighting by leave-one-policy-out predictive log likelihood with the source archive fixed. \\
\texttt{Lite} & Pairs diagonal source coefficient covariance with single-slot pass-power KG. \\
\texttt{cKG-raw}, \texttt{cKG-summary} & Full-pool constrained KG \citep{ungredda2024bayesian} on raw controls or public summary $\psi(x)$. \\
\texttt{MISO}, \texttt{RGPE}, \texttt{Bootstrap rank GP} & Fixed-archive discrepancy GP \citep{poloczek2017multi}, within-LOO ranking ensemble \citep{feurer2018scalable}, and 64-bootstrap ranking GP ensemble on $\psi(x)$. \\
\texttt{T-Unvisited}, \texttt{T-MaxU} & Frozen-$\mathcal{F}_N$ counterfactuals allowing unvisited nominees or maximizing~\eqref{eq:working_cascade_utility} over triples of the top 14 evaluated policies. \\
\texttt{Archive KG}, \texttt{Archive TS} & Archive-prior GP with single-slot pass-power KG or single-draw posterior sampling and unguarded three-slot certification in the $9{,}796$-run multi-budget, heterogeneous-archive, and live-\texttt{SUMO} suites. \\
\bottomrule
\end{tabular}
\end{table}

\input{tables/table_ec_hyperparams}

\begin{table}[!htbp]
\centering\scriptsize
\caption{Comparison families used for blockwise Holm adjustment.}\label{tab:ec_protocol_diff}
\begin{tabular}{@{}>{\raggedright\arraybackslash}p{.27\textwidth}>{\raggedright\arraybackslash}p{.62\textwidth}r@{}}
\toprule
Outcome and cohort & Comparison family & Tests\\
\midrule
Deployed cost, 72 DES tasks & \texttt{Single-slot KG}, \texttt{Marginal KG}, \texttt{Target-LOO KG}, \texttt{CA-TS} vs.\ \texttt{Cascade KG} & 4\\
Deployed cost, 14 Grid tasks & Same four comparisons on $336$-coordinate storage policies & 4\\
Deployed cost, 86 pooled tasks & Same four comparisons, scaled within domain (\texttt{Matched screen} is diagnostic) & 4\\
Cold-start cost, four domains & Target-only GP and weak-prior shared basis vs.\ cold archive prior ($2$ per domain) & 8\\
Constraint shape, 72 unseen tasks & Isotropic vs.\ diagonal, isotropic vs.\ full, diagonal vs.\ full, permuted vs.\ full (kernel and online) & 8\\
Adapted baseline cost, 72 tasks & \texttt{SCBO}, \texttt{Latent NEI}, \texttt{Bootstrap rank GP}, \texttt{Pooled GP} vs.\ \texttt{Cascade KG} & 4\\
Closed-loop contract checks, 72 tasks & Unvisited single-slot, restricted max-$U$, $100$-step $k^\star\!=\!0$ vs.\ \texttt{Cascade KG} & 3\\
Frozen terminal checks, 72 tasks & \texttt{T-Unvisited} and \texttt{T-MaxU} vs.\ \texttt{Cascade KG} & 2\\
Tandem queue cost, 24 tasks & \texttt{Marginal KG}, \texttt{Latent NEI}, \texttt{SCBO}, \texttt{CA-TS} vs.\ \texttt{Cascade KG} & 4\\
Gate MSE, 72 tasks ($r=2$) & Five meta-priors (5-arm calibration family with \texttt{MISO} and within-LOO \texttt{RGPE} reported alongside), four prior-component ablations, and four $\psi$/forecast variants & 15\\
External solver cost, 86 tasks & \texttt{cKG-raw}, \texttt{cKG-summary}, \texttt{MISO}, \texttt{RGPE} (5-arm sensitivity adding \texttt{Lite}: Holm $p=.0094$ \texttt{MISO}, $.0394$ \texttt{Lite}) & 4\\
Facility cost, 24 networks & \texttt{Single-slot KG}, \texttt{Marginal KG}, \texttt{cKG-raw}, \texttt{SCBO}, \texttt{CA-TS} vs.\ \texttt{Cascade KG} & 5\\
Gate MSE, 72 tasks ($r=4$) & Target-only GP, weak prior, empirical-Bayes dictionary, \texttt{MISO}, \texttt{RGPE} vs.\ full online prior & 5\\
\bottomrule
\end{tabular}
\end{table}

\FloatBarrier
Across the $70$ tests listed in Table~\ref{tab:ec_protocol_diff}, a single global Bonferroni threshold would be $.05/70=.00071$: pooled \texttt{Marginal KG} (raw $p=.0042$), \texttt{MISO} ($.0023$), facility \texttt{Single-slot KG} ($.0066$), and two-replicate pass-power MSE over target-only GP ($.0083$) pass their designated blockwise Holm adjustments while exceeding $.00071$. Mechanism-focused follow-up studies---equal-budget frozen single-slot verification replays, fair single-slot frozen re-nominations and safeguarded closed-loop co-designed single-slot KG ($K\in\{253,260\}$), tightened-$\alpha'$ marginal KG ($\alpha'\in\{0.01494,1/112\}$), five-arm \texttt{FACSIZE-Ext} acquisition and backbone diagnostics (Table~\ref{tab:facsize_diagnostics}), and the matched-pool Model~B \texttt{SimOpt} Probit-GP check---form separate diagnostic evaluations outside Table~\ref{tab:ec_protocol_diff}; the four-domain follow-ups report task-weighted standardized two-sided Student $t$-tests and pointwise 95\% confidence intervals ($n=86, \mathrm{df}=85$), the \texttt{FACSIZE-Ext} diagnostic suite reports native-cost paired $t$-tests ($n=24, \mathrm{df}=23$; plus four-arm Holm $p$ against warm \texttt{Cascade KG}), and the eight-stream \texttt{SimOpt} check reports paired-$t$ intervals alongside two-sided $2^8$ sign-flip $p$-values (exact under sign symmetry of paired differences, coinciding with the exact binomial sign test on the four reported Gaussian--Probit contrasts, where all nonzero stream differences share one sign).

\section{Extended Operating-Risk, Posterior Calibration, Screening, and Archived Cohort Tables}\label{ec:matched_variances}\label{ec:terminal_replay}

Table~\ref{tab:metaprior_decomp} and Table~\ref{tab:contract_gates} report cold-start prior decompositions and contract/curtailment ablations. Tables~\ref{tab:direct_prop}--\ref{tab:ec_screen_census} detail unseen-task posterior calibration, external solver comparisons, \texttt{FACSIZE-Ext} attribution and search-stall telemetry (Table~\ref{tab:facsize_diagnostics}), per-domain operating-risk and guard/rescue counts, the $96$-state menu-proxy census, $16$-variant calibration and $\omega_M$ scaling, and candidate-screen caps $\{8,16,32,64\}$. In the fair single-slot follow-up (Table~\ref{tab:equal_budget_terminal}), decision budgets retain $K \in \{253, 260\}$ draws per stream ($43{,}516$ and $44{,}720$ verification draws across $172$ streams), while separate execution-ledger accounting records raw reconstruction/coupled-extension and audit calls ($23{,}392$ search, $69{,}866$ raw verification, $434{,}000$ operating-audit, and $176{,}000$ verification-law audit calls for fair frozen re-nomination; $46{,}784$ search, $88{,}236$ verification, $810{,}000$ operating-audit, and $328{,}000$ verification-law audit calls for safeguarded co-design; zero new source-fit calls); the five-arm \texttt{FACSIZE-Ext} diagnostic suite consumed $32{,}640$ search, $51{,}456$ verification, and $542{,}000$ audit calls. On the $28$ fallback-rescued \texttt{Cascade KG} streams in Table~\ref{tab:surge_compliance} (rows of the bundled equal-budget replay ledger with Slot-0 violations $>1$ in $112$ draws and positive cascade certification), the independent primary-policy audit violation counts are $49, 105, 14, 87, 51, 66, 33, 93, 128, 13, 39, 85, 29, 50, 75$ out of $2{,}000$ in Inventory (tasks $0,2,2,3,3,6,7,10,13,16,17,19,20,22,23$), $128, 63, 25$ out of $2{,}000$ in Staffing (tasks $1,17,17$), $202, 119, 22, 511$ out of $8{,}000$ on Grid's disjoint held-out audit pool (tasks $0,2,2,11$), and $25, 41, 123, 21, 11, 15$ out of $2{,}000$ in Traffic (tasks $2,18,20,21,22,23$), giving range $22/8{,}000 = 0.275\%$ to $128/2{,}000 = 6.400\%$, median $(49+50)/4{,}000 = 2.475\%$, $18/28$ strictly above $1.493995\%$, $11/28$ above $2.87\%$, and $5/28$ above $5\%$. Tables~\ref{tab:independent_panel}--\ref{tab:terminal_replay} archive the $432$-run single-slot quadrature panel and $48$-task unshrunk-prior diagnostics.

\input{tables/table_metaprior_decomposition}
\input{tables/table_contract_and_gates}
\input{tables/table_direct_propagation}
\input{tables/table_frontier_and_oracle}
\input{tables/table_plan_b_facsize_diagnostics}
\input{tables/table_surge_compliance}
\input{tables/table_prefix_census}
\input{tables/table_ec_full_propagation}
\input{tables/table_ec_screen_census}
\input{tables/table_independent_panel}
\input{tables/table_operating_policy}
\input{tables/table_matched_policy}
\input{tables/table_matched_contrasts}
\input{tables/table_matched_variances}
\input{tables/table_terminal_replay}

\FloatBarrier
\section{Extended 9,796-Run Multi-Budget, Heterogeneous-Archive, Live SUMO, and Amortization Suite}\label{ec:shared_panel}

\subsection{Cross-horizon budget scaling and shared four-family suite}\label{ec:shared_panel_sub}
\begin{figure}[!htbp]
  \centering
  \includegraphics[width=0.95\textwidth]{figures/fig2_horizon_scaling.pdf}
  \caption{Cross-horizon deployed cost $\calL_{\mathrm{SQ}}$ (task-level mean $\pm$ SE; horizontal ticks slightly offset for visibility) across online budgets $N \in \{8, 15, 30, 60\}$ in the $7{,}544$-run shared four-family suite.}\label{fig:horizon_scaling}
\end{figure}

Figure~\ref{fig:horizon_scaling}, Figure~\ref{fig:ec_diagnostics}, and Tables~\ref{tab:broad_summary}--\ref{tab:amortization} report the $9{,}796$-run multi-budget and stress-test suite: $7{,}544$ shared-panel runs across search budgets $N \in \{8,15,30,60\}$ (Section~\ref{ec:shared_panel_sub}), $2{,}108$ heterogeneous-archive runs, and $144$ calibrated microscopic \texttt{SUMO} runs (Section~\ref{ec:live_sumo_sub}, alongside $40$ uncalibrated stress runs and source-archive amortization).

\input{tables/table_broad_summary}
\input{tables/table_main}
\input{tables/table_ablations}
\input{tables/table_verification_audit}

\FloatBarrier
\subsection{Heterogeneous archives, microscopic SUMO, and archive amortization}\label{ec:archived_sensitivity}\label{ec:live_sumo_sub}
Figure~\ref{fig:ec_diagnostics} and Tables~\ref{tab:messy_archive}--\ref{tab:amortization} evaluate within-policy variance estimation under target shift, archive robustness when historical logs mix unequal replication counts ($r_a \ge 1$) and mismatched risk thresholds ($\alpha_m \neq \alpha_t$), closed-loop microscopic \texttt{SUMO} signal control on \texttt{Ingolstadt21}, and offline archive-call amortization across multiple target tasks.
\begin{figure}[!htbp]
  \centering
  \includegraphics[width=0.96\textwidth]{figures/fig3_diagnostics_and_messy.pdf}
  \caption{(a) Out-of-sample heteroscedastic log-variance RMSE under $1.3\times$ target shift ($r=4$), comparing raw prior-residual NNLS against centered within-policy $S^2/(r-1)$ NNLS. (b) Mean net gain on $\calL_{10\%}$ over status quo across all four domains under heterogeneous enterprise archives ($r_a \ge 1$, $\alpha_m \neq \alpha_t$).}\label{fig:ec_diagnostics}
\end{figure}

\input{tables/table_messy_archive}
\input{tables/table_live_sumo}
\input{tables/table_amortization}

```


## FILE: `sections/10_archive_model.tex`
```latex
\subsection{Fitting the optional archive model}\label{ec:archive_fit}
We standardize and weight historical archive records using only public exposure summaries and observed outcomes:
\begin{enumerate}
  \item \textbf{Empirical Inverse-Occupancy Balancing.} Standardizing $\tilde{\psi}_a = \operatorname{diag}(\hat{\sigma}_\psi)^{-1}(\psi_a - \hat{\mu}_\psi)$ and setting squared bandwidth $h_{\mathrm{occ}}^2 = \max\{\operatorname{med}_{a\neq b:\,\|\tilde\psi_a-\tilde\psi_b\|_2>0}\|\tilde\psi_a - \tilde\psi_b\|_2^2,\, 0.25\}$, Gaussian kernel affinities $W_{ab} = \exp(-\|\tilde{\psi}_a - \tilde{\psi}_b\|_2^2 / (2 h_{\mathrm{occ}}^2))$ with occupancy $\hat{\pi}_a = N_{\mathrm{src}}^{-1}\sum_{b=1}^{N_{\mathrm{src}}} W_{ab}$ define self-normalized clipped weights ($\bar{w} = 6$)
  \begin{equation}\label{eq:inv_occ_weights}
    w_a = \frac{\min\{\bar{w},\; \operatorname{med}(\hat{\pi}^{-1})^{-1}\hat{\pi}_a^{-1}\}}{\sum_{b=1}^{N_{\mathrm{src}}} \min\{\bar{w},\; \operatorname{med}(\hat{\pi}^{-1})^{-1}\hat{\pi}_b^{-1}\}},
    \qquad \hat{\nu}_w = \sum_{a=1}^{N_{\mathrm{src}}} w_a \delta_{\tilde{\psi}_a},
  \end{equation}
  mitigating dense solver-cluster skew on observed archive support without extrapolating to unvisited regions.

  \item \textbf{Low-Order Dictionary and Graph-Laplacian Smoothing.} Over $\bar{\psi} = \operatorname{clip}(\tilde{\psi}, -4, 4) \in [-4,4]^{\PsiDim}$ ($d_\psi = \PsiDim$), the $\RawDictDim$-feature dictionary $\varphi(\bar{\psi})$ ($D_{\mathrm{dict}} = \RawDictDim$) concatenates $12$ linear coordinates $\bar\psi_j$, $12$ normalized quadratic terms $(\bar\psi_j^2 - 1)/\sqrt{2}$, $12$ bounded sinusoids $\sin(\tfrac{\pi}{2}\operatorname{clip}(\bar\psi_j/2.5, -1, 1))$, and $16$ cross-products $\bar\psi_i\bar\psi_j$ ($i \in \{1,\dots,4\}$, $j \in \{9,\dots,12\}$, $i \neq j$), dropping modes strictly above the $75$th roughness quantile under normalized Laplacian $L_{\mathrm{sym}} = I - \Lambda_{\mathrm{deg}}^{-1/2} W \Lambda_{\mathrm{deg}}^{-1/2}$ ($39$ retained smooth features $\varphi_{\mathrm{lp}}$ across our continuous-roughness cohorts, or more if quantile ties occur).

  \item \textbf{Gram Whitening, Mode Selection, and Covariance Stabilization.} Truncated whitening $Q_{\mathrm{orth}} = \Sigma_{\mathrm{gram},+}^{-1/2}U_+^\top$ of $G_w = \sum_a w_a \mathring{\varphi}_a \mathring{\varphi}_a^\top$ yields orthonormal archive features $\varphi_a^{\mathrm{orth}} = Q_{\mathrm{orth}}\mathring{\varphi}_a$ (clipped to $[-5, 5]$ on target queries). Per-task ridge-GLS fits $(\hat{\theta}_{m,f}, \hat{\theta}_{m,g})$ weighted by $w_a r_a$ rank modes by cross-task invariance plus squared-effect energy $[\bar\theta_f^2/(s_f^2+10^{-4}) + \tfrac12\overline{\theta_f^2}] + 1.5[\bar\theta_g^2/(s_g^2+10^{-4}) + \tfrac12\overline{\theta_g^2}]$, retaining $r_{\rm act} = \ActiveRank$ active modes ($\tilde{\phi}(x) = [1, \tilde{\varphi}_{S_{\mathrm{act}}}(\psi(x))^\top]^\top \in \R^{d_\phi}$, $d_\phi = 9$). With $\mu_{0,c} = \bar{\theta}_{S_{\mathrm{act}},c}$, $\Sigma_{0,c}^{\mathrm{emp}} = \widehat{\operatorname{Cov}}_m(\hat{\theta}_{m,S_{\mathrm{act}},c})$, $D_{0,c} = \operatorname{diag}(\max\{\operatorname{diag}(\Sigma_{0,c}^{\mathrm{emp}}), 10^{-3}\})$, $s_0 = 0.15$, and $\omega_{\mathrm{src}} = d_\phi / (M_{\mathrm{src}} + d_\phi)$,
  \begin{equation}\label{eq:finite_source_cov}
    \Sigma_{0,c} = \Big(1 + \frac{1}{M_{\mathrm{src}}}\Big)\big((1 - s_0)\Sigma_{0,c}^{\mathrm{emp}} + s_0 D_{0,c}\big) + 10^{-4} I_{d_\phi},
    \qquad
    \widehat{\Sigma}_{0,c}^{\mathrm{stab}} = (1 - \omega_{\mathrm{src}})\,\Sigma_{0,c} + \omega_{\mathrm{src}}\,\operatorname{diag}(\Sigma_{0,c}),
  \end{equation}
  while pruned modes $S_{\mathrm{act}}^c$ define $80$th/$85$th-quantile squared-coefficient energies $\hat e_{\perp,f}, \hat e_{\perp,g}$, kernel features $w_{\perp,c}(x) = \tfrac{1}{2}\,\tilde{\varphi}_{S_{\mathrm{act}}^c}(\psi(x)) \odot \sqrt{\hat{e}_{\perp,c}}$, high-frequency floor $\underline{\sigma}_{\perp,c}^2 = \max\{.25\operatorname{med}_m(\hat\sigma_{\mathrm{res},m,c}^2), 10^{-10}\}$, and envelope $r_{\perp,c}(x) = \sum_{j\in S_{\mathrm{act}}^c}[\tilde\varphi_j(\psi(x))]^2\hat e_{\perp,c,j} + \underline{\sigma}_{\perp,c}^2$.

  \item \textbf{Multi-Replication HVD Hyperprior and DCT Warm Templates.} Over replicated archive records $\{a : r_a \ge 2\}$ with interleaved nonnegative basis $u_{\mathrm{HVD}}(x) = [1,\, A_{\mathrm{local}}(x)^{\odot 2},\, N_1^2,\, \tfrac12(N_1+N_2)^2,\, \tfrac12(N_1+N_3)^2,\, N_2^2,\, \tfrac12(N_2+N_3)^2,\, N_3^2,\, N_{\mathrm{shared}}(x)]^\top \in \R_+^{14}$, NNLS with mean-normalized square-root weights $\tilde\omega_a \propto \sqrt{w_a(r_a-1)}$ and ridge block $0.05 I_{14}$ fits $\gamma_{0,c} \in \R_+^{14}$ (flooring $\gamma_{0,c,0}$ at $\max\{.02\operatorname{med}(s_{a,c}^2), 10^{-10}\}$ and setting $\underline{b}_{0,g} = \max\{.25 Q_{.75}((s_{a,g}^2 - u_a^\top\gamma_{0,g})_+), .02\operatorname{med}(s_{a,g}^2), 10^{-10}\}$), while top feasible source policies per task are compressed via orthonormal DCT-II ($r_{\rm dct} = 12$) into horizon-invariant warm-start templates.
\end{enumerate}

```


## FILE: `tables/table_prospective_main.tex`
```latex
\begin{table}[!htbp]
\centering
\caption{Active four-domain performance across $86$ tasks ($72$ DES plus $14$ ENTSO-E grid markets, $d_t=336$; $N_0=8, N=60, m_{\mathrm{batch}}=2$, two paired streams/task, zero new source calls), including \textbf{Lite} (\texttt{Diagonal prior} + \texttt{Single-slot KG}). Online Time averages single-thread search-plus-certification seconds; Cert.\ S/A/U classifies certified runs under two-sided 95\% Clopper--Pearson audit CIs vs.\ $\alpha=0.05$ ($0$ verification-pool exceedances $>5\%$ on grid; contrasts in Table~\ref{tab:prospective_contrasts}).}\label{tab:prospective_main}
\scriptsize
\renewcommand{\arraystretch}{0.82}
\setlength{\tabcolsep}{5.0pt}
\begin{tabular}{llccccc}
\toprule
\textbf{Family} & \textbf{Method} & \textbf{$\mathcal{L}_{\mathrm{SQ}}$ (Mean $\pm$ SE)} & \textbf{Calls} & \textbf{Online Time (s)} & \textbf{Cert./runs} & \textbf{Cert.\ S/A/U} \\
\midrule
\multirow{6}{*}{Inventory} & \textbf{Cascade KG} & $1.8065 \pm 0.0350$ & 390.8 & 34.0 & 47/48 & 47/0/0 \\
 & \texttt{Single-slot KG} & $1.8238 \pm 0.0388$ & 367.1 & 11.0 & 48/48 & 48/0/0 \\
 & \texttt{Lite} & $1.8153 \pm 0.0373$ & 361.8 & 8.1 & 47/48 & 47/0/0 \\
 & \texttt{Marginal KG} & $1.8242 \pm 0.0391$ & 357.8 & 9.2 & 48/48 & 48/0/0 \\
 & \texttt{Target-LOO KG} & $\mathbf{1.8025} \pm 0.0361$ & 399.3 & 35.8 & 48/48 & 48/0/0 \\
 & \texttt{CA-TS} & $1.8236 \pm 0.0357$ & 390.8 & 8.7 & 48/48 & 48/0/0 \\
\midrule
\multirow{6}{*}{Staffing} & \textbf{Cascade KG} & $\mathbf{2.5649} \pm 0.0464$ & 365.8 & 34.1 & 48/48 & 48/0/0 \\
 & \texttt{Single-slot KG} & $2.5764 \pm 0.0465$ & 344.0 & 10.5 & 48/48 & 48/0/0 \\
 & \texttt{Lite} & $2.5816 \pm 0.0467$ & 352.2 & 7.7 & 48/48 & 48/0/0 \\
 & \texttt{Marginal KG} & $2.5666 \pm 0.0418$ & 349.3 & 8.7 & 48/48 & 48/0/0 \\
 & \texttt{Target-LOO KG} & $2.5687 \pm 0.0461$ & 357.3 & 36.7 & 48/48 & 48/0/0 \\
 & \texttt{CA-TS} & $2.6293 \pm 0.0477$ & 373.8 & 8.0 & 48/48 & 48/0/0 \\
\midrule
\multirow{6}{*}{Grid} & \textbf{Cascade KG} & $0.0575 \pm 0.0061$ & 392.7 & 32.8 & 25/28 & 21/2/2 \\
 & \texttt{Single-slot KG} & $0.0583 \pm 0.0060$ & 401.9 & 11.5 & 25/28 & 22/1/2 \\
 & \texttt{Lite} & $0.0581 \pm 0.0061$ & 406.9 & 9.0 & 25/28 & 21/1/3 \\
 & \texttt{Marginal KG} & $0.0595 \pm 0.0057$ & 397.7 & 9.8 & 25/28 & 22/2/1 \\
 & \texttt{Target-LOO KG} & $\mathbf{0.0564} \pm 0.0060$ & 393.1 & 33.5 & 25/28 & 22/2/1 \\
 & \texttt{CA-TS} & $0.0574 \pm 0.0064$ & 392.3 & 9.4 & 25/28 & 22/1/2 \\
\midrule
\multirow{6}{*}{Traffic} & \textbf{Cascade KG} & $1.0790 \pm 0.0184$ & 408.6 & 52.2 & 35/48 & 35/0/0 \\
 & \texttt{Single-slot KG} & $1.0827 \pm 0.0183$ & 412.2 & 30.3 & 36/48 & 36/0/0 \\
 & \texttt{Lite} & $1.1045 \pm 0.0223$ & 434.8 & 23.0 & 30/48 & 30/0/0 \\
 & \texttt{Marginal KG} & $1.1078 \pm 0.0226$ & 426.8 & 29.0 & 30/48 & 29/1/0 \\
 & \texttt{Target-LOO KG} & $1.0973 \pm 0.0225$ & 417.6 & 53.7 & 31/48 & 31/0/0 \\
 & \texttt{CA-TS} & $\mathbf{1.0598} \pm 0.0197$ & 405.4 & 28.5 & 41/48 & 41/0/0 \\
\bottomrule
\end{tabular}
\end{table}

```


## FILE: `tables/table_prospective_contrasts.tex`
```latex
\begin{table}[htbp]
\centering
\caption{Task-paired deployed cost contrasts against \textbf{Cascade KG} (`Arm $-$ Cascade KG'; $>0$ favors \textbf{Cascade KG}). Panel~A reports per-domain contrasts, pooled DES ($n=72$), and all-four-domain pooled contrasts ($n=86$, within-domain status-quo SD; four-arm Holm $p$ across the four internal ablations, plus \textbf{Lite}, direct single-slot vs.\ marginal-feasibility, and tightened-threshold marginal KG diagnostics). Panel~B reports domain-regime and task-level initial $\mathcal{F}_0$ median primary pass-power ($\hat{a}_{0,\mathrm{med}}<0.25$) stratifications evaluated on both the $160$-policy production candidate pool ($\mathcal{C}_0$) and a fixed-template diagnostic pool (with each arm's own fixed [prefix-curtailed] $\Delta$Calls and $\Delta$Time vs.\ \textbf{Cascade KG}; between-stratum Welch difference for \textbf{Lite}: $+0.1795$ SD, $95\%$ CI $[-0.0553,0.4142]$, $p=0.130$).}\label{tab:prospective_contrasts}
\scriptsize
\renewcommand{\arraystretch}{0.85}
\setlength{\tabcolsep}{1.9pt}
\begin{tabular}{@{}llcccc@{}}
\toprule
\multicolumn{6}{@{}l}{\textbf{Panel A: Per-Domain Internal Ablations, Pooled DES ($n=72$), and All-Domain Contrasts ($n=86$)}} \\
\textbf{Domain / Panel} & \textbf{Comparator} & \textbf{Arm $-$ Cascade KG [95\% CI]} & \textbf{W/L/T} & \textbf{Raw $p$} & \textbf{Holm $p$} \\
\midrule
\multirow{5}{*}{Inventory ($n=24$)} & \texttt{Single-slot KG} & $+0.0174\ [-0.0007,\,0.0354]$ & 16/8/0 & $0.058$ & $0.175$ \\
 & \texttt{Marginal KG} & $+0.0178\ [-0.0067,\,0.0422]$ & 12/12/0 & $0.146$ & $0.292$ \\
 & \texttt{Target-LOO KG} & $-0.0039\ [-0.0137,\,0.0058]$ & 9/15/0 & $0.413$ & $0.413$ \\
 & \texttt{CA-TS} & $+0.0171\ [0.0019,\,0.0323]$ & 15/9/0 & $0.029$ & $0.116$ \\
 & \texttt{Lite} & $+0.0088\ [-0.0031,\,0.0207]$ & 13/11/0 & $0.138$ & --- \\
\midrule
\multirow{5}{*}{Staffing ($n=24$)} & \texttt{Single-slot KG} & $+0.0114\ [-0.0061,\,0.0290]$ & 12/12/0 & $0.190$ & $0.571$ \\
 & \texttt{Marginal KG} & $+0.0016\ [-0.0173,\,0.0206]$ & 13/11/0 & $0.859$ & $1.000$ \\
 & \texttt{Target-LOO KG} & $+0.0038\ [-0.0113,\,0.0189]$ & 14/10/0 & $0.609$ & $1.000$ \\
 & \texttt{CA-TS} & $+0.0643\ [0.0311,\,0.0976]$ & 19/5/0 & $0.0006$ & $0.002$ \\
 & \texttt{Lite} & $+0.0167\ [-0.0007,\,0.0341]$ & 17/7/0 & $0.060$ & --- \\
\midrule
\multirow{5}{*}{Grid ($n=14$)} & \texttt{Single-slot KG} & $+0.0008\ [-0.0019,\,0.0036]$ & 8/6/0 & $0.534$ & $1.000$ \\
 & \texttt{Marginal KG} & $+0.0020\ [-0.0002,\,0.0042]$ & 8/5/1 & $0.067$ & $0.269$ \\
 & \texttt{Target-LOO KG} & $-0.0011\ [-0.0026,\,0.0004]$ & 4/9/1 & $0.151$ & $0.453$ \\
 & \texttt{CA-TS} & $-0.0001\ [-0.0024,\,0.0023]$ & 7/6/1 & $0.952$ & $1.000$ \\
 & \texttt{Lite} & $+0.0006\ [-0.0020,\,0.0031]$ & 7/6/1 & $0.639$ & --- \\
\midrule
\multirow{5}{*}{Traffic ($n=24$)} & \texttt{Single-slot KG} & $+0.0037\ [-0.0130,\,0.0205]$ & 16/6/2 & $0.647$ & $0.647$ \\
 & \texttt{Marginal KG} & $+0.0288\ [0.0036,\,0.0540]$ & 16/6/2 & $0.027$ & $0.107$ \\
 & \texttt{Target-LOO KG} & $+0.0183\ [-0.0074,\,0.0440]$ & 11/11/2 & $0.154$ & $0.463$ \\
 & \texttt{CA-TS} & $-0.0192\ [-0.0463,\,0.0078]$ & 8/15/1 & $0.154$ & $0.463$ \\
 & \texttt{Lite} & $+0.0255\ [-0.0006,\,0.0517]$ & 16/6/2 & $0.055$ & --- \\
\midrule
\multirow{5}{*}{Pooled DES ($72$)} & \texttt{Single-slot KG} & $+0.0639\ [-0.0187,\,0.1465]$ & 44/26/2 & $0.127$ & $0.382$ \\
 & \texttt{Marginal KG} & $+0.1691\ [0.0423,\,0.2958]$ & 41/29/2 & $0.010$ & $0.039$ \\
 & \texttt{Target-LOO KG} & $+0.0802\ [-0.0379,\,0.1982]$ & 34/36/2 & $0.180$ & $0.382$ \\
 & \texttt{CA-TS} & $+0.0154\ [-0.1192,\,0.1500]$ & 42/29/1 & $0.821$ & $0.821$ \\
 & \texttt{Lite} & $+0.1525\ [0.0305,\,0.2746]$ & 46/24/2 & $0.015$ & --- \\
\midrule
\multirow{9}{*}{All 4 Domains ($86$)} & \texttt{Single-slot KG} & $+0.0605\ [-0.0116,\,0.1325]$ & 52/32/2 & $0.099$ & $0.296$ \\
 & \texttt{Marginal KG} & $+0.1587\ [0.0516,\,0.2658]$ & 49/34/3 & $0.004$ & $0.017$ \\
 & \texttt{Target-LOO KG} & $+0.0580\ [-0.0417,\,0.1577]$ & 38/45/3 & $0.251$ & $0.502$ \\
 & \texttt{CA-TS} & $+0.0123\ [-0.1014,\,0.1260]$ & 49/35/2 & $0.830$ & $0.830$ \\
 & \texttt{Lite} & $+0.1325\ [0.0285,\,0.2366]$ & 53/30/3 & $0.013$ & --- \\
\cmidrule(lr){2-6}
 & \texttt{Marginal KG} $-$ \texttt{Single-slot KG} & $+0.0982\ [-0.0078,\,0.2043]$ & 43/40/3 & $0.069$ & diag. \\
 & \texttt{Marginal KG} $-$ \texttt{Matched screen} & $+0.0530\ [-0.0340,\,0.1400]$ & 41/44/1 & $0.229$ & diag. \\
 & Tightened marginal KG ($\alpha'\!=\!0.0149$) & $+0.0339\ [-0.0619,\,0.1297]$ & 40/44/2 & $0.484$ & diag. \\
 & Tightened marginal KG ($\alpha'\!=\!1/112$) & $+0.1158\ [0.0027,\,0.2289]$ & 49/35/2 & $0.045$ & diag. \\
\midrule
\multicolumn{6}{@{}l}{\textbf{Panel B: Regime \& $\mathcal{F}_0$-Median Pass-Power Stratification ($\hat{a}_{0,\mathrm{med}}<0.25$; $\Delta$Calls [Curt.] / $\Delta$Time)}} \\
\textbf{Regime Stratum ($n$)} & \textbf{Lightweight Arm} & \textbf{Arm $-$ Cascade KG [95\% CI]} & \textbf{W/L/T} & \textbf{Raw $p$} & \textbf{$\Delta$Calls (Curt.)/$\Delta$s} \\
\midrule
\multirow{2}{*}{Safe-Anchor Interior ($48$)} & \texttt{Lite} & $+0.0533\ [0.0098,\,0.0967]$ & 30/18/0 & $0.017$ & $-21.3$ ($-17.2$) / $-26.2$s \\
 & \texttt{Single-slot KG} & $+0.0701\ [0.0110,\,0.1292]$ & 28/20/0 & $0.021$ & $-22.8$ ($-20.2$) / $-23.4$s \\
\multirow{2}{*}{Tight-Boundary / Drift ($38$)} & \texttt{Lite} & $+0.2327\ [0.0016,\,0.4638]$ & 23/12/3 & $0.049$ & $+21.8$ ($-1.6$) / $-27.2$s \\
 & \texttt{Single-slot KG} & $+0.0483\ [-0.1010,\,0.1976]$ & 24/12/2 & $0.516$ & $+5.7$ ($+1.5$) / $-21.6$s \\
\multirow{2}{*}{Prod.\ Pool $\hat{a}_{0,\mathrm{med}}\!<\!.25$ ($31$)} & \texttt{Lite} & $+0.3026\ [0.0252,\,0.5801]$ & 22/7/2 & $0.034$ & $+10.2$ ($-17.8$) / $-28.4$s \\
 & \texttt{Single-slot KG} & $+0.0723\ [-0.1119,\,0.2565]$ & 21/8/2 & $0.429$ & $-9.5$ ($-12.4$) / $-22.2$s \\
\multirow{2}{*}{Diag.\ Pool $\hat{a}_{0,\mathrm{med}}\!<\!.25$ ($31$)} & \texttt{Lite} & $+0.2680\ [-0.0143,\,0.5503]$ & 21/8/2 & $0.062$ & $+5.9$ ($-21.1$) / $-28.3$s \\
 & \texttt{Single-slot KG} & $+0.0529\ [-0.1356,\,0.2415]$ & 20/9/2 & $0.571$ & $-9.5$ ($-14.5$) / $-22.2$s \\
\bottomrule
\end{tabular}
\end{table}

```


## FILE: `tables/table_decision_factor.tex`
```latex
\begin{table}[!htbp]\centering\scriptsize
\caption{Paired representation and acquisition effects on 86 tasks. Units are within-domain status-quo standard deviations. Positive differences favor the second setting. Intervals are task-paired 95\% intervals ($n=86$, $\mathrm{df}=85$). Holm adjustment covers the three factorial contrasts.}\label{tab:decision_factor}
\begin{tabular}{lrrr}\toprule Contrast & Mean & 95\% interval & Holm $p$ \\\midrule
Raw to summary, averaged across rules & $+0.448$ & $[+0.302,+0.593]$ & $<0.001$ \\
Myopic choice to full-pool \texttt{cKG}, averaged across inputs & $+0.343$ & $[+0.219,+0.467]$ & $<0.001$ \\
Summary gain under \texttt{cKG} minus summary gain under myopic choice & $+0.249$ & $[+0.052,+0.446]$ & $0.014$ \\
Raw to summary within full-pool \texttt{cKG} & $+0.572$ & $[+0.412,+0.733]$ & --- \\
Summary \texttt{cKG} to \texttt{Cascade KG} & $+0.055$ & $[-0.089,+0.199]$ & --- \\
\texttt{CA-TS} to \texttt{Cascade KG} & $+0.012$ & $[-0.101,+0.126]$ & --- \\
\texttt{Marginal KG} to \texttt{Cascade KG} & $+0.159$ & $[+0.052,+0.266]$ & --- \\
\bottomrule\end{tabular}\end{table}

```


## FILE: `tables/table_equal_budget_terminal.tex`
```latex
\begin{table}[!htbp]\centering\scriptsize
\caption{Equal-budget single-slot verification versus the three-slot cascade across $86$ tasks ($172$ paired streams; $\alpha=\delta=0.05$; guarded cascade mean $389.1$ fixed-block / $342.0$ curtailed calls, $155/172$ certified; unguarded cascade $U$ mean $304.3$ calls). Contrasts report task-weighted standardized differences (`Single $-$ Cascade', $>0$ favors cascade; weights $24/86$ per DES domain and $14/86$ Grid) with pointwise 95\% CIs and raw two-sided $p$-values ($n=86$, $\mathrm{df}=85$; Holm sensitivity across the eight focal fair-control tests against cascade and $U$ keeps all $p<0.027$). Top panel: frozen \texttt{Cascade KG} primary nominee ($k^\star=11$ enters at $K=361$, matching $K=380$); second panel: fair single-slot re-nomination on frozen $\mathcal{F}_N$ ($a_0\ge 0.55$, no backup discounting); third panel: closed-loop co-designed single-slot KG (unthresholded and safeguarded $a_0\ge 0.55$; safeguarded $K=260$ Inventory point estimate $-0.027$ SD, $p=0.434$, both $47/48$ certified).}\label{tab:equal_budget_terminal}
\setlength{\tabcolsep}{2.5pt}
\renewcommand{\arraystretch}{0.88}
\begin{tabular}{@{}lccccccccc@{}}\toprule
 & & & \multicolumn{4}{c}{Certified by domain} & & \\
\cmidrule(lr){4-7}
Single-slot rule & Calls & Certified & Inventory & Staffing & Grid & Traffic & Single $-$ Cascade [95\% CI] & Raw $p$ \\\midrule
\multicolumn{9}{@{}l}{\emph{Frozen-trajectory single-slot verification (archived \texttt{Cascade KG} primary nominee)}} \\
$K=59,\ k^\star=0$ (min.\ zero-viol.) & 195 & 123/172 & 34/48 & 44/48 & 20/28 & 25/48 & $+0.294\ [+0.167,+0.421]$ & $<0.001$ \\
$K=93,\ k^\star=1$ (min.\ one-viol.) & 229 & 129/172 & 34/48 & 45/48 & 21/28 & 29/48 & $+0.201\ [+0.105,+0.297]$ & $<0.001$ \\
$K=234,\ k^\star=6$ (tight, below mean) & 370 & 143/172 & 41/48 & 46/48 & 21/28 & 35/48 & $+0.106\ [+0.037,+0.176]$ & $0.003$ \\
$K=253,\ k^\star=6$ (mean-matched, 389) & 389 & 140/172 & 39/48 & 46/48 & 21/28 & 34/48 & $+0.124\ [+0.054,+0.194]$ & $<0.001$ \\
$K=260,\ k^\star=7$ (tight, near mean) & 396 & 144/172 & 41/48 & 46/48 & 21/28 & 36/48 & $+0.087\ [+0.027,+0.147]$ & $0.005$ \\
$K=380,\ k^\star=11$ (worst-case cap) & 516 & 146/172 & 42/48 & 47/48 & 21/28 & 36/48 & $+0.070\ [+0.013,+0.128]$ & $0.017$ \\
$K=386,\ k^\star=12$ (above cap) & 522 & 146/172 & 42/48 & 47/48 & 21/28 & 36/48 & $+0.070\ [+0.013,+0.128]$ & $0.017$ \\
\midrule
\multicolumn{9}{@{}l}{\emph{Fair single-slot re-nomination on frozen $\mathcal{F}_N$ ($a_0 \ge 0.55$ against $J$, no backup discounting)}} \\
Fair re-nominated, $K=253,\ k^\star=6$ & 389 & 141/172 & 40/48 & 46/48 & 21/28 & 34/48 & $+0.119\ [+0.048,+0.190]$ & $0.001$ \\
Fair re-nominated, $K=260,\ k^\star=7$ & 396 & 143/172 & 41/48 & 46/48 & 20/28 & 36/48 & $+0.084\ [+0.023,+0.145]$ & $0.007$ \\
\midrule
\multicolumn{9}{@{}l}{\emph{Closed-loop co-designed single-slot KG (trained from step $n=0$ for full $\delta=0.05$)}} \\
Co-designed (unthresh.), $K=253,\ k^\star=6$ & 389 & 139/172 & 45/48 & 44/48 & 21/28 & 29/48 & $+0.201\ [+0.080,+0.322]$ & $0.001$ \\
Co-designed (unthresh.), $K=260,\ k^\star=7$ & 396 & 144/172 & 47/48 & 44/48 & 21/28 & 32/48 & $+0.178\ [+0.067,+0.290]$ & $0.002$ \\
Co-designed ($a_0\!\ge\!.55$), $K=253,\ k^\star=6$ & 389 & 139/172 & 45/48 & 44/48 & 21/28 & 29/48 & $+0.202\ [+0.082,+0.322]$ & $0.001$ \\
Co-designed ($a_0\!\ge\!.55$), $K=260,\ k^\star=7$ & 396 & 143/172 & 47/48 & 44/48 & 20/28 & 32/48 & $+0.169\ [+0.058,+0.281]$ & $0.003$ \\
\midrule
\textbf{Three-slot cascade (ref.)} & \textbf{389.1} & \textbf{155/172} & \textbf{47/48} & \textbf{48/48} & \textbf{25/28} & \textbf{35/48} & --- & --- \\
\bottomrule\end{tabular}\end{table}

```


## FILE: `tables/table_decision_price.tex`
```latex
\begin{table}[!htbp]\centering\scriptsize
\caption{Deployed cost and the price of simulation. Reduction is relative to the status quo. A price is the charge for 100 calls as a percentage of the domain's mean status-quo cost. Final columns give comparator minus \texttt{Cascade KG}, including the charge, in percentage points.}\label{tab:decision_price}
\begin{tabular}{lrrrrrrrr}\toprule & & & & \multicolumn{3}{c}{\texttt{CA-TS}} & \multicolumn{2}{c}{\texttt{Marginal KG}}\\
\cmidrule(lr){5-7}\cmidrule(lr){8-9}
Domain & Tasks & Reduction & Calls & 0\% & 1\% & 5\% & 0\% & 1\% \\\midrule
Inventory & 24 & $4.83\%$ & 390.8 & $+0.90$ & $+0.90$ & $+0.90$ & $+0.94$ & $+0.61$ \\
Staffing & 24 & $22.80\%$ & 365.8 & $+1.94$ & $+2.02$ & $+2.34$ & $+0.05$ & $-0.12$ \\
Grid & 14 & $9.82\%$ & 392.7 & $-0.11$ & $-0.11$ & $-0.13$ & $+3.15$ & $+3.20$ \\
Traffic & 24 & $9.87\%$ & 408.6 & $-1.61$ & $-1.64$ & $-1.77$ & $+2.41$ & $+2.59$ \\
\bottomrule\end{tabular}\end{table}

```


## FILE: `tables/table_native_facility.tex`
```latex
\begin{table}[!htbp]\centering\scriptsize
\caption{Exploratory single-instance results on the upstream three-facility binary-indicator benchmark (\texttt{SimOpt FACSIZE-1}, eight paired solver-seed streams, status-quo cost 900). Top/middle panels report paired differences relative to Gaussian-link \texttt{Cascade KG} (which uses the facility archive prior and warm start; Gaussian-link \texttt{CA-TS} is the matched cold-DCT target-only baseline for the two Model~B Probit-GP rows, which fit a Mat\'ern-$5/2$ objective GP and Laplace Probit-GP with probit-adapted scoring and nomination on identical streams, pool generator, budget, and certification contract). Certified runs had $0/7$ (Probit \texttt{CA-TS}, $7/0/1$ W/L/T, exact $2^8$ sign-flip $p=0.0156$) and $0/8$ (Probit \texttt{Cascade KG}, $8/0/0$ W/L/T, sign-flip $p=0.0078$) independent 4,000-draw audit point estimates above 5\% ($0$ across all Gaussian-link arms). Bottom panel lists all eight paired stream deployed costs.}\label{tab:native_facility}
\begin{tabular}{lrrrr}\toprule Search or setting & Mean cost & Certified & Test calls & Cost change [95\% interval]\\\midrule
Cascade KG (Gaussian link) & 897.70 & 8/8 & 160.0 & $+0.00\ [+0.00,+0.00]$ \\
Single-slot KG (Gaussian link) & 871.30 & 5/8 & 294.0 & $-26.40\ [-95.09,+42.29]$ \\
Marginal KG (Gaussian link) & 871.30 & 5/8 & 294.0 & $-26.40\ [-95.09,+42.29]$ \\
CA-TS (Gaussian link) & 899.81 & 8/8 & 128.0 & $+2.11\ [-0.63,+4.84]$ \\
\midrule
Release threshold 0.50 & 897.70 & 8/8 & 160.0 & $+0.00\ [+0.00,+0.00]$ \\
Release threshold 0.80 & 897.70 & 8/8 & 160.0 & $+0.00\ [+0.00,+0.00]$ \\
Variance buffer 0.175 & 897.15 & 8/8 & 144.0 & $-0.55\ [-2.77,+1.67]$ \\
Variance buffer 0.70 & 897.73 & 8/8 & 144.0 & $+0.03\ [-1.41,+1.46]$ \\
Screen cap 8 & 898.37 & 8/8 & 160.0 & $+0.67\ [-1.22,+2.56]$ \\
Screen cap 32 & 896.05 & 8/8 & 176.0 & $-1.65\ [-4.90,+1.60]$ \\
\midrule
\textbf{CA-TS (Model~B, Probit-GP)} & 734.31 & 7/8 & 241.5 & $-163.39\ [-224.50,-102.27]$ \\
\textbf{Cascade KG (Model~B, Probit-GP)} & 734.86 & 8/8 & 209.5 & $-162.85\ [-237.29,-88.40]$ \\
\midrule
\multicolumn{5}{@{}l}{\emph{Paired stream deployed costs: Gauss.\ Cascade / Gauss.\ CA-TS / Probit CA-TS / Probit Cascade}} \\
\multicolumn{2}{@{}l}{Seed 18101: 900.00 / 900.00 / 709.09 / 815.14} & \multicolumn{3}{l@{}}{Seed 18102: 893.78 / 898.46 / 732.21 / 790.38} \\
\multicolumn{2}{@{}l}{Seed 18103: 891.23 / 900.00 / 760.27 / 753.44} & \multicolumn{3}{l@{}}{Seed 18104: 900.00 / 900.00 / 900.00 / 655.10} \\
\multicolumn{2}{@{}l}{Seed 18105: 900.00 / 900.00 / 685.34 / 882.93} & \multicolumn{3}{l@{}}{Seed 18106: 900.00 / 900.00 / 699.07 / 658.33} \\
\multicolumn{2}{@{}l}{Seed 18107: 900.00 / 900.00 / 723.86 / 673.68} & \multicolumn{3}{l@{}}{Seed 18108: 896.60 / 900.00 / 664.67 / 649.85} \\
\bottomrule\end{tabular}\end{table}

```


## FILE: `tables/table_frontier_and_oracle.tex`
```latex
\begin{table}[htbp]
\centering
\caption{Adapted external baselines (\texttt{cKG} in raw/$\psi$ space, fixed-archive target-only \texttt{MISO}, and fixed-hyperparameter within-LOO \texttt{RGPE}), additional implemented comparators, finite \texttt{Ref-400} gap-closure ratios (anchor-to-\texttt{Ref-400} fraction; values above $100\%$ reflect outperforming the finite $400$-candidate reference), and author-constructed variable-dimension benchmarks (\texttt{FACSIZE-Ext} adapted from \texttt{SimOpt} \texttt{FACSIZE-1}, plus \texttt{TandemQueueNv}) under identical $(112,128,140)$ three-slot certification ($N=60$). Positive contrasts (`Arm $-$ Cascade KG') favor \textbf{Cascade KG}; `W/L/T' counts tasks where \textbf{Cascade KG} achieved lower / higher / equal deployed cost; Holm $p$-values adjust within each reported four-arm (Panel~A) or five/four-arm (Panel~B) comparator block.}\label{tab:frontier_oracle}
\scriptsize
\renewcommand{\arraystretch}{0.88}
\setlength{\tabcolsep}{1.7pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}llccccccc@{}}
\toprule
\multicolumn{9}{@{}l}{\textbf{Panel A: External \& Implemented Baselines ($172$ streams/arm; Pooled $n=86$ \& $72$)}} \\
\textbf{Domain} & \textbf{Method} & \textbf{$\mathcal{L}_{\mathrm{SQ}}$} & \textbf{Ref.} & \textbf{Calls} & \textbf{Cert./} & \textbf{Arm $-$ Cascade KG} & \textbf{W/L/T} & \textbf{Holm} \\
\textbf{(Anc./Ref-400)} &  & \textbf{(Mean $\pm$ SE)} & \textbf{Ratio} &  & \textbf{runs} & \textbf{[95\% CI]} &  & \textbf{$p$} \\
\midrule
\multirow{7}{*}{Inventory ($1.898$/$1.790$)} & \textbf{Cascade KG} & $\mathbf{1.8065} \pm 0.0350$ & 84.8\% & 390.8 & 47/48 & --- & --- & --- \\
 & \texttt{cKG-raw} & $1.8714 \pm 0.0365$ & 24.7\% & 394.1 & 31/48 & $+0.0649\,[0.0477,0.0820]$ & 24/0/0 & $<10^{-4}$ \\
 & \texttt{cKG-summary} & $1.8509 \pm 0.0388$ & 43.6\% & 439.2 & 24/48 & $+0.0444\,[0.0272,0.0617]$ & 20/4/0 & $<10^{-4}$ \\
 & \texttt{MISO} & $1.8342 \pm 0.0357$ & 59.1\% & 438.5 & 29/48 & $+0.0277\,[0.0145,0.0409]$ & 18/6/0 & $0.0005$ \\
 & \texttt{RGPE} & $1.8198 \pm 0.0341$ & 72.4\% & 418.6 & 39/48 & $+0.0134\,[-0.0002,0.0270]$ & 14/10/0 & $0.054$ \\
 & \texttt{Latent NEI} & $1.8166 \pm 0.0354$ & 75.4\% & 386.8 & 48/48 & $+0.0101\,[-0.0032,0.0235]$ & 12/12/0 & $0.260$ \\
 & \texttt{SCBO} & $1.9035 \pm 0.0357$ & -5.0\% & 335.1 & 45/48 & $+0.0971\,[0.0753,0.1188]$ & 24/0/0 & $<10^{-4}$ \\
\midrule
\multirow{7}{*}{Staffing ($3.322$/$2.619$)} & \textbf{Cascade KG} & $2.5649 \pm 0.0464$ & 107.6\% & 365.8 & 48/48 & --- & --- & --- \\
 & \texttt{cKG-raw} & $2.9724 \pm 0.0616$ & 49.7\% & 393.6 & 35/48 & $+0.4074\,[0.3334,0.4814]$ & 24/0/0 & $<10^{-4}$ \\
 & \texttt{cKG-summary} & $2.6791 \pm 0.0537$ & 91.4\% & 331.9 & 45/48 & $+0.1141\,[0.0507,0.1776]$ & 20/4/0 & $0.003$ \\
 & \texttt{MISO} & $2.6110 \pm 0.0555$ & 101.1\% & 361.0 & 46/48 & $+0.0460\,[0.0036,0.0885]$ & 18/6/0 & $0.035$ \\
 & \texttt{RGPE} & $2.6227 \pm 0.0531$ & 99.4\% & 352.8 & 47/48 & $+0.0577\,[0.0188,0.0967]$ & 21/3/0 & $0.011$ \\
 & \texttt{Latent NEI} & $\mathbf{2.5501} \pm 0.0437$ & 109.7\% & 370.7 & 48/48 & $-0.0149\,[-0.0314,0.0017]$ & 10/14/0 & $0.076$ \\
 & \texttt{SCBO} & $3.1918 \pm 0.0626$ & 18.6\% & 351.6 & 42/48 & $+0.6268\,[0.5716,0.6820]$ & 24/0/0 & $<10^{-4}$ \\
\midrule
\multirow{7}{*}{Grid ($0.0638$/$0.0524$)} & \textbf{Cascade KG} & $0.0575 \pm 0.0061$ & 55.3\% & 392.7 & 25/28 & --- & --- & --- \\
 & \texttt{cKG-raw} & $0.0633 \pm 0.0054$ & 3.7\% & 423.6 & 14/28 & $+0.0058\,[0.0022,0.0095]$ & 10/3/1 & $0.017$ \\
 & \texttt{cKG-summary} & $0.0598 \pm 0.0057$ & 35.0\% & 423.6 & 16/28 & $+0.0023\,[-0.0001,0.0047]$ & 8/5/1 & $0.188$ \\
 & \texttt{MISO} & $0.0582 \pm 0.0053$ & 48.8\% & 421.4 & 20/28 & $+0.0007\,[-0.0028,0.0043]$ & 3/10/1 & $1.000$ \\
 & \texttt{RGPE} & $0.0575 \pm 0.0061$ & 54.9\% & 403.6 & 18/28 & $0.0000\,[-0.0042,0.0043]$ & 6/7/1 & $1.000$ \\
 & \texttt{Latent NEI} & $\mathbf{0.0565} \pm 0.0065$ & 64.0\% & 377.3 & 26/28 & $-0.0010\,[-0.0031,0.0011]$ & 5/8/1 & $0.987$ \\
 & \texttt{SCBO} & $0.0613 \pm 0.0056$ & 21.8\% & 411.9 & 21/28 & $+0.0038\,[0.0004,0.0072]$ & 8/6/0 & $0.129$ \\
\midrule
\multirow{7}{*}{Traffic ($1.197$/$1.006$)} & \textbf{Cascade KG} & $1.0790 \pm 0.0184$ & 61.7\% & 408.6 & 35/48 & --- & --- & --- \\
 & \texttt{cKG-raw} & $1.1054 \pm 0.0191$ & 47.9\% & 403.1 & 26/48 & $+0.0264\,[-0.0016,0.0544]$ & 17/6/1 & $0.190$ \\
 & \texttt{cKG-summary} & $\mathbf{1.0421} \pm 0.0124$ & 80.9\% & 371.5 & 43/48 & $-0.0369\,[-0.0654,-0.0083]$ & 7/17/0 & $0.055$ \\
 & \texttt{MISO} & $1.0983 \pm 0.0212$ & 51.6\% & 410.3 & 30/48 & $+0.0193\,[-0.0062,0.0448]$ & 11/11/2 & $0.197$ \\
 & \texttt{RGPE} & $1.0666 \pm 0.0186$ & 68.1\% & 398.2 & 36/48 & $-0.0123\,[-0.0272,0.0025]$ & 5/18/1 & $0.197$ \\
 & \texttt{Latent NEI} & $1.1061 \pm 0.0225$ & 47.6\% & 417.8 & 30/48 & $+0.0271\,[0.0019,0.0523]$ & 14/8/2 & $0.073$ \\
 & \texttt{SCBO} & $1.1681 \pm 0.0183$ & 15.1\% & 476.2 & 10/48 & $+0.0892\,[0.0644,0.1139]$ & 21/1/2 & $<10^{-4}$ \\
\midrule
\textbf{Pooled Panel} & \textbf{Comparator} & \textbf{72 $\Delta$SD} & \textbf{72 Holm} & --- & --- & \textbf{86 Arm $-$ Cascade KG [95\% CI]} & \textbf{W/L/T} & \textbf{86 Holm} \\
\cmidrule(lr){1-9}
\multirow{4}{*}{86 tasks / 72 tasks (Adap.)} & \texttt{cKG-raw} & $72$:\,$+0.690$ & $<10^{-4}$ & --- & --- & $+0.6277\,[0.4709,0.7845]$ & 77/9/0 & $<10^{-4}$ \\
 & \texttt{cKG-summary} & $72$:\,$+0.043$ & $0.927$ & --- & --- & $+0.0553\,[-0.0889,0.1994]$ & 56/30/0 & $0.896$ \\
 & \texttt{MISO} & $72$:\,$+0.193$ & $0.007$ & --- & --- & $+0.1680\,[0.0615,0.2744]$ & 50/33/3 & $0.007$ \\
 & \texttt{RGPE} & $72$:\,$+0.032$ & $0.927$ & --- & --- & $+0.0275\,[-0.0523,0.1073]$ & 48/38/0 & $0.896$ \\
\cmidrule(lr){1-9}
\multirow{4}{*}{86 tasks / 72 tasks (Impl.)} & \texttt{SCBO} & $72$:\,$+1.279$ & $<10^{-4}$ & --- & --- & $+1.1030\,[0.9202,1.2858]$ & 77/7/2 & $<10^{-4}$ \\
 & \texttt{Latent NEI} & $72$:\,$+0.128$ & $0.039$ & --- & --- & $+0.0988\,[-0.0047,0.2022]$ & 41/42/3 & $0.061$ \\
 & \texttt{Bootstrap rank GP} & $72$:\,$+0.258$ & $0.0004$ & --- & --- & $+0.2128\,[0.1021,0.3235]$ & 53/30/3 & $0.0008$ \\
 & \texttt{Pooled GP} & $72$:\,$+0.178$ & $0.009$ & --- & --- & $+0.1386\,[0.0335,0.2436]$ & 61/23/2 & $0.021$ \\
\midrule
\multicolumn{9}{@{}l}{\textbf{Panel B: Cross-Dimension $\psi^{\mathrm{generic}}$ Benchmarks (\texttt{FACSIZE-Ext} \& \texttt{TandemQueueNv})}} \\
\midrule
\multirow{8}{*}{\texttt{FACSIZE-Ext} ($24$)} & \textbf{Cascade KG} & $2.7055 \pm 0.0216$ & 19.9\% & 386.5 & 47/48 & --- & --- & --- \\
 & \texttt{Single-slot KG} & $2.7793 \pm 0.0191$ & 4.0\% & 326.3 & 47/48 & $+0.0737\,[0.0227,0.1248]$ & 17/6/1 & $0.013$ \\
 & \texttt{Lite} & $2.7761 \pm 0.0220$ & 4.7\% & 342.3 & 48/48 & $+0.0706\,[0.0192,0.1220]$ & 17/6/1 & raw $0.009$ \\
 & \texttt{Marginal KG} & $2.7959 \pm 0.0071$ & 0.4\% & 285.8 & 46/48 & $+0.0904\,[0.0454,0.1354]$ & 19/4/1 & $0.001$ \\
 & \texttt{cKG-raw} & $2.8027 \pm 0.0051$ & -1.0\% & 507.2 & 7/48 & $+0.0972\,[0.0516,0.1427]$ & 19/5/0 & $0.0008$ \\
 & \texttt{cKG-summary} & $2.7980 \pm 0.0000$ & 0.0\% & 513.1 & 6/48 & $+0.0925\,[0.0479,0.1371]$ & 19/5/0 & raw $0.0003$ \\
 & \texttt{SCBO} & $2.8103 \pm 0.0076$ & -2.6\% & 492.7 & 16/48 & $+0.1048\,[0.0576,0.1519]$ & 20/4/0 & $0.0006$ \\
 & \texttt{CA-TS} & $\mathbf{2.6829} \pm 0.0240$ & 24.7\% & 383.6 & 46/48 & $-0.0226\,[-0.0792,0.0339]$ & 10/13/1 & $0.416$ \\
\cmidrule(lr){1-9}
\multirow{5}{*}{TandemQueueNv ($24$)} & \textbf{Cascade KG} & $\mathbf{3.1932} \pm 0.0757$ & Viol.\ 2.5\% & 385.1 & 37/48 & --- & --- & --- \\
 & \texttt{Marginal KG} & $3.2864 \pm 0.0689$ & Viol.\ 2.3\% & 382.9 & 35/48 & $+0.0932\,[-0.0267,0.2130]$ & 15/7/2 & $0.486$ \\
 & \texttt{Latent NEI} & $3.2743 \pm 0.0832$ & Viol.\ 2.0\% & 396.5 & 37/48 & $+0.0811\,[-0.0926,0.2549]$ & 15/8/1 & $0.806$ \\
 & \texttt{SCBO} & $3.2564 \pm 0.0390$ & Viol.\ 2.6\% & 504.6 & 3/48 & $+0.0632\,[-0.0522,0.1786]$ & 12/9/3 & $0.806$ \\
 & \texttt{CA-TS} & $3.2252 \pm 0.0801$ & Viol.\ 2.2\% & 416.4 & 35/48 & $+0.0320\,[-0.0496,0.1136]$ & 12/10/2 & $0.806$ \\
\bottomrule
\end{tabular}%
}
\end{table}

```


## FILE: `tables/table_plan_b_facsize_diagnostics.tex`
```latex
\begin{table}[!htbp]
\centering
\caption{\texttt{FACSIZE-Ext} acquisition attribution, warm-versus-cold backbone comparison, and search-stall telemetry across $24$ paired networks ($48$ streams; status-quo anchor $2.7980$, finite $400$-candidate reference \texttt{Ref-400} $=2.3324$; all arms share $136$ search calls and the identical three-slot terminal verifier while differing in realized verification calls). `Ref-400 Closure' is the anchor-to-\texttt{Ref-400} gap fraction closed ($25.3\%$ equals $4.20\%$ native reduction from anchor). Telemetry records mean status-quo queries per $60$ steps (`SQ/60'), step-$59$ modeled eligible evaluated count ($a_0\!\ge\!0.55$ before the final query), and small-score steps ($\le\!10^{-14}$) versus executed tiebreak fallbacks separately; wall times are descriptive recorded means. Panel~B reports task-paired native installation-cost contrasts ($n=24$, $\mathrm{df}=23$) with pointwise 95\% CIs, explicit `Comp./Arm/Tie' counts (tasks favoring the subtracted comparator vs.\ the leading arm), and raw two-sided $p$-values (plus four-arm Holm $p$ against warm Cascade KG where applicable).}\label{tab:facsize_diagnostics}
\scriptsize
\renewcommand{\arraystretch}{0.88}
\setlength{\tabcolsep}{2.4pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}lcccccccc@{}}
\toprule
\multicolumn{9}{@{}l}{\textbf{Panel A: Closed-Loop Performance and Search Telemetry (Shared Three-Slot Verifier, $24$ Networks / $48$ Streams)}} \\
\textbf{Procedure (Backbone)} & \textbf{$\mathcal{L}_{\mathrm{SQ}}$ (Mean $\pm$ SE)} & \textbf{Ref-400} & \textbf{Verif.} & \textbf{Cert.} & \textbf{SQ} & \textbf{Step-59} & \textbf{Small /} & \textbf{Wall} \\
 & \textbf{(native cost)} & \textbf{Closure} & \textbf{Calls} & \textbf{(/48)} & \textbf{(/60)} & \textbf{$a_0{\ge}.55$} & \textbf{Tiebr.} & \textbf{(s)} \\
\midrule
Marginal KG (warm, $\alpha\!=\!0.05$, archived) & $2.7959 \pm 0.0071$ & 0.4\% & 149.8 & 46/48 & --- & --- & --- & 7.5 \\
Tightened marginal KG (warm, $\alpha'\!=\!0.0149$) & $2.7931 \pm 0.0111$ & 1.1\% & 176.5 & 47/48 & 8.60 & 2.40 & 16.62 / 0.00 & 7.9 \\
Single-slot KG (warm, trace) & $2.7793 \pm 0.0191$ & 4.0\% & 190.3 & 47/48 & 12.81 & 3.79 & 12.33 / 0.00 & 9.6 \\
Cascade KG (warm, trace) & $2.7055 \pm 0.0216$ & 19.9\% & 250.5 & 47/48 & 2.23 & 7.96 & 10.90 / 10.90 & 29.1 \\
Single-slot KG (cold target-only) & $2.7553 \pm 0.0163$ & 9.2\% & 204.7 & 47/48 & 18.44 & 4.67 & 18.29 / 0.00 & 8.1 \\
\textbf{Cascade KG (cold target-only)} & $\mathbf{2.6804} \pm 0.0205$ & 25.3\% & 250.0 & 48/48 & 2.75 & 9.29 & 10.90 / 10.90 & 24.2 \\
CA-TS (cold target-only, archived) & $2.6829 \pm 0.0240$ & 24.7\% & 247.6 & 46/48 & --- & --- & --- & 7.1 \\
\midrule
\multicolumn{9}{@{}l}{\textbf{Panel B: Task-Paired Native-Cost Contrasts ($n=24$ Networks, $\mathrm{df}=23$; Positive Favors Subtracted Comparator)}} \\
\multicolumn{3}{@{}l}{\textbf{Paired Contrast (Arm $-$ Comparator)}} & \multicolumn{2}{c}{\textbf{Mean Diff [95\% CI]}} & \multicolumn{2}{c}{\textbf{Comp./Arm/Tie}} & \textbf{Raw $p$} & \textbf{Holm $p$} \\
\midrule
\multicolumn{3}{@{}l}{Tightened marginal ($\alpha'\!=\!0.0149$) $-$ Warm Cascade KG} & \multicolumn{2}{c}{$+0.0875\,[+0.0446,+0.1305]$} & \multicolumn{2}{c}{18/5/1} & $0.0003$ & $0.001$ \\
\multicolumn{3}{@{}l}{Nominal marginal ($\alpha\!=\!0.05$) $-$ Tightened marginal} & \multicolumn{2}{c}{$+0.0028\,[-0.0130,+0.0187]$} & \multicolumn{2}{c}{4/2/18} & $0.714$ & --- \\
\multicolumn{3}{@{}l}{Warm Single-slot KG $-$ Warm Cascade KG} & \multicolumn{2}{c}{$+0.0737\,[+0.0227,+0.1248]$} & \multicolumn{2}{c}{17/6/1} & $0.007$ & $0.020$ \\
\multicolumn{3}{@{}l}{Cold Single-slot KG $-$ Cold Cascade KG} & \multicolumn{2}{c}{$+0.0749\,[+0.0334,+0.1164]$} & \multicolumn{2}{c}{20/4/0} & $0.001$ & --- \\
\multicolumn{3}{@{}l}{Multi-slot interaction: Warm diff $-$ Cold diff} & \multicolumn{2}{c}{$-0.0012\,[-0.0632,+0.0608]$} & \multicolumn{2}{c}{10/14/0} & $0.969$ & --- \\
\multicolumn{3}{@{}l}{Warm Single-slot KG $-$ Cold Single-slot KG (bundled)} & \multicolumn{2}{c}{$+0.0240\,[-0.0272,+0.0751]$} & \multicolumn{2}{c}{14/8/2} & $0.342$ & --- \\
\multicolumn{3}{@{}l}{Warm Cascade KG $-$ Cold Cascade KG (bundled)} & \multicolumn{2}{c}{$+0.0252\,[-0.0165,+0.0668]$} & \multicolumn{2}{c}{15/9/0} & $0.224$ & --- \\
\multicolumn{3}{@{}l}{Cold Single-slot KG $-$ CA-TS} & \multicolumn{2}{c}{$+0.0724\,[+0.0183,+0.1264]$} & \multicolumn{2}{c}{17/7/0} & $0.011$ & --- \\
\multicolumn{3}{@{}l}{Cold Cascade KG $-$ CA-TS} & \multicolumn{2}{c}{$-0.0025\,[-0.0547,+0.0496]$} & \multicolumn{2}{c}{12/12/0} & $0.921$ & --- \\
\bottomrule
\end{tabular}%
}
\end{table}

```


## FILE: `references_v2.bib`
```latex
@article{ankenman2010stochastic,
  author  = {Ankenman, Bruce and Nelson, Barry L. and Staum, Jeremy},
  title   = {Stochastic Kriging for Simulation Metamodeling},
  journal = {Operations Research},
  volume  = {58},
  number  = {2},
  pages   = {371--382},
  year    = {2010}
}

@article{frazier2008knowledge,
  author  = {Frazier, Peter I. and Powell, Warren B. and Dayanik, Savas},
  title   = {A Knowledge-Gradient Policy for Sequential Information Collection},
  journal = {SIAM Journal on Control and Optimization},
  volume  = {47},
  number  = {5},
  pages   = {2410--2439},
  year    = {2008}
}

@article{frazier2009correlated,
  author  = {Frazier, Peter I. and Powell, Warren B. and Dayanik, Savas},
  title   = {The Knowledge-Gradient Policy for Correlated Normal Beliefs},
  journal = {INFORMS Journal on Computing},
  volume  = {21},
  number  = {4},
  pages   = {599--613},
  year    = {2009}
}

@article{scott2011correlated,
  author  = {Scott, Warren and Frazier, Peter and Powell, Warren},
  title   = {The Correlated Knowledge Gradient for Simulation Optimization of Continuous Parameters Using {G}aussian Process Regression},
  journal = {SIAM Journal on Optimization},
  volume  = {21},
  number  = {3},
  pages   = {996--1026},
  year    = {2011}
}

@article{ungredda2024bayesian,
  author  = {Ungredda, Juan and Branke, Juergen},
  title   = {Bayesian Optimisation for Constrained Problems},
  journal = {ACM Transactions on Modeling and Computer Simulation},
  volume  = {34},
  number  = {2},
  pages   = {9:1--9:26},
  year    = {2024}
}

@article{binois2018practical,
  author  = {Binois, Micka{\"e}l and Gramacy, Robert B. and Ludkovski, Mike},
  title   = {Practical Heteroscedastic {G}aussian Process Modeling for Large Simulation Experiments},
  journal = {Journal of Computational and Graphical Statistics},
  volume  = {27},
  number  = {4},
  pages   = {808--821},
  year    = {2018}
}

@article{boesel2003using,
  author  = {Boesel, Justin and Nelson, Barry L. and Kim, Seong-Hee},
  title   = {Using Ranking and Selection to ``Clean Up'' After Simulation Optimization},
  journal = {Operations Research},
  volume  = {51},
  number  = {5},
  pages   = {814--825},
  year    = {2003}
}

@article{halfin1981heavy,
  author  = {Halfin, Shlomo and Whitt, Ward},
  title   = {Heavy-Traffic Limits for Queues with Many Exponential Servers},
  journal = {Operations Research},
  volume  = {29},
  number  = {3},
  pages   = {567--588},
  year    = {1981}
}

@inproceedings{eriksson2019scalable,
  author    = {Eriksson, David and Pearce, Michael and Gardner, Jacob and Turner, Ryan D. and Poloczek, Matthias},
  title     = {Scalable Global Optimization via Local {B}ayesian Optimization},
  booktitle = {Advances in Neural Information Processing Systems},
  volume    = {32},
  pages     = {5497--5508},
  year      = {2019}
}

@inproceedings{eriksson2021scalable,
  author    = {Eriksson, David and Poloczek, Matthias},
  title     = {Scalable Constrained {B}ayesian Optimization},
  booktitle = {Proceedings of the 24th International Conference on Artificial Intelligence and Statistics},
  pages     = {730--738},
  year      = {2021}
}

@inproceedings{eriksson2021high,
  author    = {Eriksson, David and Jankowiak, Martin},
  title     = {High-Dimensional {B}ayesian Optimization with Sparse Axis-Aligned Subspaces},
  booktitle = {Proceedings of the 37th Conference on Uncertainty in Artificial Intelligence},
  pages     = {493--503},
  year      = {2021}
}

@article{letham2019constrained,
  author  = {Letham, Benjamin and Karrer, Brian and Ottoni, Guilherme and Bakshy, Eytan},
  title   = {Constrained {B}ayesian Optimization with Noisy Experiments},
  journal = {Bayesian Analysis},
  volume  = {14},
  number  = {2},
  pages   = {495--519},
  year    = {2019}
}

@inproceedings{feurer2018scalable,
  author    = {Feurer, Matthias and Letham, Benjamin and Bakshy, Eytan},
  title     = {Scalable Meta-Learning for {B}ayesian Optimization Using Ranking-Weighted {G}aussian Process Ensembles},
  booktitle = {ICML Workshop on Automatic Machine Learning},
  year      = {2018}
}

@article{wang2024pretrained,
  author  = {Wang, Zi and Dahl, George E. and Swersky, Kevin and Lee, Chansoo and Nado, Zachary and Gilmer, Justin and Snoek, Jasper and Ghahramani, Zoubin},
  title   = {Pre-trained {G}aussian Processes for {B}ayesian Optimization},
  journal = {Journal of Machine Learning Research},
  volume  = {25},
  number  = {212},
  pages   = {1--83},
  year    = {2024}
}

@article{clopper1934use,
  author  = {Clopper, Charles J. and Pearson, Egon S.},
  title   = {The Use of Confidence or Fiducial Limits Illustrated in the Case of the Binomial},
  journal = {Biometrika},
  volume  = {26},
  number  = {4},
  pages   = {404--413},
  year    = {1934}
}

@inproceedings{ault2021reinforcement,
  author    = {Ault, James and Sharon, Guni},
  title     = {Reinforcement Learning Benchmarks for Traffic Signal Control},
  booktitle = {Proceedings of the Neural Information Processing Systems Track on Datasets and Benchmarks},
  volume    = {1},
  year      = {2021}
}

@misc{opsd2020timeseries,
  author       = {{Open Power System Data}},
  title        = {Data Package Time Series (Version 2020-10-06)},
  howpublished = {\url{https://doi.org/10.25832/time_series/2020-10-06}},
  year         = {2020}
}

@article{stein1981estimation,
  author  = {Stein, Charles M.},
  title   = {Estimation of the Mean of a Multivariate Normal Distribution},
  journal = {The Annals of Statistics},
  volume  = {9},
  number  = {6},
  pages   = {1135--1151},
  year    = {1981}
}

@article{mallows1973some,
  author  = {Mallows, Colin L.},
  title   = {Some Comments on {$C_p$}},
  journal = {Technometrics},
  volume  = {15},
  number  = {4},
  pages   = {661--675},
  year    = {1973}
}

@article{hong2015chance,
  author  = {Hong, L. Jeff and Luo, Jun and Nelson, Barry L.},
  title   = {Chance Constrained Selection of the Best},
  journal = {INFORMS Journal on Computing},
  volume  = {27},
  number  = {2},
  pages   = {317--334},
  year    = {2015}
}

@article{andradottir2010fully,
  author  = {Andrad{\'o}ttir, Sigr{\'u}n and Kim, Seong-Hee},
  title   = {Fully Sequential Procedures for Comparing Constrained Systems via Simulation},
  journal = {Naval Research Logistics},
  volume  = {57},
  number  = {5},
  pages   = {403--421},
  year    = {2010}
}

@article{batur2010finding,
  author  = {Batur, Demet and Kim, Seong-Hee},
  title   = {Finding Feasible Systems in the Presence of Constraints on Multiple Performance Measures},
  journal = {ACM Transactions on Modeling and Computer Simulation},
  volume  = {20},
  number  = {3},
  pages   = {13:1--13:26},
  year    = {2010}
}

@article{healey2014selection,
  author  = {Healey, Christopher M. and Andrad{\'o}ttir, Sigr{\'u}n and Kim, Seong-Hee},
  title   = {Selection Procedures for Simulations with Multiple Constraints under Independent and Correlated Sampling},
  journal = {ACM Transactions on Modeling and Computer Simulation},
  volume  = {24},
  number  = {3},
  pages   = {14:1--14:25},
  year    = {2014}
}

@article{hunter2013optimal,
  author  = {Hunter, Susan R. and Pasupathy, Raghu},
  title   = {Optimal Sampling Laws for Stochastically Constrained Simulation Optimization on Finite Sets},
  journal = {INFORMS Journal on Computing},
  volume  = {25},
  number  = {3},
  pages   = {527--542},
  year    = {2013}
}

@inproceedings{szechtman2008feasibility,
  author    = {Szechtman, Roberto and Y{\"u}cesan, Enver},
  title     = {A New Perspective on Feasibility Determination},
  booktitle = {Proceedings of the 2008 Winter Simulation Conference},
  pages     = {273--280},
  year      = {2008}
}

@article{nelson2001simple,
  author  = {Nelson, Barry L. and Swann, Julie and Goldsman, David and Song, Wheyming},
  title   = {Simple Procedures for Selecting the Best Simulated System When the Number of Alternatives Is Large},
  journal = {Operations Research},
  volume  = {49},
  number  = {6},
  pages   = {950--963},
  year    = {2001}
}

@article{eckman2023diagnostic,
  author  = {Eckman, David J. and Henderson, Shane G. and Shashaani, Sara},
  title   = {Diagnostic Tools for Evaluating and Comparing Simulation-Optimization Algorithms},
  journal = {INFORMS Journal on Computing},
  volume  = {35},
  number  = {2},
  pages   = {350--367},
  year    = {2023}
}

@article{koenig1985procedure,
  author  = {Koenig, Lloyd W. and Law, Averill M.},
  title   = {A Procedure for Selecting a Subset of Size $m$ Containing the $l$ Best of $k$ Independent Normal Populations, with Applications to Simulation},
  journal = {Communications in Statistics---Simulation and Computation},
  volume  = {14},
  number  = {3},
  pages   = {719--734},
  year    = {1985}
}

@inproceedings{poloczek2017multi,
  author    = {Poloczek, Matthias and Wang, Jialei and Frazier, Peter I.},
  title     = {Multi-Information Source Optimization},
  booktitle = {Advances in Neural Information Processing Systems},
  volume    = {30},
  pages     = {4288--4298},
  year      = {2017}
}

@inproceedings{swersky2013multi,
  author    = {Swersky, Kevin and Snoek, Jasper and Adams, Ryan P.},
  title     = {Multi-Task {B}ayesian Optimization},
  booktitle = {Advances in Neural Information Processing Systems},
  volume    = {26},
  pages     = {2004--2012},
  year      = {2013}
}

@inproceedings{gelbart2014bayesian,
  author    = {Gelbart, Michael A. and Snoek, Jasper and Adams, Ryan P.},
  title     = {Bayesian Optimization with Unknown Constraints},
  booktitle = {Proceedings of the 30th Conference on Uncertainty in Artificial Intelligence},
  pages     = {250--259},
  year      = {2014}
}

@inproceedings{gardner2014bayesian,
  author    = {Gardner, Jacob R. and Kusner, Matt J. and Xu, Zhixiang Eddie and Weinberger, Kilian Q. and Cunningham, John P.},
  title     = {Bayesian Optimization with Inequality Constraints},
  booktitle = {Proceedings of the 31st International Conference on Machine Learning},
  pages     = {937--945},
  year      = {2014}
}

@inproceedings{james1961estimation,
  author    = {James, Willard and Stein, Charles},
  title     = {Estimation with Quadratic Loss},
  booktitle = {Proceedings of the Fourth Berkeley Symposium on Mathematical Statistics and Probability},
  volume    = {1},
  publisher = {University of California Press},
  pages     = {361--379},
  year      = {1961}
}

@article{baranchik1970family,
  author  = {Baranchik, Alvin J.},
  title   = {A Family of Minimax Estimators of the Mean of a Multivariate Normal Distribution},
  journal = {The Annals of Mathematical Statistics},
  volume  = {41},
  number  = {2},
  pages   = {642--645},
  year    = {1970}
}

@article{wald1945sequential,
  author  = {Wald, Abraham},
  title   = {Sequential Tests of Statistical Hypotheses},
  journal = {The Annals of Mathematical Statistics},
  volume  = {16},
  number  = {2},
  pages   = {117--186},
  year    = {1945}
}

@article{eckman2023simopt,
  author  = {Eckman, David J. and Henderson, Shane G. and Shashaani, Sara},
  title   = {{SimOpt}: A Testbed for Simulation-Optimization Experiments},
  journal = {INFORMS Journal on Computing},
  volume  = {35},
  number  = {2},
  pages   = {495--508},
  year    = {2023}
}

@article{russo2020simple,
  author  = {Russo, Daniel},
  title   = {Simple {B}ayesian Algorithms for Best-Arm Identification},
  journal = {Operations Research},
  volume  = {68},
  number  = {6},
  pages   = {1625--1647},
  year    = {2020}
}

@article{pearce2022bayesian,
  author  = {Pearce, Michael Arthur Leopold and Poloczek, Matthias and Branke, Juergen},
  title   = {Bayesian Optimization Allowing for Common Random Numbers},
  journal = {Operations Research},
  volume  = {70},
  number  = {6},
  pages   = {3457--3472},
  year    = {2022}
}

@article{ding2024sample,
  author  = {Ding, Liang and Zhang, Xiaowei},
  title   = {Sample and Computationally Efficient Stochastic Kriging in High Dimensions},
  journal = {Operations Research},
  volume  = {72},
  number  = {2},
  pages   = {660--683},
  year    = {2024}
}

@article{wang2025gaussian,
  author  = {Wang, Xiuxian and Hong, L. Jeff and Jiang, Zhibin and Shen, Haihui},
  title   = {Gaussian Process-Based Random Search for Continuous Optimization via Simulation},
  journal = {Operations Research},
  volume  = {73},
  number  = {1},
  pages   = {385--407},
  year    = {2025}
}

@article{fan2025first,
  author  = {Fan, Weiwei and Li, Xuewen and Luo, Jun and Tsai, Shing Chih},
  title   = {Technical Note---{F}irst-Stage Sampling in Ranking and Selection: Beyond Variance Estimation},
  journal = {Operations Research},
  volume  = {73},
  number  = {6},
  pages   = {3333--3344},
  year    = {2025}
}

@article{angelopoulos2025learn,
  author  = {Angelopoulos, Anastasios N. and Bates, Stephen and Cand{\`e}s, Emmanuel J. and Jordan, Michael I. and Lei, Lihua},
  title   = {Learn Then Test: Calibrating Predictive Algorithms to Achieve Risk Control},
  journal = {The Annals of Applied Statistics},
  volume  = {19},
  number  = {2},
  pages   = {1641--1662},
  year    = {2025}
}

@article{bagnoli2005log,
  author  = {Bagnoli, Mark and Bergstrom, Ted},
  title   = {Log-Concave Probability and Its Applications},
  journal = {Economic Theory},
  volume  = {26},
  number  = {2},
  pages   = {445--469},
  year    = {2005}
}

@book{petrov1975sums,
  author    = {Petrov, Valentin V.},
  title     = {Sums of Independent Random Variables},
  publisher = {Springer},
  address   = {Berlin},
  year      = {1975}
}

```
