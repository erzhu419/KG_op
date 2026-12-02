"""Publication labels for archived identifiers. Keys in ledgers never change."""
import re

NAMES = {
    "GP-FTA-ECKG":"Cascade KG", "GP-FTA-SingleSlotKG-CommonScreen":"Single (matched screen)",
    "GP-FTA-SingleSlotKG":"Single-slot KG", "GP-FTA-FeasibleKG":"Marginal KG",
    "GP-FTA-LOO-ECKG":"Target-LOO KG", "GP-FTA-Lite":"Lite",
    "GP-FTA-LatentNEI-3Slot":"Latent NEI", "PublicPsi-TargetGP-TS":"CA-TS",
    "PublicPsi-TS":"CA-TS", "UB24-Adap-RawGP-cKG-3Slot":"cKG-raw",
    "UB24-Adap-PsiGP-cKG-3Slot":"cKG-summary", "UB24-Adap-cKG":"cKG",
    "misoGP-GateKG-3Slot":"MISO", "misoGP-GateKG":"MISO", "RGPE-Adap2018-3Slot":"RGPE",
    "RGPE-Adap2018-on-Psi":"RGPE", "RGPE-Adap2018":"RGPE",
    "RGPE-on-Psi-3Slot":"Bootstrap rank GP", "RGPE-BootstrapRank-on-Psi":"Bootstrap rank GP",
    "TermOnly-AllowUnvisited":"T-Unvisited","TermOnly-UnthreshMaxU":"T-MaxU",
    "PooledSourceResGP-KG-3Slot":"Pooled GP", "PooledSourceResGP-on-Psi":"Pooled GP",
    "SingleSlotKG-CommonScreen":"Single (matched screen)", "Slot0KG-ComScr":"Matched screen",
    "GP-FTA-LongSearch-k0":"Long search", "GP-FTA-DirectMaxU":"Search-MaxU",
    "SingleSlotKG":"Single-slot KG", "FeasibleKG":"Marginal KG", "FeasKG":"Marginal KG",
    "SCBO-3Slot":"SCBO", "Online-FullSURE":"Online full", "Online-DiagSURE":"Online diagonal",
    "FullSURE":"Full prior", "DiagSURE":"Diagonal prior", "SURE":"Mallows",
    "All-86":"86 tasks", "DES-72":"72 tasks", "Anchor-SD":"status-quo SD", "EC-KG-SD":"cascade-cost SD",
    "Protocol A":"four-replication probes","Protocol B":"two-replication probes",
    "Proto A":"4 reps", "Proto B":"2 reps","REV8":"streaming study",
    "status-quo decision loss":"deployed cost", "Status-Quo Decision Loss":"Deployed Cost",
    "status-quo loss":"deployed cost", "empirical incumbent":"empirical guard",
    "Structural Inductives":"Structural Assumptions",
    r"K_{\mathrm{cont}}":r"n_{\rm screen}", r"\lambda_{\mathrm{pen}}":r"\rho_{\rm pen}",
    r"\hat{\lambda}^{\mathrm{SURE}}":r"\eta", r"\hat{\lambda}_g^{\mathrm{SURE}}":r"\eta_g",
    r"\hat{\lambda}_g":r"\eta_g",r"\frac{p}{M_{\mathrm{src}}+p}":r"\frac{d_\phi}{M_{\mathrm{src}}+d_\phi}",
    r"p-1=8":r"d_\phi-1=8", r"\omega_M=p/(M_{\mathrm{src}}+p)":r"\omega_M=d_\phi/(M_{\mathrm{src}}+d_\phi)",
    "Bellman + 2 guards":"Primary, comparison, backup",
    # Historical methods differ from the present cascade even when both use a gate.
    "GP-FTA-NoDebias": "Archive KG, unweighted", "GP-FTA-KG": "Archive KG",
    "GP-FTA-TS": "Archive TS", "PublicPsi": "CA-TS",
    "GP-FTA Cert.": "Archive KG cert.", "GP-FTA ($N": "Archive KG ($N",
    "HistoryFull-FeasibleKG": "Full, marginal KG", "HistoryFull-GateKG": "Full, single-slot KG",
    "HistoryDiag-GateKG": "Diagonal, single-slot KG", "TargetWeak-GateKG": "Weak, single-slot KG",
    "InitialRelease-GateKG": "Released, single-slot KG",
    "Unvisited+Slot0KG": "Unvisited search", "RestrictedMaxU": "Search-MaxU",
    "RGPE-on-Psi": "Summary RGPE", "SCBO-on-Psi": "Summary SCBO",
    "misoGP-on-Psi": "MISO", "WarmStart-PatternSearch": "Warm pattern search",
    "WarmStart-PS": "Warm pattern search", "Untempered-PriorResid": "Unshrunk residual prior",
    "Init-Frozen-Transfer": "Fixed initial fit", "Gaussian-Margin-KG": "Gaussian-margin KG",
    "ColdPsi-GP": "Target GP", "Online-SameBasisWeak": "Weak coefficients",
    "EB-LinearDict-on-Psi": "Empirical Bayes dictionary", "Fixed50-Ensemble-on-Psi": "Equal-weight ensemble",
    "Comp-NoDebias": "Uniform archive weights", "Comp-NoOrtho": "Unorthogonalized basis",
    "Comp-NoLowPass": "Unfiltered basis", "Comp-NoSparse": "Dense dictionary",
    "Psi-DropVol7D": "Seven-coordinate summary", "Psi-GenericPhysOnly": "Generic summary",
    "Psi-GenericForecastFull": "Generic mean and variance", "ForecastNoise-15": "Forecast noise 15",
    "FixedLoop-k1": "fixed blocks", "Streaming-Curtailed-k1": "sequential stopping",
    "PlugIn-cEI": "Plug-in cEI", "LatentNEI": "Latent NEI", "LOO-PLL": "Target-LOO KG",
    "ColdPsi": "Target", "BasisWeak": "Weak", "ColdMeta": "Cold prior", "FullWarm": "Warm prior",
    "Status-Quo Loss": "Deployed cost", "EC-KG": "Cascade KG", "ECKG": "Cascade KG",
    "family-anchor SD": "within-domain status-quo SD", "Status-Quo Anchor": "Status quo",
    r"\omega_M = p/(M_{\mathrm{src}}+p)": r"\omega_M=d_\phi/(M_{\mathrm{src}}+d_\phi)",

}
PATTERN = re.compile("|".join(re.escape(k) for k in sorted(NAMES,key=len,reverse=True)))


def public_labels(text):
    return PATTERN.sub(lambda m:NAMES[m.group()],text)
