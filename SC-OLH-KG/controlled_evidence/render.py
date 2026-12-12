"""Write the tabular sections of the supplementary note from released counts."""
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parent
FULL = "ColdInit-MetaPrior-SURE-ECKG"
META = [FULL, "Unary36", "NoWhitening", "NoPruning", "NoLowpass",
        "ColdInit-SourceBasisWeak-ECKG", "ColdPsi-TargetGP-ECKG"]
NAMES = ["Full prior", "Unary36", "NoWhitening", "NoPruning", "NoLowpass",
         "Weak coefficients", "Target GP"]
DOMAINS = ["Inventory_CrossHorizon", "Queueing_CrossHorizon", "Traffic_Ingolstadt", "OPSD_EuroGrid"]
FAC = ["SingleSlotKG", "SingleSharedFallback", "CascadeKG"]


def fmt(x):
    return f"{x:,}" if type(x) is int else x


def row(*values):
    return " & ".join(map(fmt, values)) + r" \\"


def render(s, pv, block):
    tables = {}

    def add(name, *values):
        tables.setdefault(name, []).append(row(*values))

    for name, arm in zip(NAMES, META, strict=True):
        t = s["arms"][arm]
        add("structure", name, *(s["domains"][d][arm]["certified"] for d in DOMAINS),
            t["certified"], t["abstained"], t["verification"])
    pairs = {(v["left"], v["right"]): v for v in pv}

    def contrast(table, name, left, right):
        r = pairs[left, right]
        n2, n1, zero, p1, p2 = r["task_net"]
        add(table, name, r["both"], r["left_only"], r["right_only"], r["neither"],
            p1+p2, zero, n1+n2)

    for arm in META[1:5]:
        contrast("paired", arm, arm, FULL)
    for mode, suffix in (("Warm", "Trace"), ("Cold", "ColdTarget")):
        names = [a+"-"+suffix for a in FAC]
        for arm, label in zip(names, ("S0", "S1", "C"), strict=True):
            r = s["arms"][arm]
            trace = r["steps"]
            add("fac", mode, label, trace["small_score"], trace["fallback"],
                trace["changed_policy"] if trace["changed_policy"] is not None else "---",
                r["certified"], r["abstained"], r["verification"])
        contrast("switch", mode+" S0 / S1", names[0], names[1])
        contrast("switch", mode+" S1 / C", names[1], names[2])
    for label, key in [("Structure", "structure"), ("Facilities", "facsize"), ("Total", None)]:
        g = s["groups"][key] if key else s["totals"]
        r = g["new"]
        add("fees", label, r["streams"], g["historical"]["streams"], r["search"], r["verification"],
            r["online"], r["certified"], r["abstained"])
    for title, key, source in (("Traffic", "Traffic_Ingolstadt", "Core panels"),
                               ("Grid", "OPSD_EuroGrid", "Revision 10"),
                               ("Facilities", "FACSIZE-Ext", "Revisions 10 and 13")):
        keys = [x for x in block["support"] if x["domain"] == key]
        add("held", title, source, len(keys), sum(x["split"]=="audit" for x in keys),
            sum(x["split"]=="verification" for x in keys), sum(x["audit_contains_vector"] for x in keys))
    return "".join("\\newcommand{\\tab"+name+"}{%\n" + "\n".join(lines) + "%\n}\n"
                   for name, lines in tables.items())


if __name__ == "__main__":
    s, pairs, block = (json.loads((ROOT / name).read_bytes())
                       for name in ("summary.json", "paired.json", "provenance.json"))
    sys.stdout.write(render(s, pairs, block))
