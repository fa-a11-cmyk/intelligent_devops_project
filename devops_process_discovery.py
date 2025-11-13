"""
Dynamic Process Discovery with DevOps Phases & Timeline
- Lit le log XES généré par devops_log_collector.py
- Enrichit les événements avec phase DevOps + offset temporel
- Génère :
    * dfg.svg  (Directly-Follows Graph)
    * petri_net.svg
    * process_tree_devops.svg  (Process Tree avec phase + timestamp)
    * réécrit aussi process_tree.svg pour compatibilité
    * enhanced_event_log.csv
"""

import os
import pandas as pd
import pm4py
from config import CONFIG


# --- Définition des phases DevOps (fallback si phase absente dans le XES) ---
DEVOPS_PHASES = {
    "Plan": [
        "Define Website Content and Features",
        "Analyze E-learning Template Structure",
        "Project Setup and Environment Configuration",
        "Set Up ClickUp Workspace for Team Collaboration",
    ],
    "Code": [
        "Frontend Development (HTML, CSS, JS)",
        "Backend Development (Flask)",
        "AI Model Development",
        "Create Pricing Page",
        "Create Contact Page with Form",
        "Customize Home Page",
    ],
    "Build": [
        "Local Testing and Integration",
        "Prepare the Pricing backend with Flask",
        "Create Dockerfile for Containerization",
        "Set Up GitHub Actions for CI/CD",
    ],
    "Test": [
        "Test Website Responsiveness",
        "Fix Identified Bugs",
        "Quality Validation",
        "Performance Tests",
        "Integration Tests",
    ],
    "Deploy": [
        "Deployment and Finalization",
        "Configure Domain (www.smartovate.com)",
        "AWS Deployment: AWS Account of Caustaza",
        "AWS Deployment Backup: AWS Account of Caustaza Group",
        "Azure Deployment Backup: Smartovate Account",
        "Set Up AWS EKS Cluster",
        "Set Up Application Load Balancer",
        "Configure S3 Storage",
        "Set Up DNS Routing",
        "Set Up VPC and Networking",
        "Provision EKS Cluster",
        "Set Up Azure Virtual Network",
        "Deploy AKS Cluster",
        "Enable Docker Registry Integration",
    ],
    "Monitor": [
        "Set Up Observability (Monitoring & Logging)",
        "Enable Monitoring",
        "Monitoring Setup",
        "Bug Tracking",
        "Incident Reporting",
    ],
    "Optimize": [
        "Optimize Website Performance",
        "Monitor and Evaluate Project",
        "Final Team Review and Documentation",
        "Process Improvement",
        "Automation Refinement",
    ],
}


def infer_phase(activity_name: str) -> str:
    """Retourne la phase DevOps correspondant au nom d'activité (fallback)."""
    for phase, activities in DEVOPS_PHASES.items():
        for a in activities:
            if a.lower() in activity_name.lower():
                return phase
    return "Other"


def build_activity_stats(df: pd.DataFrame):
    """Construit un dictionnaire phase + timestamp par activité."""
    stats = {}
    for act, sub in df.groupby("concept:name"):
        first_ts = sub["timestamp"].min()
        mode_phase = sub["phase"].mode()
        phase = mode_phase.iloc[0] if not mode_phase.empty else "Other"
        stats[act] = {"phase": phase, "first_ts": first_ts}
    return stats


def decorate_tree(node, stats: dict):
    """Modifie récursivement les labels du process tree."""
    if node.operator is None and node.label:
        act = node.label
        if act in stats:
            info = stats[act]
            ts_str = info["first_ts"].strftime("%Y-%m-%d")
            phase = info["phase"]
            node.label = f"{act}\n[{phase} | {ts_str}]"

    for child in node.children:
        decorate_tree(child, stats)


def main():
    paths = CONFIG["paths"]

    # --- Résolution du chemin du log ---
    log_path = paths.get("event_log", paths.get("xes_file", "output/devops_event_log.xes"))
    out_dir = paths["output_path"]
    os.makedirs(out_dir, exist_ok=True)

    print("📘 Loading event log:", log_path)
    if not os.path.exists(log_path):
        raise FileNotFoundError(f"❌ Fichier XES introuvable : {log_path}")

    # --- Lecture du log ---
    log = pm4py.read_xes(log_path)

    # --- Conversion en DataFrame enrichi ---
    print("🧩 Converting to DataFrame...")
    df = pm4py.convert_to_dataframe(log)
    df["timestamp"] = pd.to_datetime(df["time:timestamp"])

    # ✅ Utiliser la colonne phase du XES si elle existe
    if "phase" in df.columns:
        df["phase"] = df["phase"].fillna(df["concept:name"].apply(infer_phase))
    else:
        df["phase"] = df["concept:name"].apply(infer_phase)

    df.sort_values(by="timestamp", inplace=True)

    print("⏱️ Adding temporal offset (minutes)...")
    df["time_offset_min"] = (df["timestamp"] - df["timestamp"].min()).dt.total_seconds() / 60.0

    # Sauvegarde CSV enrichi
    enhanced_path = os.path.join(out_dir, "enhanced_event_log.csv")
    df.to_csv(enhanced_path, index=False)
    print("✅ enhanced_event_log.csv écrit ->", enhanced_path)

    # --- Statistiques pour le Process Tree ---
    activity_stats = build_activity_stats(df)

    # --- Découverte du modèle ---
    print("🧠 Discovering DFG / Petri Net / Process Tree...")
    dfg, start_acts, end_acts = pm4py.discover_dfg(log)
    net, im, fm = pm4py.discover_petri_net_inductive(log)
    tree = pm4py.discover_process_tree_inductive(log)

    # --- Décoration du Process Tree ---
    print("🎨 Decorating process tree with DevOps phase + timestamp...")
    decorate_tree(tree, activity_stats)

    # --- Visualisations ---
    from pm4py.visualization.dfg import visualizer as dfg_visualizer
    from pm4py.visualization.petri_net import visualizer as pn_visualizer
    from pm4py.visualization.process_tree import visualizer as pt_visualizer

    # ✅ Correction DFG
    print("💾 Export DFG -> dfg.svg")
    dfg_params = {
        "format": "svg",
        "start_activities": start_acts,
        "end_activities": end_acts,
    }
    dfg_gviz = dfg_visualizer.apply(
        dfg,
        log=log,  # On passe le vrai event log ici
        variant=dfg_visualizer.Variants.FREQUENCY,
        parameters=dfg_params,
    )
    dfg_visualizer.save(dfg_gviz, os.path.join(out_dir, "dfg.svg"))

    # Petri Net
    print("💾 Export Petri Net -> petri_net.svg")
    pn_gviz = pn_visualizer.apply(net, im, fm)
    pn_visualizer.save(pn_gviz, os.path.join(out_dir, "petri_net.svg"))

    # Process Tree enrichi
    print("💾 Export Process Tree -> process_tree_devops.svg & process_tree.svg")
    tree_gviz = pt_visualizer.apply(tree, parameters={"format": "svg"})
    pt_visualizer.save(tree_gviz, os.path.join(out_dir, "process_tree_devops.svg"))
    pt_visualizer.save(tree_gviz, os.path.join(out_dir, "process_tree.svg"))

    print("✅ Enhanced process graphs generated.")
    print(f"📂 Output saved in: {out_dir}")


if __name__ == "__main__":
    main()
