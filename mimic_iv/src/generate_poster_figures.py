import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================
# FIGURE 1: INTERNAL SYNERGY (Zone 2)
# ==========================================
def plot_internal_synergy():
    plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial']})
    fig, ax = plt.subplots(figsize=(10, 7), dpi=300)
    sns.set_style("white")

    # Data from Block 2a & 2b
    models = ['Tabular-Only\n(16 Features)', 'ECG-Only\n(Foundation Model)', 'Late Fusion\n(ECG + Tabular)']
    mimic_auroc = [0.703, 0.790, 0.808]
    heedb_auroc = [0.769, 0.840, 0.872]

    x = np.arange(len(models))
    width = 0.35

    bars1 = ax.bar(x - width/2, mimic_auroc, width, label='MIMIC-IV Backbone', color='#5B9BD5', edgecolor='black')
    bars2 = ax.bar(x + width/2, heedb_auroc, width, label='HEEDB Backbone', color='#ED7D31', edgecolor='black')

    ax.set_ylim(0.5, 0.95)
    ax.axhline(0.5, color='red', linestyle='--', linewidth=2)
    ax.set_ylabel('Internal Test AUROC', fontsize=16, fontweight='bold')
    ax.set_title('Multimodal Synergy Surpasses Standalone Modalities', fontsize=18, fontweight='bold', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=14, fontweight='bold')
    ax.legend(fontsize=14, loc='upper left')

    # Value annotations
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.annotate(f'{height:.3f}', xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 5), textcoords="offset points", ha='center', va='bottom', fontsize=14, fontweight='bold')

    sns.despine()
    plt.tight_layout()
    plt.savefig('Fig1_Internal_Synergy.png', dpi=300)
    # Vector copy for the poster: text stays editable and lines stay sharp at any
    # print size, unlike a 300-dpi raster that softens once scaled up.
    plt.savefig('Fig1_Internal_Synergy.svg')
    print("Saved Fig1_Internal_Synergy.png + .svg")

# ==========================================
# FIGURE 2: EXTERNAL GENERALIZATION (Zone 3)
# ==========================================
def plot_external_generalization():
    plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial']})
    fig, ax = plt.subplots(figsize=(12, 7), dpi=300)
    sns.set_style("white")

    # Data from Block 3 & 7 (MIMIC-trained model deployed zero-shot)
    # Using Heidelberg ECG-level (0.698/0.724)
    cohorts = ['Internal Test\n(MIMIC-IV)', 'Emory\n(n=651k)', 'Heidelberg\n(n=12k)', 'DZHK\n(n=995)']
    ecg_only = [0.790, 0.775, 0.698, 0.709]
    fusion = [0.808, 0.793, 0.724, 0.683] # Note: Fusion drops on DZHK as per your notes

    x = np.arange(len(cohorts))
    width = 0.35

    bars1 = ax.bar(x - width/2, ecg_only, width, label='ECG-Only', color='#70AD47', edgecolor='black')
    bars2 = ax.bar(x + width/2, fusion, width, label='Fusion (ECG + Tabular)', color='#4472C4', edgecolor='black')

    ax.set_ylim(0.5, 0.85)
    ax.axhline(0.5, color='red', linestyle='--', linewidth=2)
    ax.set_ylabel('AUROC', fontsize=16, fontweight='bold')
    ax.set_title('Zero-Shot Generalization (MIMIC-Trained Backbone)', fontsize=18, fontweight='bold', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(cohorts, fontsize=14, fontweight='bold')
    ax.legend(fontsize=14)

    # Value annotations
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.annotate(f'{height:.3f}', xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 5), textcoords="offset points", ha='center', va='bottom', fontsize=14, fontweight='bold')

    # Add asterisk note for DZHK fusion drop.
    # The arrow and the callout box are drawn separately so the box can be
    # nudged right without disturbing the arrow. The arrow geometry is
    # unchanged: tail at (3.17, 0.56), head up against the DZHK Fusion bar.
    ax.annotate('', xy=(3.17, 0.683), xytext=(3.17, 0.56),
                arrowprops=dict(facecolor='red', shrink=0.05, width=1, headwidth=6))
    # Box is right-aligned at x=3.40 (wrapped over two lines) so its right
    # edge lands near 3.42 against an xlim upper of ~3.54 — never protrudes.
    ax.text(3.40, 0.56, '* Tabular covariate shift\ndegrades fusion performance',
            ha='right', va='center', fontsize=12, style='italic', color='red',
            zorder=6,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="black", lw=1))

    sns.despine()
    plt.tight_layout()
    plt.savefig('Fig2_External_Generalization.png', dpi=300)
    plt.savefig('Fig2_External_Generalization.svg')
    print("Saved Fig2_External_Generalization.png + .svg")

if __name__ == "__main__":
    plot_internal_synergy()
    plot_external_generalization()