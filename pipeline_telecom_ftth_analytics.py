"""OptiFiber Analytics: Pipeline de Qualidade Óptica FTTH, Churn e ROI de Rede.

Autor: Wendell Barbosa Costa
Segmento: Telecomunicações, Conectividade FTTH (GPON/XGS-PON) & 5G FWA
Padrão de Código: PEP 8, Type Hints estritos e Docstrings Google Style.

Regras de Negócio Aplicadas:
    1. Saúde Óptica do Enlace (Potência RX ONT):
       - Nominal (>= -23.0 dBm)
       - Degradado (-23.1 a -27.0 dBm)
       - Crítico (< -27.0 dBm)
    2. Ocupação de Portas CTO (Caixa de Terminação Óptica):
       - Alta Densidade (>= 75.0%)
       - Maturação (45.0% - 74.9%)
       - Ociosa (< 45.0%)
    3. Custo de Truck Roll de Campo = Visitas Técnicas * R$ 240,00 * 12 meses.
    4. Perda de Receita por Churn = Assinantes * (Churn Mensal % / 100) * 12 meses * ARPU.
    5. Business Case de Transformação FTTH: Saneamento Óptico + Triagem OLT + Expansão Wi-Fi 6 Mesh.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import sys
from typing import Dict, List, Tuple
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import seaborn as sns

# Configuração de encoding UTF-8 no stdout para compatibilidade com consoles Windows
if sys.platform == "win32" and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

warnings.filterwarnings("ignore")

# Configuração estética global para gráficos corporativos
sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams["figure.dpi"] = 300
plt.rcParams["axes.titlesize"] = 13
plt.rcParams["axes.labelsize"] = 11


@dataclass(frozen=True)
class TelecomConfig:
    """Parâmetros corporativos, regulatórios e benchmarks do setor de Telecom."""

    total_clusters: int = 500
    random_seed: int = 42
    cost_per_truck_roll_rs: float = 240.0
    benchmark_churn_ftth_pct: float = 1.60
    rx_critico_dbm: float = -27.0
    rx_degradado_dbm: float = -23.0
    limiar_ociosidade_cto_pct: float = 45.0
    limiar_alta_densidade_cto_pct: float = 75.0
    output_dir: str = "relatorios_telecom_ftth"


# Constantes para compatibilidade com scripts existentes
RANDOM_SEED: int = 42
TOTAL_CLUSTERS: int = 500
COST_PER_TRUCK_ROLL_RS: float = 240.0
BENCHMARK_CHURN_FTTH_PCT: float = 1.60
RX_CRITICO_DBM: float = -27.0
RX_DEGRADADO_DBM: float = -23.0
OUTPUT_DIR: str = "relatorios_telecom_ftth"


def classify_optical_health(rx_dbm: float) -> str:
    """Classifica saúde óptica do enlace FTTH de forma escalar."""
    if rx_dbm < RX_CRITICO_DBM:
        return "Crítico (< -27.0 dBm)"
    if rx_dbm < RX_DEGRADADO_DBM:
        return "Degradado (-23.1 a -27.0 dBm)"
    return "Nominal (>= -23.0 dBm)"


def classify_cto_occupancy(ocupacao_pct: float) -> str:
    """Categoriza a ocupação de portas da CTO de forma escalar."""
    if ocupacao_pct >= 75.0:
        return "Alta Densidade (>= 75%)"
    if ocupacao_pct >= 45.0:
        return "Maturação (45% - 74.9%)"
    return "Ociosa (< 45%)"


def classify_optical_health_vectorized(s_rx: pd.Series) -> pd.Series:
    """Classificação vetorizada de atenuação óptica RX de alta performance via np.select."""
    condicoes = [
        s_rx < RX_CRITICO_DBM,
        s_rx < RX_DEGRADADO_DBM,
    ]
    escolhas = [
        "Crítico (< -27.0 dBm)",
        "Degradado (-23.1 a -27.0 dBm)",
    ]
    return pd.Series(
        np.select(condicoes, escolhas, default="Nominal (>= -23.0 dBm)"),
        index=s_rx.index,
    )


def classify_cto_occupancy_vectorized(s_ocupacao: pd.Series) -> pd.Series:
    """Classificação vetorizada de ocupação de portas CTO via np.select."""
    condicoes = [
        s_ocupacao >= 75.0,
        s_ocupacao >= 45.0,
    ]
    escolhas = [
        "Alta Densidade (>= 75%)",
        "Maturação (45% - 74.9%)",
    ]
    return pd.Series(
        np.select(condicoes, escolhas, default="Ociosa (< 45%)"),
        index=s_ocupacao.index,
    )


def generate_telecom_dataset(
    n_clusters: int = TOTAL_CLUSTERS,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Gera base analítica 100% vetorizada de clusters FTTH em 5 regionais."""
    rng = np.random.default_rng(seed)

    reg_names = [
        "Grande São Paulo (SP)",
        "Rio & Baixada (RJ)",
        "Minas Gerais (MG)",
        "Sul Integrado (PR/SC)",
        "Nordeste Litoral (BA/PE)",
    ]
    reg_probs = [0.28, 0.20, 0.18, 0.18, 0.16]

    cluster_ids = np.array([f"CTO-{3001 + idx}" for idx in range(n_clusters)])
    regionais_arr = rng.choice(reg_names, size=n_clusters, p=reg_probs)

    base_ocioso = np.select(
        [
            regionais_arr == reg_names[0],
            regionais_arr == reg_names[1],
            regionais_arr == reg_names[2],
            regionais_arr == reg_names[3],
        ],
        [0.14, 0.18, 0.24, 0.21],
        default=0.34,
    )
    arpu_bias = np.select(
        [
            regionais_arr == reg_names[0],
            regionais_arr == reg_names[1],
            regionais_arr == reg_names[2],
            regionais_arr == reg_names[3],
        ],
        [18.0, 10.0, 4.0, 8.0],
        default=-6.0,
    )

    techs = rng.choice(
        ["FTTH XGS-PON", "FTTH GPON", "FWA 5G"],
        size=n_clusters,
        p=[0.26, 0.62, 0.12],
    )
    is_xgs = techs == "FTTH XGS-PON"
    is_fwa = techs == "FWA 5G"

    wifi6 = rng.random(n_clusters) < np.where(is_xgs, 0.78, 0.24)

    r_plano = rng.random(n_clusters)
    plano = np.select(
        [wifi6 & (r_plano < 0.72), rng.random(n_clusters) < 0.56],
        ["Fibra 1 Gbps + Wi-Fi 6", "Fibra 600 Mbps"],
        default="Fibra 300 Mbps",
    )
    arpu_base = np.select(
        [plano == "Fibra 1 Gbps + Wi-Fi 6", plano == "Fibra 600 Mbps"],
        [144.9, 114.9],
        default=92.9,
    )

    portas = np.where(is_fwa, 128, rng.choice([192, 256], size=n_clusters))
    ocupacao_pct = np.round(
        np.where(
            rng.random(n_clusters) < base_ocioso,
            rng.uniform(22.0, 44.0, size=n_clusters),
            rng.uniform(46.0, 90.0, size=n_clusters),
        ),
        1,
    )
    assinantes = np.maximum(18, np.round((ocupacao_pct / 100.0) * portas).astype(int))

    p_opt = rng.random(n_clusters)
    rx_non_xgs = np.select(
        [p_opt < 0.23, p_opt < 0.54],
        [
            -27.2 - rng.uniform(0.0, 3.1, size=n_clusters),
            -23.3 - rng.uniform(0.0, 3.6, size=n_clusters),
        ],
        default=-19.2 - rng.uniform(0.0, 3.6, size=n_clusters),
    )
    rx_dbm = np.round(
        np.where(is_xgs, -18.5 - rng.uniform(0.0, 5.2, size=n_clusters), rx_non_xgs),
        2,
    )

    arpu_rs = np.round(
        np.maximum(79.9, arpu_base + arpu_bias + rng.uniform(-7.0, 7.0, size=n_clusters)),
        2,
    )

    is_rx_crit = rx_dbm < RX_CRITICO_DBM
    is_rx_deg = rx_dbm < RX_DEGRADADO_DBM

    fator_optico = np.select([is_rx_crit, is_rx_deg], [2.85, 1.65], default=0.72)
    fator_wifi = np.where(wifi6, 0.65, 1.25)
    chamados_mes = np.maximum(
        4,
        np.round(
            assinantes * 0.08 * fator_optico * fator_wifi
            + rng.uniform(0.0, 8.0, size=n_clusters)
        ).astype(int),
    )
    prop_visita = np.where(is_rx_crit, 0.44, 0.28)
    truck_rolls_mes = np.maximum(1, np.round(chamados_mes * prop_visita).astype(int))
    custo_truck_anual = np.round(truck_rolls_mes * 12 * COST_PER_TRUCK_ROLL_RS, 2)

    churn_base = np.select(
        [is_rx_crit, is_rx_deg],
        [
            rng.uniform(4.15, 5.60, size=n_clusters),
            rng.uniform(2.35, 3.20, size=n_clusters),
        ],
        default=rng.uniform(1.02, 1.60, size=n_clusters),
    )
    churn_base = np.where(wifi6, churn_base * 0.74, churn_base) + np.where(
        ocupacao_pct < 45.0, 0.25, 0.0
    )
    churn_pct = np.round(np.clip(churn_base, 0.75, 6.8), 2)
    perda_churn_anual = np.round(
        assinantes * (churn_pct / 100.0) * 12.0 * arpu_rs, 2
    )

    nps_base = np.select(
        [is_rx_crit, is_rx_deg],
        [
            rng.uniform(22.0, 38.0, size=n_clusters),
            rng.uniform(46.0, 60.0, size=n_clusters),
        ],
        default=rng.uniform(68.0, 86.0, size=n_clusters),
    )
    nps_rede = np.clip(
        np.round(nps_base + np.where(wifi6, 7.0, 0.0)).astype(int), 10, 92
    )

    df = pd.DataFrame(
        {
            "cluster_id": cluster_ids,
            "regional_uf": regionais_arr,
            "tecnologia_acesso": techs,
            "plano_predominante": plano,
            "assinantes_ativos": assinantes,
            "portas_cto_instaladas": portas,
            "ocupacao_cto_pct": ocupacao_pct,
            "potencia_rx_media_dbm": rx_dbm,
            "possui_wifi6_mesh": wifi6.astype(int),
            "chamados_suporte_mes": chamados_mes,
            "truck_rolls_mes": truck_rolls_mes,
            "custo_truck_roll_anual_rs": custo_truck_anual,
            "arpu_mensal_rs": arpu_rs,
            "churn_mensal_pct": churn_pct,
            "receita_perdida_churn_anual_rs": perda_churn_anual,
            "nps_rede": nps_rede,
        }
    )
    # Classificações vetorizadas de alta performance via np.select
    df["saude_optica"] = classify_optical_health_vectorized(
        df["potencia_rx_media_dbm"]
    )
    df["faixa_ocupacao_cto"] = classify_cto_occupancy_vectorized(
        df["ocupacao_cto_pct"]
    )
    df["perda_total_anual_rs"] = (
        df["custo_truck_roll_anual_rs"]
        + df["receita_perdida_churn_anual_rs"]
    ).round(2)
    return df


def compute_executive_kpis(df: pd.DataFrame) -> Dict[str, float]:
    """Calcula os KPIs executivos consolidados da operação FTTH."""
    return {
        "total_clusters": float(len(df)),
        "total_assinantes": float(df["assinantes_ativos"].sum()),
        "arpu_medio_rs": round(float(df["arpu_mensal_rs"].mean()), 2),
        "churn_medio_pct": round(float(df["churn_mensal_pct"].mean()), 2),
        "ocupacao_cto_pct": round(float(df["ocupacao_cto_pct"].mean()), 1),
        "rx_medio_dbm": round(float(df["potencia_rx_media_dbm"].mean()), 2),
        "nps_medio": round(float(df["nps_rede"].mean()), 1),
        "custo_truck_roll_anual_rs": round(
            float(df["custo_truck_roll_anual_rs"].sum()), 2
        ),
        "perda_churn_anual_rs": round(
            float(df["receita_perdida_churn_anual_rs"].sum()), 2
        ),
        "perda_total_anual_rs": round(
            float(
                df["custo_truck_roll_anual_rs"].sum()
                + df["receita_perdida_churn_anual_rs"].sum()
            ),
            2,
        ),
        "adocao_wifi6_pct": round(
            float(df["possui_wifi6_mesh"].mean() * 100.0), 1
        ),
    }


def answer_business_questions(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, float]]:
    """Responde às 3 perguntas críticas de negócio para a diretoria Telecom."""
    # Q1: Saúde Óptica vs Churn, Truck Roll e Perdas
    perda_total_global = df["perda_total_anual_rs"].sum()
    q1_optica = (
        df.groupby("saude_optica", as_index=False)
        .agg(
            clusters=("cluster_id", "count"),
            churn_medio_pct=("churn_mensal_pct", "mean"),
            truck_rolls_mes=("truck_rolls_mes", "sum"),
            nps_medio=("nps_rede", "mean"),
            perda_total_rs=("perda_total_anual_rs", "sum"),
        )
        .sort_values("churn_medio_pct", ascending=False)
    )
    q1_optica["share_perda_pct"] = (
        (q1_optica["perda_total_rs"] / perda_total_global) * 100.0
    ).round(2)
    q1_optica["churn_medio_pct"] = q1_optica["churn_medio_pct"].round(2)
    q1_optica["nps_medio"] = q1_optica["nps_medio"].round(1)
    q1_optica["perda_total_rs"] = q1_optica["perda_total_rs"].round(2)

    # Q2: Ociosidade de Portas CTO por Regional
    total_portas_livres = (
        df["portas_cto_instaladas"].sum() - df["assinantes_ativos"].sum()
    )
    q2_cto = (
        df.groupby("regional_uf", as_index=False)
        .agg(
            clusters=("cluster_id", "count"),
            ocupacao_media_pct=("ocupacao_cto_pct", "mean"),
            portas_totais=("portas_cto_instaladas", "sum"),
            assinantes=("assinantes_ativos", "sum"),
            arpu_medio_rs=("arpu_mensal_rs", "mean"),
        )
        .sort_values("ocupacao_media_pct", ascending=True)
    )
    q2_cto["portas_livres"] = q2_cto["portas_totais"] - q2_cto["assinantes"]
    q2_cto["share_portas_livres_pct"] = (
        (q2_cto["portas_livres"] / total_portas_livres) * 100.0
    ).round(2)
    q2_cto["ocupacao_media_pct"] = q2_cto["ocupacao_media_pct"].round(1)
    q2_cto["arpu_medio_rs"] = q2_cto["arpu_medio_rs"].round(2)

    # Q3: Business Case & ROI do Programa de Modernização FTTH
    elegiveis_optica = df[df["potencia_rx_media_dbm"] < RX_DEGRADADO_DBM]
    elegiveis_wifi6 = df[df["possui_wifi6_mesh"] == 0]

    capex_saneamento = len(elegiveis_optica) * 4800.0
    capex_triagem_olt = len(df) * 1650.0
    capex_wifi6 = len(elegiveis_wifi6) * 6200.0
    investimento_total = float(capex_saneamento + capex_triagem_olt + capex_wifi6)

    economia_truck = float(
        elegiveis_optica["custo_truck_roll_anual_rs"].sum() * 0.34
        + df["custo_truck_roll_anual_rs"].sum() * 0.25
    )
    preservacao_churn = float(
        elegiveis_optica["receita_perdida_churn_anual_rs"].sum() * 0.46
        + df["receita_perdida_churn_anual_rs"].sum() * 0.16
    )
    uplift_arpu = float(
        elegiveis_wifi6["assinantes_ativos"].sum() * 0.42 * 14.5 * 12.0
    )

    beneficio_total = float(economia_truck + preservacao_churn + uplift_arpu)
    payback_meses = float((investimento_total / max(1.0, beneficio_total)) * 12.0)
    payback_dias = float(payback_meses * 30.0)
    roi_12m = float(beneficio_total / max(1.0, investimento_total))

    q3_roi = {
        "investimento_total_rs": round(investimento_total, 2),
        "beneficio_anual_rs": round(beneficio_total, 2),
        "economia_truck_roll_rs": round(economia_truck, 2),
        "receita_preservada_churn_rs": round(preservacao_churn, 2),
        "uplift_arpu_wifi6_rs": round(uplift_arpu, 2),
        "payback_meses": round(payback_meses, 2),
        "payback_dias": round(payback_dias, 1),
        "roi_multiplicador": round(roi_12m, 2),
    }

    return q1_optica, q2_cto, q3_roi


def export_visual_artifacts(df: pd.DataFrame, output_dir: str = OUTPUT_DIR) -> None:
    """Gera gráficos Seaborn em 300 DPI e painel interativo Plotly HTML."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", palette="viridis")

    # 1. Boxplot: Saúde Óptica vs Churn Mensal
    plt.figure(figsize=(10, 6))
    sns.boxplot(
        data=df,
        x="saude_optica",
        y="churn_mensal_pct",
        hue="possui_wifi6_mesh",
        palette="Set2",
    )
    plt.axhline(
        BENCHMARK_CHURN_FTTH_PCT,
        color="crimson",
        linestyle="--",
        label=f"Meta Churn FTTH ({BENCHMARK_CHURN_FTTH_PCT:.2f}%)",
    )
    plt.title(
        "OptiFiber: Impacto da Atenuação Óptica (RX dBm) e Wi-Fi 6 no Churn",
        fontsize=13,
        fontweight="bold",
    )
    plt.xlabel("Faixa de Saúde Óptica (OLT -> ONT)")
    plt.ylabel("Churn Mensal (%)")
    plt.legend(title="Wi-Fi 6 Mesh (0=Não, 1=Sim)")
    plt.tight_layout()
    plt.savefig(out_path / "01_churn_vs_saude_optica.png", dpi=300)
    plt.close()

    # 2. Barplot: Ocupação CTO por Regional
    plt.figure(figsize=(10, 6))
    sns.barplot(
        data=df,
        x="ocupacao_cto_pct",
        y="regional_uf",
        estimator="mean",
        errorbar=None,
        color="#7c3aed",
    )
    plt.axvline(
        45.0,
        color="darkorange",
        linestyle="--",
        label="Limite Ociosidade (45%)",
    )
    plt.title(
        "Taxa Média de Ocupação de Portas CTO por Regional",
        fontsize=13,
        fontweight="bold",
    )
    plt.xlabel("Ocupação de Portas CTO (%)")
    plt.ylabel("Regional")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path / "02_ocupacao_cto_por_regional.png", dpi=300)
    plt.close()

    # 3. Painel Interativo Plotly
    fig = px.scatter(
        df,
        x="potencia_rx_media_dbm",
        y="churn_mensal_pct",
        size="assinantes_ativos",
        color="regional_uf",
        hover_data=["cluster_id", "ocupacao_cto_pct", "arpu_mensal_rs"],
        title="OptiFiber — Mapa Interativo de Atenuação Óptica vs. Churn",
        labels={
            "potencia_rx_media_dbm": "Potência RX Média (dBm)",
            "churn_mensal_pct": "Churn Mensal (%)",
            "regional_uf": "Regional",
        },
        template="plotly_dark",
    )
    fig.write_html(str(out_path / "painel_ftth_interativo.html"))


def main() -> None:
    """Executa o fluxo completo do pipeline analítico OptiFiber."""
    print("=" * 80)
    print("📡 OPTIFIBER ANALYTICS: TELECOM FTTH, CHURN ÓPTICO & ROI CAPEX")
    print("=" * 80)

    df = generate_telecom_dataset()
    kpis = compute_executive_kpis(df)
    q1, q2, q3 = answer_business_questions(df)

    print(
        f"Base: {int(kpis['total_clusters'])} clusters | "
        f"{int(kpis['total_assinantes']):,} assinantes | "
        f"ARPU: R$ {kpis['arpu_medio_rs']:.2f} | "
        f"Churn: {kpis['churn_medio_pct']:.2f}% | "
        f"NPS: {kpis['nps_medio']:.1f}"
    )
    print(f"Perda Total Anual (Truck Roll + Churn): R$ {kpis['perda_total_anual_rs']:,.2f}")
    print("\n[Q1] Saúde Óptica vs Churn:")
    print(q1.to_string(index=False))
    print("\n[Q2] Ocupação CTO por Regional:")
    print(q2.to_string(index=False))
    print(
        f"\n[Q3] Business Case Transformação FTTH:\n"
        f"  • Investimento Total (Capex):      R$ {q3['investimento_total_rs']:,.2f}\n"
        f"  • Economia Anual Truck Roll:       R$ {q3['economia_truck_roll_rs']:,.2f}\n"
        f"  • Receita Preservada de Churn:     R$ {q3['receita_preservada_churn_rs']:,.2f}\n"
        f"  • Uplift Receita Wi-Fi 6:          R$ {q3['uplift_arpu_wifi6_rs']:,.2f}\n"
        f"  • Benefício Operacional Anual:     R$ {q3['beneficio_anual_rs']:,.2f}\n"
        f"  • Payback Simples:                 {q3['payback_meses']:.2f} meses ({q3['payback_dias']:.1f} dias)\n"
        f"  • ROI Multiplicador (12 Meses):    {q3['roi_multiplicador']:.2f}x"
    )

    export_visual_artifacts(df)
    df.to_csv("dataset_telecom_ftth_clusters.csv", index=False)
    print("\n✓ Artefatos gerados com sucesso e salvos em disco!")
    print("=" * 80)


if __name__ == "__main__":
    main()
