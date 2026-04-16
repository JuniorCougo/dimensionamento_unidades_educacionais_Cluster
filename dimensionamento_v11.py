import os
import json
import warnings
import re
import webbrowser  # <-- NOVO: Biblioteca para abrir o navegador automaticamente
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import plotly.express as px

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from kneed import KneeLocator

import tkinter as tk
from tkinter import ttk, filedialog, messagebox

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

pd.set_option('display.max_columns', 5000)
pd.set_option('display.max_rows', 5000)
warnings.filterwarnings('ignore')
warnings.filterwarnings('ignore', category=DeprecationWarning)
warnings.filterwarnings("ignore", module="joblib")

# ==========================================
# 0. IDENTIDADE VISUAL E CONSTANTES
# ==========================================
CORES_SENAC = {
    "azul": "#003B71", "laranja": "#F37021", "fundo": "#F3F5F7",
    "texto": "#1F2937", "cinza": "#6B7280", "branco": "#FFFFFF",
}

COLUNAS_SAGRADAS_ESTUDO_ORIGINAL = [
    "PorteAreaConstruida", "ComplexidadeQuantidadeTotalTurmasPlanejadasHTNM",
    "ComplexidadeCH_PlanejadaAprendizagem", "ComplexidadeQtdDistintaCursosGeral",
    "ComplexidadeQtdDistintaCursosTurismoHospitalidadeLazerProducaoAlimenticia",
    "ComplexidadeQtdDistintaCursosAmbienteSaude", "PerformanceCHPlanejada", "QtdTurmasTurno"
]

PESOS_PADRAO = {c: 1.0 for c in COLUNAS_SAGRADAS_ESTUDO_ORIGINAL}

# ==========================================
# 1. FUNÇÕES DE GRÁFICO (TKINTER) E ANÁLISE
# ==========================================
def mostrar_grafico_tk(fig, titulo="Análise de Clusters"):
    janela_grafico = tk.Toplevel()
    janela_grafico.title(titulo)
    janela_grafico.geometry("1000x550")
    janela_grafico.configure(bg=CORES_SENAC["fundo"])

    canvas = FigureCanvasTkAgg(fig, master=janela_grafico)
    canvas.draw()
    canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=10, pady=10)

    toolbar_frame = tk.Frame(janela_grafico, bg=CORES_SENAC["fundo"])
    toolbar_frame.pack(side=tk.TOP, fill=tk.X, padx=10)
    toolbar = NavigationToolbar2Tk(canvas, toolbar_frame)
    toolbar.update()

    def fechar_janela():
        plt.close(fig)
        janela_grafico.destroy()

    btn_continuar = tk.Button(
        janela_grafico, text="Continuar Processamento", command=fechar_janela, 
        bg=CORES_SENAC["laranja"], fg="white", font=("Segoe UI", 11, "bold"), cursor="hand2", padx=20, pady=5
    )
    btn_continuar.pack(pady=10)
    
    # --- NOVO: Temporizador para fechar a janela automaticamente após 2 segundos (2000 ms) ---
    janela_grafico.after(2000, fechar_janela)
    
    janela_grafico.wait_window()


def analise_cluster(df, titulo_janela="Análise de Clusters"):
    n_amostras = len(df)
    max_clusters = max(2, min(10, n_amostras - 1))
    if max_clusters < 2: return [1, 1]

    range_n_clusters = range(2, max_clusters + 1)
    inertias, silhouette_scores = [], []

    for n_clusters in range_n_clusters:
        kmeans = KMeans(n_clusters=n_clusters, random_state=0, n_init='auto')
        labels = kmeans.fit_predict(df)
        inertias.append(kmeans.inertia_)
        silhouette_scores.append(silhouette_score(df, labels))

    kl = KneeLocator(range_n_clusters, inertias, curve='convex', direction='decreasing')
    melhor_valor_cotovelo = kl.elbow if kl.elbow else max(range_n_clusters)
    melhor_valor_silhueta = range_n_clusters[np.argmax(silhouette_scores)]

    fig = Figure(figsize=(12, 5), dpi=100)
    ax1 = fig.add_subplot(121)
    ax2 = fig.add_subplot(122)

    ax1.plot(range_n_clusters, inertias, marker='o')
    if kl.elbow: ax1.axvline(melhor_valor_cotovelo, color='r', linestyle='--', label='Melhor (cotovelo)')
    ax1.set_title("Método do Cotovelo")
    ax1.set_xlabel("n_clusters")
    ax1.set_ylabel("Inércia")
    ax1.legend()
    ax1.grid(True)

    ax2.plot(range_n_clusters, silhouette_scores, marker='o', color='green')
    ax2.axvline(melhor_valor_silhueta, color='r', linestyle='--', label='Melhor (silhueta)')
    ax2.set_title("Índice de Silhueta")
    ax2.set_xlabel("n_clusters")
    ax2.set_ylabel("Silhouette Score")
    ax2.legend()
    ax2.grid(True)
    fig.tight_layout()

    mostrar_grafico_tk(fig, titulo=titulo_janela)
    return [melhor_valor_cotovelo, melhor_valor_silhueta]

# ==========================================
# 2. FUNÇÃO MÁGICA: FORÇA A ORDENAÇÃO DOS CLUSTERS
# ==========================================
def fit_predict_ordered(kmeans, df_features):
    labels = kmeans.fit_predict(df_features)
    if len(set(labels)) <= 1: return labels
    magnitudes = kmeans.cluster_centers_.sum(axis=1)
    mapping = {old_label: new_label for new_label, old_label in enumerate(magnitudes.argsort())}
    return np.vectorize(mapping.get)(labels)

# ==========================================
# 3. LÓGICAS DE CLUSTERIZAÇÃO MELHORADAS
# ==========================================
def executar_clusterizacao_dinamica(base_dimensionamento: pd.DataFrame, colunas_modelo: list[str], pesos_usuario: dict):
    pesos_usuario = pesos_usuario or {}
    unidades_outliers = ["Faculdade Senac em Minas - Belo Horizonte", "Faculdade Senac em Minas - Contagem"]
    
    df_base = base_dimensionamento.copy().fillna(0)
    base_out = df_base[df_base["Unidade"].isin(unidades_outliers)].copy()
    base_out["cluster"], base_out["sub_cluster"] = 3, 0
    base_out["desc_classificacao"] = "outliers"
    
    df_treino = df_base[~df_base["Unidade"].isin(unidades_outliers)].copy()

    col_rem = ["codUnidadeNegocio", "chvUnidadeNegocio", "PorteOcupacaoEstimada", "PorteCapacidadeCH", "Perc_ComplexidadeQtdDistintaCursosTurismoHospitalidadeLazerProducaoAlimenticia", "Perc_ComplexidadeQtdDistintaCursosAmbienteSaude", "ComplexidadeCidadesAtendidas", "LaboratoriosdeInformatica", "Turnos", "Unidade", "QtdTurmasTurnoManha", "QtdTurmasTurnoTarde", "QtdTurmasTurnoNoite"]
    col_existentes = [c for c in df_treino.columns if c in colunas_modelo and pd.api.types.is_numeric_dtype(df_treino[c])]
    
    normalizador = StandardScaler()
    df_norm = pd.DataFrame(normalizador.fit_transform(df_treino[col_existentes].copy()), columns=col_existentes)

    for c in col_existentes:
        w = float(pesos_usuario.get(c, 1.0))
        if w != 1.0: df_norm[c] = df_norm[c] * w

    resultado = analise_cluster(df_norm, "Clusterização Principal (Dinâmica)")
    modelo_kmeans = KMeans(n_clusters=resultado[1], random_state=0, n_init=100)
    
    df_treino["cluster"] = fit_predict_ordered(modelo_kmeans, df_norm)

    grupos = []
    for c_id in sorted(df_treino["cluster"].unique()):
        df_g = df_treino[df_treino["cluster"] == c_id].copy()
        df_sub = df_g.drop(["cluster"] + col_rem, axis=1, errors="ignore").fillna(0)
        cols = [c for c in df_sub.columns if c in col_existentes]
        
        if len(df_sub) > 2:
            df_s_norm = pd.DataFrame(normalizador.fit_transform(df_sub[cols].copy()), columns=cols)
            for c in cols:
                w = float(pesos_usuario.get(c, 1.0))
                if w != 1.0: df_s_norm[c] = df_s_norm[c] * w
            res_sub = analise_cluster(df_s_norm, f"Sub-Clusterização - Grupo {c_id}")
            k_sub = KMeans(n_clusters=res_sub[1], random_state=0, n_init=100)
            df_g["sub_cluster"] = fit_predict_ordered(k_sub, df_s_norm)
        else:
            df_g["sub_cluster"] = 0
        grupos.append(df_g)

    df_parcial = pd.concat(grupos, ignore_index=True)
    df_parcial["classificacao"] = (df_parcial["cluster"].astype(str) + df_parcial["sub_cluster"].astype(str))

    base_00 = df_parcial[df_parcial["classificacao"] == "00"].copy()
    base_outros = df_parcial[df_parcial["classificacao"] != "00"].copy()

    if not base_00.empty:
        df_nova = base_00.drop(["cluster", "sub_cluster", "classificacao"] + col_rem, axis=1, errors="ignore").fillna(0)
        cols = [c for c in df_nova.columns if c in col_existentes]
        if len(df_nova) > 2:
            df_n_norm = pd.DataFrame(normalizador.fit_transform(df_nova[cols].copy()), columns=cols)
            for c in cols:
                w = float(pesos_usuario.get(c, 1.0))
                if w != 1.0: df_n_norm[c] = df_n_norm[c] * w
            
            res_nova = analise_cluster(df_n_norm, "Nova Divisão - Grupo 00")
            k_nova = KMeans(n_clusters=res_nova[1], random_state=0, n_init=100)
            base_00["sub_cluster"] = fit_predict_ordered(k_nova, df_n_norm)
        else:
            base_00["sub_cluster"] = 0
            
        base_00["cluster"] = 4
        base_00["classificacao"] = "00_recalc"
        base_00["desc_classificacao"] = "porte pequeno - complexidade baixa " + base_00["sub_cluster"].astype(str)

    if not base_outros.empty:
        col_rank = "PerformanceCHPlanejada" if "PerformanceCHPlanejada" in base_outros.columns else base_outros.select_dtypes(include=np.number).columns[0]
        rank_series = base_outros.groupby("classificacao")[col_rank].mean().sort_values()
        
        rotulos = [
            "porte médio - complexidade baixa",
            "porte médio - complexidade alta",
            "porte grande - complexidade alta",
            "porte gigante - complexidade extrema"
        ]
        
        mapa_dinamico = {}
        for idx, cod in enumerate(rank_series.index):
            mapa_dinamico[cod] = rotulos[min(idx, len(rotulos)-1)]
            
        base_outros["desc_classificacao"] = base_outros["classificacao"].map(mapa_dinamico)

    df_final_novo = pd.concat([base_outros, base_00, base_out], ignore_index=True)

    df_dicionario = pd.DataFrame({"Variavel": col_existentes, "Peso": [float(pesos_usuario.get(c, 1.0)) for c in col_existentes], "Selecionada": True})
    df_auditoria = pd.DataFrame([
        {"Chave": "n_amostras_modelo", "Valor": int(len(base_dimensionamento))},
        {"Chave": "colunas_modelo", "Valor": ", ".join(col_existentes)},
        {"Chave": "n_clusters_escolhido", "Valor": int(resultado[1])},
    ])
    
    return df_final_novo, df_dicionario, df_auditoria


def executar_clusterizacao_original(base_dimensionamento: pd.DataFrame):
    df_base = base_dimensionamento.copy().fillna(0)
    unidades_outliers = ['Faculdade Senac em Minas - Belo Horizonte', 'Faculdade Senac em Minas - Contagem']
    base_outliers = df_base[df_base['Unidade'].isin(unidades_outliers)].copy()
    base_outliers['cluster'], base_outliers['sub_cluster'] = 3, 0
    base_outliers["desc_classificacao"] = "outliers"
    
    df_treino = df_base[~df_base['Unidade'].isin(unidades_outliers)].copy()
    
    if all(c in df_treino.columns for c in ["QtdTurmasTurnoManha", "QtdTurmasTurnoTarde", "QtdTurmasTurnoNoite"]):
        df_treino['QtdTurmasTurno'] = df_treino['QtdTurmasTurnoManha'] + df_treino['QtdTurmasTurnoTarde'] + df_treino['QtdTurmasTurnoNoite']
        
    col_remover = ['codUnidadeNegocio', 'chvUnidadeNegocio', 'PorteOcupacaoEstimada', 'PorteCapacidadeCH', 'Perc_ComplexidadeQtdDistintaCursosTurismoHospitalidadeLazerProducaoAlimenticia', 'Perc_ComplexidadeQtdDistintaCursosAmbienteSaude', 'ComplexidadeCidadesAtendidas', 'LaboratoriosdeInformatica', 'Turnos', 'Unidade', 'QtdTurmasTurnoManha', 'QtdTurmasTurnoTarde', 'QtdTurmasTurnoNoite']
    col_existentes = [c for c in col_remover if c in df_treino.columns]
    
    normalizador = StandardScaler()
    cols_atuais = [c for c in COLUNAS_SAGRADAS_ESTUDO_ORIGINAL if c in df_treino.columns]
    df_normalizado = pd.DataFrame(normalizador.fit_transform(df_treino[cols_atuais].copy()), columns=cols_atuais)
    
    resultado = analise_cluster(df_normalizado, "Clusterização Principal (Método Original)")
    modelo_kmeans = KMeans(n_clusters=resultado[1], random_state=0, n_init=100)
    df_treino['cluster'] = fit_predict_ordered(modelo_kmeans, df_normalizado)
    
    grupos = []
    for c_id in sorted(df_treino["cluster"].unique()):
        df_g = df_treino[df_treino['cluster'] == c_id].copy()
        df_sub = df_g.drop(['cluster'] + col_existentes, axis=1, errors='ignore').fillna(0)
        if len(df_sub) > 2:
            df_sub_norm = pd.DataFrame(normalizador.fit_transform(df_sub[cols_atuais]), columns=cols_atuais)
            res_sub = analise_cluster(df_sub_norm, f"Sub-Clusterização - Grupo {c_id}")
            km_sub = KMeans(n_clusters=res_sub[1], random_state=0, n_init=100)
            df_g['sub_cluster'] = fit_predict_ordered(km_sub, df_sub_norm)
        else: 
            df_g['sub_cluster'] = 0
        grupos.append(df_g)

    df_parcial = pd.concat(grupos, ignore_index=True)
    df_parcial['classificacao'] = (df_parcial['cluster'].astype(str) + df_parcial['sub_cluster'].astype(str))
    
    base_nova_divisao = df_parcial[df_parcial['classificacao'] == '00'].copy()
    base_dim_nova = df_parcial[df_parcial['classificacao'] != '00'].copy()
    
    if not base_nova_divisao.empty:
        df_nova_norm = base_nova_divisao.drop(['cluster','sub_cluster','classificacao'] + col_existentes, axis=1, errors='ignore').fillna(0)
        if len(df_nova_norm) > 2:
            df_nova_norm = pd.DataFrame(normalizador.fit_transform(df_nova_norm[cols_atuais]), columns=cols_atuais)
            res_nova = analise_cluster(df_nova_norm, "Nova Divisão - Grupo 00")
            k_nova = KMeans(n_clusters=res_nova[1], random_state=0, n_init=100)
            base_nova_divisao['sub_cluster'] = fit_predict_ordered(k_nova, df_nova_norm)
        else: 
            base_nova_divisao['sub_cluster'] = 0
            
        base_nova_divisao['cluster'] = 4
        base_nova_divisao['classificacao'] = '00_recalc'
        base_nova_divisao['desc_classificacao'] = 'porte pequeno - complexidade baixa ' + base_nova_divisao['sub_cluster'].astype(str)

    if not base_dim_nova.empty:
        col_rank = "PerformanceCHPlanejada" if "PerformanceCHPlanejada" in base_dim_nova.columns else base_dim_nova.select_dtypes(include=np.number).columns[0]
        rank_series = base_dim_nova.groupby("classificacao")[col_rank].mean().sort_values()
        
        rotulos = [
            "porte médio - complexidade baixa",
            "porte médio - complexidade alta",
            "porte grande - complexidade alta",
            "porte gigante - complexidade extrema"
        ]
        
        mapa_dinamico = {}
        for idx, cod in enumerate(rank_series.index):
            mapa_dinamico[cod] = rotulos[min(idx, len(rotulos)-1)]
            
        base_dim_nova["desc_classificacao"] = base_dim_nova["classificacao"].map(mapa_dinamico)
    
    df_final_novo = pd.concat([base_dim_nova, base_nova_divisao, base_outliers], ignore_index=True)
    
    df_dicionario = pd.DataFrame({"Variavel": cols_atuais, "Peso": [1.0 for _ in cols_atuais], "Selecionada": True})
    df_auditoria = pd.DataFrame([
        {"Chave": "n_amostras_modelo", "Valor": int(len(base_dimensionamento))},
        {"Chave": "colunas_modelo", "Valor": ", ".join(cols_atuais)},
        {"Chave": "n_clusters_escolhido", "Valor": int(resultado[1])},
    ])
        
    return df_final_novo, df_dicionario, df_auditoria

# ==========================================
# 4. FUNÇÕES DE SUPORTE DASHBOARD E EXPORT
# ==========================================
def preparar_dados_iniciais(base_dimensionamento: pd.DataFrame) -> pd.DataFrame:
    df = base_dimensionamento.copy().fillna(0)
    if all(c in df.columns for c in ["QtdTurmasTurnoManha", "QtdTurmasTurnoTarde", "QtdTurmasTurnoNoite"]):
        df["QtdTurmasTurno"] = df["QtdTurmasTurnoManha"] + df["QtdTurmasTurnoTarde"] + df["QtdTurmasTurnoNoite"]
    return df

def criar_rank(df: pd.DataFrame, campo: str, rotulo: str, is_pct: bool = False) -> pd.DataFrame:
    if campo not in df.columns: return pd.DataFrame({"Indicador": [rotulo], "Observacao": [f"Campo ausente: {campo}"]})
    aux = df[["Unidade", campo]].copy() if "Unidade" in df.columns else df[[campo]].copy()
    aux = aux.sort_values(by=campo, ascending=False).head(10)
    aux.insert(0, "Indicador", rotulo)
    if is_pct: aux[campo] = aux[campo].astype(float)
    return aux

def gerar_dashboard_html(df_final: pd.DataFrame, colunas_selecionadas: list[str], pesos_usuario: dict[str, float], arquivo_html: str) -> str:
    paleta_clusters = px.colors.qualitative.Prism
    df_plot = df_final.copy()
    
    if "Unidade" in df_plot.columns:
        df_plot["Unidade_Limpa"] = df_plot["Unidade"].astype(str).str.replace("CEP ", "", regex=False).str.replace("Faculdade Senac em Minas - ", "", regex=False)
    else:
        df_plot["Unidade_Limpa"] = "Unidade"

    def classificar_regiao(unidade):
        uni = str(unidade).upper()
        if any(x in uni for x in ["BELO HORIZONTE", "CONTAGEM", "VENDA NOVA", "GUAJAJARAS", "BETIM"]): return "Capital"
        elif any(x in uni for x in ["JUIZ DE FORA", "CONSELHEIRO LAFAIETE", "BARBACENA", "SAO JOAO DEL REI", "SÃO JOÃO DEL-REI", "SÃO JOÃO DEL REI", "MANHUACU", "MANHUAÇU"]): return "Zona da Mata"
        elif any(x in uni for x in ["UBERLANDIA", "UBERLÂNDIA", "UBERABA", "ARAXA", "ARAXÁ", "PATOS DE MINAS", "ITUIUTABA", "COROMANDEL", "PATROCINIO", "PATROCÍNIO"]): return "Triângulo"
        elif any(x in uni for x in ["POUSO ALEGRE", "DIVINOPOLIS", "DIVINÓPOLIS", "TRES CORACOES", "TRÊS CORAÇÕES", "POCOS DE CALDAS", "POÇOS DE CALDAS", "LAVRAS", "VARGINHA", "ITAJUBA", "ITAJUBÁ", "GUAXUPE", "GUAXUPÉ", "ALFENAS", "ITAUNA", "ITAÚNA"]): return "Sul"
        elif any(x in uni for x in ["MONTES CLAROS", "GOVERNADOR VALADARES", "ITABIRA", "SETE LAGOAS", "IPATINGA", "CORONEL FABRICIANO", "CURVELO", "DIAMANTINA"]): return "Norte/Leste"
        else: return "Outras Regiões"

    if "Regiao" not in df_plot.columns or df_plot["Regiao"].isna().all():
        df_plot["Regiao"] = df_plot["Unidade_Limpa"].apply(classificar_regiao)

    cores_regiao = {"Minas Gerais": "#2a362d", "Capital": CORES_SENAC["azul"], "Triângulo": CORES_SENAC["laranja"], "Sul": "#3f88c5", "Zona da Mata": "#f69747", "Norte/Leste": "#73a5c6", "Outras Regiões": "#b0bec5"}

    if "desc_classificacao" not in df_plot.columns and "classificacao" in df_plot.columns:
        df_plot["desc_classificacao"] = df_plot["classificacao"].astype(str)

    html_variaveis_usadas = ""
    for col in colunas_selecionadas:
        peso = float(pesos_usuario.get(col, 1.0))
        destaque = f"<span style='color:{CORES_SENAC['laranja']}; font-weight:bold;'>(Peso: {peso:.1f})</span>" if peso != 1.0 else ""
        html_variaveis_usadas += f"<li style='margin-bottom: 4px;'>✓ {col} {destaque}</li>"

    dados_json = json.dumps(df_plot.to_dict(orient="records"), ensure_ascii=False)

    html_template = f"""
<!DOCTYPE html>
<html lang="pt-BR">
<head>
  <meta charset="UTF-8">
  <title>Dashboard Senac Minas</title>
  <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
  <style>
    body {{ font-family: 'Segoe UI', sans-serif; background: {CORES_SENAC['fundo']}; margin: 0; color: {CORES_SENAC['texto']}; }}
    .header {{ background: {CORES_SENAC['azul']}; color: white; padding: 15px 40px; border-bottom: 5px solid {CORES_SENAC['laranja']}; display:flex; justify-content:space-between; align-items:center; }}
    .panel {{ background: white; margin: 20px 40px; padding: 20px; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); border-top: 4px solid {CORES_SENAC['laranja']}; }}
    .panel h4 {{ margin: 0 0 10px 0; color: {CORES_SENAC['azul']}; }}
    .var-list {{ columns: 2; list-style-type: none; padding: 0; font-size: 13px; background: #f9f9f9; padding: 15px; border-radius: 8px; border: 1px solid #eee; }}
    .chart-box {{ margin: 0 40px 20px; background: white; padding: 20px; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }}
    .chk-label {{ display: inline-flex; align-items: center; gap: 5px; font-size: 13px; cursor: pointer; background: #f9f9f9; padding: 5px 10px; border-radius: 5px; border: 1px solid #eee; margin: 5px; }}
    .topfive-title {{ margin: 0 40px 10px; font-size: 16px; font-weight: 800; color: {CORES_SENAC['azul']}; }}
    .ranking-container {{ display: flex; justify-content: space-between; padding: 0 40px 20px; gap: 15px; flex-wrap: nowrap; align-items: stretch; }}
    .ranking-card {{ background: white; padding: 15px; border-radius: 8px; flex: 1 1 0; min-width: 0; border-top: 4px solid {CORES_SENAC['azul']}; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }}
    .ranking-card h4 {{ font-size: 13px; color: {CORES_SENAC['laranja']}; margin: 0 0 10px; text-align: center; border-bottom: 1px solid #eee; padding-bottom: 5px; }}
    .ranking-card ul {{ list-style: none; padding: 0; margin: 0; font-size: 11px; }}
    .ranking-card li {{ display: flex; justify-content: space-between; padding: 5px 0; border-bottom: 1px dashed #eee; gap: 10px; }}
    .ranking-card li span {{ flex: 1; }}
    .btn-acao {{ cursor:pointer; color:white; border:none; padding:6px 12px; border-radius:4px; font-size: 12px; font-weight: bold; margin-bottom: 10px; display: inline-block; }}
    .footer {{ text-align: center; padding: 20px; margin-top: 20px; font-size: 12px; color: {CORES_SENAC['cinza']}; border-top: 1px solid #ddd; }}
  </style>
</head>
<body>
  <div class="header">
    <h2>Senac Minas - Gerência de Gestão & Planejamento | Dimensionamento Unidades Educacionais</h2>
    <div style="text-align:right;"><small style="display:block; color:#ccc;">Dashboard</small><b>Clusterização K-Means</b></div>
  </div>

  <div class="panel"><h4>Variáveis Utilizadas no Modelo</h4><ul class="var-list">{html_variaveis_usadas}</ul></div>
  <div class="panel" style="border-top-color: {CORES_SENAC['azul']}">
    <h4>Filtro de Cluster (Múltipla Seleção)</h4>
    <div><button class="btn-acao" style="background:{CORES_SENAC['azul']};" onclick="marcarTodos()">Marcar Todos</button><button class="btn-acao" style="background:{CORES_SENAC['laranja']}; margin-left:8px;" onclick="limparFiltros()">Limpar Filtros</button></div>
    <div id="filtros-container"></div>
  </div>

  <div class="topfive-title">TOP Five</div>
  <div class="ranking-container">
    <div class="ranking-card"><h4>Alunos Projetados</h4><ul id="rank-alunos"></ul></div>
    <div class="ranking-card"><h4>Maior Área Construída</h4><ul id="rank-area"></ul></div>
    <div class="ranking-card"><h4>Maior Carga Horária</h4><ul id="rank-ch"></ul></div>
    <div class="ranking-card"><h4>Diversidade Cursos</h4><ul id="rank-cursos"></ul></div>
    <div class="ranking-card"><h4>Maior Ocupação</h4><ul id="rank-ocupacao"></ul></div>
  </div>

  <div class="chart-box"><h3>Raio-X: Posicionamento por Cluster</h3><div id="chart-raiox"></div></div>
  <div class="chart-box"><h3>Classificação Clusters (Nova) - Relação entre Complexidade e Performance</h3><div id="chart-complexidade-performance"></div></div>
  <div class="chart-box"><h3>Composição Geográfica dos Clusters</h3><div id="chart-dist"></div></div>
  <div class="chart-box"><h3>Ranking e Termômetro de Ocupação Estimada (%)</h3><div id="chart-barras"></div></div>
  <div class="chart-box"><h3>Comparativo: Alunos Projetados (Atual) vs Planejados (2026)</h3><div id="chart-comp"></div></div>
  <div class="chart-box"><h3>Evolução Projetada: Crescimento vs Queda (Delta %)</h3><div id="chart-var"></div></div>
  <div class="chart-box"><h3>Distribuição de Alunos: Projetados (Atual)</h3><div id="chart-treemap-atual"></div></div>
  <div class="chart-box"><h3>Distribuição de Alunos: Planejados (2026)</h3><div id="chart-treemap-2026"></div></div>

  <div class="footer">
    <b>Senac em Minas - GGES Gerencia de Planejamento e Gestão - Developer: José Martins Júnior<br>
  </div>

  <script>
    var dadosGlobais = {dados_json};
    var CORES_SENAC = {{ azul: "{CORES_SENAC['azul']}", laranja: "{CORES_SENAC['laranja']}" }};
    var coresRegiao = {json.dumps(cores_regiao, ensure_ascii=False)};
    var paletaClusters = {json.dumps(paleta_clusters)};

    function unique(arr) {{ return [...new Set(arr)]; }}
    function toNum(x) {{ var n = Number(x); return isNaN(n) ? 0 : n; }}
    function formatIntBr(x) {{ try {{ return Math.round(x).toLocaleString('pt-BR'); }} catch(e) {{ return String(x); }} }}
    function formatPctBr(x) {{ if (x === null || x === undefined || isNaN(x)) return "-"; return (x*100).toFixed(1).replace('.', ',') + '%'; }}

    function ordemCluster(nome) {{
      var s = String(nome || '').toLowerCase();
      if (s.includes('outliers')) return 0;
      if (s.includes('gigante')) return 1;
      if (s.includes('porte grande') && s.includes('alta')) return 2;
      if (s.includes('porte médio') && s.includes('alta')) return 3;
      if (s.includes('porte médio') && s.includes('baixa')) return 4;
      if (s.includes('porte pequeno') && s.includes('baixa')) {{
        var m = s.match(/baixa\\s*(\\d+)/);
        var n = m ? Number(m[1]) : 0;
        return 10 - n; 
      }}
      return 99;
    }}

    function buildRank(arr, campo, isPct, sufixo) {{
      var aux = arr.map(d => ({{ u: d.Unidade_Limpa, v: toNum(d[campo]) }}));
      aux.sort((a,b) => b.v - a.v);
      aux = aux.slice(0,5);
      if (aux.length === 0) return "<li style='color:#666;'>Sem dados</li>";
      return aux.map((it, idx) => {{
        var v = isPct ? formatPctBr(it.v) : formatIntBr(it.v);
        return "<li><span>"+(idx+1)+". "+(it.u||'')+"</span><b>"+v+(sufixo||"")+"</b></li>";
      }}).join("");
    }}

    function atualizarRankings(arr) {{
      document.getElementById('rank-alunos').innerHTML = buildRank(arr, 'QtdeAlunos_Projetados_atual', false, '');
      document.getElementById('rank-area').innerHTML = buildRank(arr, 'PorteAreaConstruida', false, ' m²');
      document.getElementById('rank-ch').innerHTML = buildRank(arr, 'PerformanceCHPlanejada', false, '');
      document.getElementById('rank-cursos').innerHTML = buildRank(arr, 'ComplexidadeQtdDistintaCursosGeral', false, ' crs');
      document.getElementById('rank-ocupacao').innerHTML = buildRank(arr, 'PorteOcupacaoEstimada', true, '');
    }}

    function buildRaiox(arr) {{
      var clusters = unique(arr.map(d => d.desc_classificacao)).sort((a,b) => ordemCluster(a) - ordemCluster(b));
      var arrOrdenado = arr.slice().sort((a, b) => {{
          var r = ordemCluster(a.desc_classificacao) - ordemCluster(b.desc_classificacao);
          if (r !== 0) return r; 
          return toNum(b.PerformanceCHPlanejada) - toNum(a.PerformanceCHPlanejada); 
      }});
      var unidadesEixoX = unique(arrOrdenado.map(d => d.Unidade_Limpa));

      var traces = clusters.map((c, i) => {{
        var pts = arr.filter(d => d.desc_classificacao === c);
        return {{
          type: 'scatter', mode: 'markers', name: c,
          x: pts.map(d => d.Unidade_Limpa), y: pts.map(d => d.desc_classificacao),
          marker: {{ size: 12, line: {{ width: 1, color: '#fff' }}, color: paletaClusters[i % paletaClusters.length] }},
          hovertemplate: "<b>%{{x}}</b><br>Cluster: %{{y}}<br>Performance: %{{customdata}}<extra></extra>",
          customdata: pts.map(d => formatIntBr(toNum(d.PerformanceCHPlanejada)))
        }};
      }});
      
      var layout = {{
        height: 450, plot_bgcolor: 'white', 
        xaxis: {{ tickangle: -45, title: '', categoryorder: 'array', categoryarray: unidadesEixoX }},
        yaxis: {{ title: 'Classificação', categoryorder: 'array', categoryarray: clusters, autorange: 'reversed' }},
        showlegend: false, margin: {{ b: 110, l: 160, t: 40, r: 20 }}
      }};
      return {{ traces, layout }};
    }}

    function buildBarrasOcupacao(arr) {{
      if (!arr.length || arr[0].PorteOcupacaoEstimada === undefined) return {{ traces: [], layout: {{height: 120}} }};
      var clusters = unique(arr.map(d => d.desc_classificacao)).sort((a,b) => ordemCluster(a) - ordemCluster(b));
      var traces = clusters.map((c, i) => {{
        var pts = arr.filter(d => d.desc_classificacao === c).slice().sort((a,b) => toNum(b.PorteOcupacaoEstimada) - toNum(a.PorteOcupacaoEstimada));
        return {{
          type: 'bar', name: c,
          x: pts.map(d => d.Unidade_Limpa), y: pts.map(d => toNum(d.PorteOcupacaoEstimada)),
          text: pts.map(d => formatPctBr(toNum(d.PorteOcupacaoEstimada))), textposition: 'outside',
          marker: {{ color: paletaClusters[i % paletaClusters.length] }}, hovertemplate: "<b>%{{x}}</b><br>Ocupação: %{{y:.1%}}<extra></extra>"
        }};
      }});
      var layout = {{ barmode: 'group', height: 550, plot_bgcolor: 'white', xaxis: {{ tickangle: -45, title: '' }}, yaxis: {{ title: 'PorteOcupacaoEstimada', tickformat: '.0%' }}, margin: {{ b: 120, t: 40, r: 20, l: 60 }}, shapes: [{{ type:'line', xref:'paper', x0:0, x1:1, y0:1.0, y1:1.0, line:{{dash:'dash', color:CORES_SENAC.laranja}} }}] }};
      return {{ traces, layout }};
    }}

    function buildComplexidadePerformance(arr) {{
      if (!arr.length || arr[0].ComplexidadeQtdDistintaCursosGeral === undefined) return {{traces: [], layout: {{height: 120}}}};
      var clusters = unique(arr.map(d => d.desc_classificacao)).sort((a,b) => ordemCluster(a) - ordemCluster(b));
      var traces = clusters.map((c, i) => {{
        var pts = arr.filter(d => d.desc_classificacao === c);
        return {{
          type: 'scatter', mode: 'markers', name: c,
          x: pts.map(d => toNum(d.ComplexidadeQtdDistintaCursosGeral)), y: pts.map(d => toNum(d.PerformanceCHPlanejada)),
          text: pts.map(d => d.Unidade_Limpa || ''),
          customdata: pts.map(d => [formatIntBr(toNum(d.ComplexidadeQtdDistintaCursosGeral)), formatIntBr(toNum(d.PerformanceCHPlanejada))]),
          marker: {{ size: 12, color: paletaClusters[i % paletaClusters.length], line: {{ width: 1, color: '#fff' }} }},
          hovertemplate: "<b>%{{text}}</b><br>Complexidade: %{{customdata[0]}}<br>Performance: %{{customdata[1]}}<extra></extra>"
        }};
      }});
      var layout = {{ height: 520, plot_bgcolor: 'white', xaxis: {{ title: 'ComplexidadeQtdDistintaCursosGeral', tickformat: 'd', hoverformat: 'd' }}, yaxis: {{ title: 'PerformanceCHPlanejada', tickformat: 'd', hoverformat: 'd' }}, margin: {{ t: 30, l: 70, r: 20, b: 70 }} }};
      return {{ traces, layout }};
    }}

    function buildDist(arr) {{
      var clusters = unique(arr.map(d => d.desc_classificacao)).sort((a,b) => ordemCluster(a) - ordemCluster(b));
      var regioes = unique(arr.map(d => d.Regiao)).sort();
      var counts = {{}};
      arr.forEach(d => {{ var k = d.desc_classificacao + "||" + d.Regiao; counts[k] = (counts[k] || 0) + 1; }});
      var traces = regioes.map(r => ({{ type: 'bar', name: r, x: clusters, y: clusters.map(c => counts[c+"||"+r] || 0), marker: {{ color: coresRegiao[r] || '#b0bec5' }}, hovertemplate: "<b>"+r+"</b><br>%{{x}}: %{{y}}<extra></extra>" }}));
      var totais = clusters.map(c => regioes.reduce((acc, r) => acc + (counts[c+"||"+r] || 0), 0));
      var annotations = clusters.map((c, idx) => ({{ x: c, y: totais[idx], text: "<b>" + totais[idx] + "</b>", showarrow: false, yshift: 14, font: {{ size: 14, color: CORES_SENAC.azul }} }}));
      var layout = {{ barmode: 'stack', height: 550, plot_bgcolor: 'white', xaxis: {{ title: '' }}, yaxis: {{ title: 'Soma de Unidades' }}, margin: {{ b: 80, t: 60, r: 20, l: 60 }}, annotations: annotations }};
      return {{ traces, layout }};
    }}

    function buildTreemap(arr, campo, titulo) {{
      if (!arr.length || arr[0][campo] === undefined) return {{traces: [], layout: {{height: 120}}}};
      var labels = ['Minas Gerais'], parents = [''], values = [0];
      var regioes = unique(arr.map(d => d.Regiao)).sort();
      var somaReg = {{}}; regioes.forEach(r => somaReg[r] = 0);
      arr.forEach(d => somaReg[d.Regiao] += toNum(d[campo]));
      regioes.forEach(r => {{ labels.push(r); parents.push('Minas Gerais'); values.push(somaReg[r]); }});
      arr.forEach(d => {{ labels.push(d.Unidade_Limpa); parents.push(d.Regiao); values.push(toNum(d[campo])); }});
      var trace = {{ type: 'treemap', labels: labels, parents: parents, values: values, root: {{ color: '#2a362d' }}, textfont: {{ color: 'white', size: 13 }} }};
      var layout = {{ height: 650, margin: {{t: 10, l: 10, r: 10, b: 10}} }};
      return {{ traces: [trace], layout }};
    }}

    function buildComp(arr) {{
      if (!arr.length || arr[0].QtdeAlunos_Projetados_atual === undefined) return {{traces: [], layout: {{height: 120}}}};
      var pts = arr.slice().sort((a,b) => toNum(b.QtdeAlunos_Projetados_atual) - toNum(a.QtdeAlunos_Projetados_atual));
      var x = pts.map(d => d.Unidade_Limpa), atual = pts.map(d => toNum(d.QtdeAlunos_Projetados_atual)), plan = pts.map(d => toNum(d.QtdeAlunos_Planejados_2026));
      var t1 = {{ type: 'bar', name: 'Projetados (Atual)', x: x, y: atual, text: atual.map(v => formatIntBr(v)), textposition: 'outside', marker: {{ color: CORES_SENAC.azul }}, hovertemplate: "<b>%{{x}}</b><br>Projetados: %{{y}}<extra></extra>" }};
      var t2 = {{ type: 'bar', name: 'Planejados (2026)', x: x, y: plan, text: plan.map(v => formatIntBr(v)), textposition: 'outside', marker: {{ color: CORES_SENAC.laranja }}, hovertemplate: "<b>%{{x}}</b><br>Planejados: %{{y}}<extra></extra>" }};
      var layout = {{ barmode: 'group', height: 600, plot_bgcolor: 'white', xaxis: {{ tickangle: -45, title: '' }}, yaxis: {{ title: 'Volume de Alunos', tickformat: 'd', hoverformat: 'd' }}, margin: {{ b: 120, t: 60, r: 20, l: 60 }} }};
      return {{ traces: [t1, t2], layout }};
    }}

    function buildVar(arr) {{
      if (!arr.length || arr[0].QtdeAlunos_Projetados_atual === undefined) return {{traces: [], layout: {{height: 120}}}};
      var pts = arr.map(d => {{ var a = toNum(d.QtdeAlunos_Projetados_atual), b = toNum(d.QtdeAlunos_Planejados_2026); return {{ u: d.Unidade_Limpa, v: a === 0 ? null : (b - a) / a }}; }}).filter(x => x.v !== null && !isNaN(x.v)).sort((a,b) => b.v - a.v);
      var trace = {{ type: 'bar', x: pts.map(d => d.u), y: pts.map(d => d.v), marker: {{ color: pts.map(d => d.v >= 0 ? CORES_SENAC.azul : CORES_SENAC.laranja) }}, text: pts.map(d => formatPctBr(d.v)), textposition: 'outside', hovertemplate: "<b>%{{x}}</b><br>Delta: %{{y:.1%}}<extra></extra>" }};
      var layout = {{ height: 550, plot_bgcolor: 'white', xaxis: {{ tickangle: -45, title: '' }}, yaxis: {{ title: 'Variação Percentual (Delta %)', tickformat: '.0%' }}, margin: {{ b: 120, t: 40, r: 20, l: 60 }} }};
      return {{ traces: [trace], layout }};
    }}

    function renderTudo(arr) {{
      atualizarRankings(arr);
      var r = buildRaiox(arr); Plotly.react('chart-raiox', r.traces, r.layout, {{displayModeBar:false, responsive:true}});
      var cp = buildComplexidadePerformance(arr); Plotly.react('chart-complexidade-performance', cp.traces, cp.layout, {{displayModeBar:false, responsive:true}});
      var d = buildDist(arr); Plotly.react('chart-dist', d.traces, d.layout, {{displayModeBar:false, responsive:true}});
      var b = buildBarrasOcupacao(arr); Plotly.react('chart-barras', b.traces, b.layout, {{displayModeBar:false, responsive:true}});
      var c = buildComp(arr); Plotly.react('chart-comp', c.traces, c.layout, {{displayModeBar:false, responsive:true}});
      var v = buildVar(arr); Plotly.react('chart-var', v.traces, v.layout, {{displayModeBar:false, responsive:true}});
      var t1 = buildTreemap(arr, 'QtdeAlunos_Projetados_atual', 'Atual'); Plotly.react('chart-treemap-atual', t1.traces, t1.layout, {{displayModeBar:false, responsive:true}});
      var t2 = buildTreemap(arr, 'QtdeAlunos_Planejados_2026', '2026'); Plotly.react('chart-treemap-2026', t2.traces, t2.layout, {{displayModeBar:false, responsive:true}});
    }}

    var clustersUnicos = [...new Set(dadosGlobais.map(item => item.desc_classificacao))].sort((a,b) => ordemCluster(a) - ordemCluster(b));
    var divFiltros = document.getElementById('filtros-container');
    divFiltros.innerHTML = '<label class="chk-label"><input type="checkbox" id="check-all" value="all" checked onchange="toggleAll(this)"> <b>Todas as Classificações</b></label>';
    clustersUnicos.forEach(c => {{ divFiltros.innerHTML += '<label class="chk-label"><input type="checkbox" class="chk-cluster" value="' + c + '" checked onchange="aplicarFiltros()"> ' + c + '</label>'; }});

    function toggleAll(source) {{ document.querySelectorAll('.chk-cluster').forEach(cb => cb.checked = source.checked); aplicarFiltros(); }}
    function limparFiltros() {{ document.querySelectorAll('.chk-cluster').forEach(cb => cb.checked = false); document.getElementById('check-all').checked = false; aplicarFiltros(); }}
    function marcarTodos() {{ document.querySelectorAll('.chk-cluster').forEach(cb => cb.checked = true); document.getElementById('check-all').checked = true; aplicarFiltros(); }}
    function aplicarFiltros() {{
      var sel = Array.from(document.querySelectorAll('.chk-cluster:checked')).map(cb => cb.value);
      var checkTodos = document.getElementById('check-all');
      if(checkTodos) checkTodos.checked = (sel.length === document.querySelectorAll('.chk-cluster').length);
      if(sel.length === 0) {{ renderTudo([]); }} else {{ renderTudo(dadosGlobais.filter(d => sel.includes(d.desc_classificacao))); }}
    }}
    window.onload = function() {{ renderTudo(dadosGlobais); }};
  </script>
</body>
</html>
"""
    with open(arquivo_html, "w", encoding="utf-8") as f:
        f.write(html_template)
    return arquivo_html

def exportar_resultados(df_final: pd.DataFrame, df_dicionario: pd.DataFrame, df_auditoria_final: pd.DataFrame, colunas_selecionadas: list[str], pesos_usuario: dict[str, float], nome_metodo: str = "Dinamico") -> tuple[str, str]:
    if "PerformanceCHPlanejada" in df_final.columns and "desc_classificacao" in df_final.columns:
        def rank_cluster(nome):
            s = str(nome).lower()
            if 'outliers' in s: return 0
            if 'gigante' in s: return 1
            if 'porte grande' in s and 'alta' in s: return 2
            if 'porte médio' in s and 'alta' in s: return 3
            if 'porte médio' in s and 'baixa' in s: return 4
            if 'porte pequeno' in s and 'baixa' in s:
                m = re.search(r'baixa\s*(\d+)', s)
                return 10 - (int(m.group(1)) if m else 0)
            return 99

        df_final["Ranking_CH_Planejada"] = df_final["PerformanceCHPlanejada"].rank(ascending=False, method='min').fillna(0).astype(int)
        df_final["_ordem_temp_cluster"] = df_final["desc_classificacao"].apply(rank_cluster)
        df_final = df_final.sort_values(by=["_ordem_temp_cluster", "PerformanceCHPlanejada"], ascending=[True, False]).drop(columns=["_ordem_temp_cluster"])

    downloads = os.path.join(Path.home(), "Downloads")
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    arquivo_excel = os.path.join(downloads, f"resultado_clusterizacao_{nome_metodo}_{ts}.xlsx")
    arquivo_html = os.path.join(downloads, f"dashboard_clusterizacao_{nome_metodo}_{ts}.html")

    df_insights = (df_final.groupby("desc_classificacao").agg(Quantidade=("Unidade", "count")).reset_index().sort_values("Quantidade", ascending=False)) if "Unidade" in df_final.columns else pd.DataFrame()

    with pd.ExcelWriter(arquivo_excel) as writer:
        df_final.to_excel(writer, sheet_name="Base_Final", index=False)
        df_dicionario.to_excel(writer, sheet_name="Variaveis_Modelo", index=False)
        df_auditoria_final.to_excel(writer, sheet_name="Auditoria_IA", index=False)
        criar_rank(df_final, "QtdeAlunos_Projetados_atual", "Alunos").to_excel(writer, sheet_name="Resumo", index=False, startcol=0)
        criar_rank(df_final, "PorteOcupacaoEstimada", "Ocupação %", True).to_excel(writer, sheet_name="Resumo", index=False, startcol=4)
        df_insights.to_excel(writer, sheet_name="Resumo", index=False, startcol=9)

    gerar_dashboard_html(df_final, colunas_selecionadas, pesos_usuario, arquivo_html)
    return arquivo_excel, arquivo_html

# ==========================================
# 5. GERADOR DO GRÁFICO PLOTLY AVULSO
# ==========================================
def exibir_grafico_plotly_express(df_final: pd.DataFrame, metodo: str):
    if 'ComplexidadeQtdDistintaCursosGeral' in df_final.columns and 'PerformanceCHPlanejada' in df_final.columns:
        df_plot = df_final.copy()
        df_plot['Comp_fmt'] = df_plot['ComplexidadeQtdDistintaCursosGeral'].apply(lambda x: f"{x:,.0f}".replace(',', '.'))
        df_plot['Perf_fmt'] = df_plot['PerformanceCHPlanejada'].apply(lambda x: f"{x:,.0f}".replace(',', '.'))

        grafico = px.scatter(
            df_plot, 
            x='ComplexidadeQtdDistintaCursosGeral', 
            y='PerformanceCHPlanejada', 
            color='desc_classificacao', 
            custom_data=['Unidade', 'Comp_fmt', 'Perf_fmt'],
            title=f'Classificação Clusters ({metodo}) - Relação entre Complexidade e Performance'
        )
        grafico.update_traces(hovertemplate="<b>%{customdata[0]}</b><br>Complexidade: %{customdata[1]}<br>Performance: %{customdata[2]}<extra></extra>")
        grafico.show()

# ==========================================
# 6. INÍCIO DO APLICATIVO
# ==========================================
def iniciar_aplicativo():
    root = tk.Tk()
    root.title("Clusterização Inteligente - Senac Minas")
    root.geometry("1024x768")
    root.configure(bg=CORES_SENAC["fundo"])

    estado = {"df_base": None, "filepath": None}
    check_vars = {}
    peso_vars = {}

    header = tk.Frame(root, bg=CORES_SENAC["azul"], height=70)
    header.pack(fill="x")
    header.pack_propagate(False)
    tk.Label(header, text="Dimensionamento Unidades - K-Means | Senac Minas - Gerência de Gestão & Planejamento", font=("Segoe UI", 16, "bold"), fg="white", bg=CORES_SENAC["azul"]).pack(side="left", padx=18, pady=18)

    import_frame = tk.Frame(root, bg=CORES_SENAC["branco"], padx=16, pady=12, highlightbackground="#e5e7eb", highlightthickness=1)
    import_frame.pack(fill="x", padx=18, pady=10)

    tk.Label(import_frame, text="1) Selecione a Base (Excel):", font=("Segoe UI", 10, "bold"), bg=CORES_SENAC["branco"]).pack(side="left")
    lbl_caminho = tk.Label(import_frame, text="Nenhum arquivo selecionado...", bg=CORES_SENAC["branco"], fg=CORES_SENAC["cinza"], font=("Segoe UI", 9))
    lbl_caminho.pack(side="left", padx=10)

    def carregar_arquivo():
        filepath = filedialog.askopenfilename(title="Selecione a Base", filetypes=[("Excel files", "*.xlsx *.xls")])
        if not filepath: return
        lbl_caminho.config(text=os.path.basename(filepath), fg=CORES_SENAC["azul"])
        estado["filepath"] = filepath
        try:
            df_bruto = pd.read_excel(filepath, sheet_name="Planilha1")
            estado["df_base"] = preparar_dados_iniciais(df_bruto)
            colunas_numericas = estado["df_base"].select_dtypes(include=[np.number]).columns.tolist()
            
            for widget in scrollable_frame.winfo_children(): widget.destroy()
            
            tk.Label(scrollable_frame, text="Incluir?", font=("Segoe UI", 10, "bold"), bg=CORES_SENAC["branco"]).grid(row=0, column=0, padx=10, pady=8, sticky="w")
            tk.Label(scrollable_frame, text="Variável (coluna)", font=("Segoe UI", 10, "bold"), bg=CORES_SENAC["branco"]).grid(row=0, column=1, padx=10, pady=8, sticky="w")
            tk.Label(scrollable_frame, text="Peso", font=("Segoe UI", 10, "bold"), bg=CORES_SENAC["branco"]).grid(row=0, column=2, padx=10, pady=8, sticky="w")

            check_vars.clear()
            peso_vars.clear()

            for i, col in enumerate(colunas_numericas, start=1):
                var_chk = tk.BooleanVar(value=(col in COLUNAS_SAGRADAS_ESTUDO_ORIGINAL))
                var_peso = tk.StringVar(value=str(int(PESOS_PADRAO.get(col, 1))) if float(PESOS_PADRAO.get(col, 1)).is_integer() else str(PESOS_PADRAO.get(col, 1)))
                check_vars[col] = var_chk
                peso_vars[col] = var_peso

                tk.Checkbutton(scrollable_frame, variable=var_chk, bg=CORES_SENAC["branco"]).grid(row=i, column=0, padx=10, pady=3, sticky="w")
                tk.Label(scrollable_frame, text=col, bg=CORES_SENAC["branco"], font=("Segoe UI", 9)).grid(row=i, column=1, padx=10, pady=3, sticky="w")
                ttk.Combobox(scrollable_frame, textvariable=var_peso, values=["1", "2"], width=4, state="readonly").grid(row=i, column=2, padx=10, pady=3, sticky="w")
                
            btn_executar.config(state=tk.NORMAL, bg=CORES_SENAC["laranja"])
        except Exception as e: messagebox.showerror("Erro", f"Falha ao ler o arquivo:\n{e}")

    tk.Button(import_frame, text="Procurar...", command=carregar_arquivo, bg=CORES_SENAC["azul"], fg="white", font=("Segoe UI", 9, "bold")).pack(side="right")

    metodo_frame = tk.Frame(root, bg=CORES_SENAC["branco"], padx=16, pady=12, highlightbackground="#e5e7eb", highlightthickness=1)
    metodo_frame.pack(fill="x", padx=18, pady=0)
    tk.Label(metodo_frame, text="2) Escolha a Lógica de Clusterização:", font=("Segoe UI", 10, "bold"), bg=CORES_SENAC["branco"]).pack(anchor="w")
    
    metodo_selecionado = tk.StringVar(value="dinamico")
    
    def on_metodo_change():
        if metodo_selecionado.get() == "dinamico": canvas_frame.pack(fill="both", expand=True, padx=18, pady=10)
        else: canvas_frame.pack_forget()

    tk.Radiobutton(metodo_frame, text="Método Dinâmico (Permite Escolher Colunas, Pesos e Gera Dashboard HTML)", variable=metodo_selecionado, value="dinamico", bg=CORES_SENAC["branco"], command=on_metodo_change).pack(anchor="w", pady=2)
    tk.Radiobutton(metodo_frame, text="Método Original (Usa As Colunas do Estudo com Pesos Fixos e Gera Dashboard HTML)", variable=metodo_selecionado, value="original", bg=CORES_SENAC["branco"], command=on_metodo_change).pack(anchor="w", pady=2)

    canvas_frame = tk.Frame(root, bg=CORES_SENAC["branco"])
    canvas_frame.pack(fill="both", expand=True, padx=18, pady=10)
    tk.Label(canvas_frame, text="3) Seleção de Variáveis (Apenas para Método Dinâmico):", font=("Segoe UI", 10, "bold"), bg=CORES_SENAC["branco"]).pack(anchor="w", padx=10, pady=5)

    canvas = tk.Canvas(canvas_frame, bg=CORES_SENAC["branco"], highlightthickness=0)
    scrollbar = ttk.Scrollbar(canvas_frame, orient="vertical", command=canvas.yview)
    scrollable_frame = tk.Frame(canvas, bg=CORES_SENAC["branco"])
    scrollable_frame.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
    canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
    canvas.configure(yscrollcommand=scrollbar.set)
    canvas.pack(side="left", fill="both", expand=True)
    scrollbar.pack(side="right", fill="y")

    def acionar_processamento():
        if estado["df_base"] is None:
            messagebox.showwarning("Aviso", "Importe o Excel primeiro.")
            return

        btn_executar.config(text="Processando...", state=tk.DISABLED, bg="#9CA3AF")
        root.update()

        try:
            if metodo_selecionado.get() == "dinamico":
                col_marcadas = [c for c, v in check_vars.items() if v.get()]
                if not col_marcadas:
                    messagebox.showwarning("Aviso", "Selecione pelo menos uma coluna!")
                    btn_executar.config(text="Iniciar Processamento", state=tk.NORMAL, bg=CORES_SENAC["laranja"])
                    return
                
                pesos_finais = {c: float(peso_vars[c].get()) for c in col_marcadas}
                df_final, df_dicionario, df_auditoria = executar_clusterizacao_dinamica(estado["df_base"], col_marcadas, pesos_finais)
                arq_excel, arq_html = exportar_resultados(df_final, df_dicionario, df_auditoria, col_marcadas, pesos_finais, "Dinamico")
                
                # --- NOVO: Abre o HTML automaticamente no navegador padrão ---
                webbrowser.open(arq_html)
                
                exibir_grafico_plotly_express(df_final, "Dinâmico")
                msg_sucesso = f"Processamento Dinâmico Concluído!\nArquivos gerados em Downloads:\n- {os.path.basename(arq_excel)}\n- {os.path.basename(arq_html)}"
            else:
                df_final, df_dicionario, df_auditoria = executar_clusterizacao_original(estado["df_base"])
                colunas_originais = COLUNAS_SAGRADAS_ESTUDO_ORIGINAL
                pesos_originais = {c: 1.0 for c in colunas_originais}
                
                arq_excel, arq_html = exportar_resultados(df_final, df_dicionario, df_auditoria, colunas_originais, pesos_originais, "Original")
                
                # --- NOVO: Abre o HTML automaticamente no navegador padrão ---
                webbrowser.open(arq_html)
                
                exibir_grafico_plotly_express(df_final, "Original")
                msg_sucesso = f"Processamento Original Concluído!\nArquivos gerados em Downloads:\n- {os.path.basename(arq_excel)}\n- {os.path.basename(arq_html)}"

            messagebox.showinfo("Sucesso", msg_sucesso)
            btn_executar.config(text="Iniciar Processamento", state=tk.NORMAL, bg=CORES_SENAC["laranja"])

        except Exception as e:
            messagebox.showerror("Erro de Processamento", f"Ocorreu um erro ao executar:\n{e}")
            btn_executar.config(text="Iniciar Processamento", state=tk.NORMAL, bg=CORES_SENAC["laranja"])

    btn_frame = tk.Frame(root, bg=CORES_SENAC["fundo"])
    btn_frame.pack(fill="x", padx=18, pady=(0, 12))
    
    btn_executar = tk.Button(btn_frame, text="Iniciar Processamento", bg="#9CA3AF", fg="white", font=("Segoe UI", 12, "bold"), command=acionar_processamento, state=tk.DISABLED, padx=16, pady=10)
    btn_executar.pack(pady=6)

    # Inclusão da Assinatura no Rodapé do Tkinter
    footer_frame = tk.Frame(root, bg=CORES_SENAC["fundo"])
    footer_frame.pack(side="bottom", fill="x", pady=10)
    tk.Label(
        footer_frame, 
        text="Senac em Minas - GGES Gerencia de Planejamento e Gestão - Developer: José Martins Júnior", 
        font=("Segoe UI", 9, "italic"), 
        bg=CORES_SENAC["fundo"], 
        fg=CORES_SENAC["cinza"]
    ).pack(side="right", padx=20)

    root.mainloop()

if __name__ == "__main__":
    iniciar_aplicativo()