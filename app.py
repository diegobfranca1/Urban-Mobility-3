"""
GoIA / SAD-OD v0.4 — Plataforma Analítica de Demanda Origem-Destino Sintética
Identidade Visual Oficial GoIA: Deep Navy (#091D42) & Gold/Orange (#F09510)
Integrações reais: Google Places API (New) + Google Routes API v2 (com cache local)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from gerador_planmob import (
    PerfilMunicipioPlanMob,
    diagnosticar_od_para_planmob,
    exportar_minuta_html_a4,
    exportar_minuta_markdown,
    gerar_eixos_e_orcamento_planmob,
    gerar_prognostico_planmob,
)
from google_apis import (
    CATEGORIAS_POIS,
    MODOS_COM_PREFERENCIA_TRAFEGO,
    MODOS_TRANSPORTE_VALIDOS,
    PESOS_POIS_PADRAO,
    ROTULOS_CATEGORIAS,
    GoogleMapsClient,
    aplicar_pesos_pois,
    calibrar_pesos_pois_nnls,
    resolver_api_key,
)
from ibge_api import COD_IBGE_BARBALHA, consultar_municipio_ibge
from modelo_sad_od import (
    CIRCUIDADE_REF,
    DIAS_BASE_VIVO,
    GAMMA_PILOTO_REF,
    INDICADORES_OFICIAIS_BARBALHA_2026,
    TAXA_BASAL_REF,
    avaliar_corredores_pddu_barbalha,
    calcular_curva_concentracao,
    carregar_bairros_fortaleza,
    carregar_dados_vivo,
    carregar_geojson_zonas_vivo,
    carregar_od_pasfor_bairros,
    carregar_template_juazeiro_do_norte,
    carregar_zonas_barbalha,
    otimizar_gamma,
    selecionar_bairros_escopo,
    simular_nova_cidade,
    simular_od_fortaleza,
)

# ==========================================
# PALETA OFICIAL GOIA
# ==========================================
GOIA_NAVY = "#091D42"
GOIA_NAVY_LIGHT = "#143266"
GOIA_GOLD = "#F09510"
GOIA_GOLD_LIGHT = "#F7B752"
GOIA_TEAL = "#0E7C7B"
GOIA_SLATE = "#4A5B78"
GOIA_BG = "#F7F9FC"
GOIA_BORDER = "#DCE3EE"

# ==========================================
# CONFIGURAÇÃO DA PÁGINA E CSS GOIA
# ==========================================
st.set_page_config(
    page_title="GoIA | SAD-OD — Inteligência de Demanda Urbana v0.4",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    f"""
    <style>
    .stApp {{
        background-color: {GOIA_BG};
    }}
    section[data-testid="stSidebar"] {{
        background-color: {GOIA_NAVY};
        color: #FFFFFF;
    }}
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3,
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] .stCaption {{
        color: #F0F4FA !important;
    }}
    section[data-testid="stSidebar"] .stMarkdown hr {{
        border-color: rgba(255, 255, 255, 0.16);
    }}
    .goia-hero {{
        background: linear-gradient(110deg, {GOIA_NAVY} 0%, {GOIA_NAVY_LIGHT} 72%, #1C4280 100%);
        border-bottom: 4px solid {GOIA_GOLD};
        border-radius: 12px;
        padding: 1.35rem 1.75rem;
        margin-bottom: 1.15rem;
        color: #FFFFFF;
        box-shadow: 0 6px 20px rgba(9, 29, 66, 0.14);
    }}
    .goia-badge {{
        display: inline-block;
        background-color: {GOIA_GOLD};
        color: {GOIA_NAVY};
        font-weight: 700;
        font-size: 0.72rem;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        padding: 0.22rem 0.65rem;
        border-radius: 999px;
        margin-bottom: 0.5rem;
    }}
    .goia-hero h1 {{
        margin: 0;
        font-size: 1.75rem;
        font-weight: 800;
        color: #FFFFFF;
        line-height: 1.2;
    }}
    .goia-hero p {{
        margin: 0.45rem 0 0 0;
        font-size: 0.94rem;
        color: #D7E2F2;
    }}
    div[data-testid="stMetric"] {{
        background-color: #FFFFFF;
        border: 1px solid {GOIA_BORDER};
        border-left: 4px solid {GOIA_GOLD};
        border-radius: 10px;
        padding: 0.85rem 1rem;
        box-shadow: 0 2px 8px rgba(9, 29, 66, 0.04);
    }}
    div[data-testid="stMetricLabel"] p {{
        color: {GOIA_SLATE} !important;
        font-weight: 600 !important;
        font-size: 0.82rem !important;
    }}
    div[data-testid="stMetricValue"] {{
        color: {GOIA_NAVY} !important;
        font-weight: 800 !important;
    }}
    .stTabs [data-baseweb="tab-list"] {{
        gap: 6px;
        background-color: #FFFFFF;
        padding: 6px;
        border-radius: 10px;
        border: 1px solid {GOIA_BORDER};
    }}
    .stTabs [data-baseweb="tab"] {{
        border-radius: 7px;
        padding: 0.5rem 0.95rem;
        font-weight: 600;
        color: {GOIA_SLATE};
    }}
    .stTabs [aria-selected="true"] {{
        background-color: {GOIA_NAVY} !important;
        color: #FFFFFF !important;
    }}
    .goia-callout {{
        background-color: #FFFFFF;
        border: 1px solid {GOIA_BORDER};
        border-left: 4px solid {GOIA_NAVY};
        border-radius: 8px;
        padding: 0.9rem 1.1rem;
        margin: 0.5rem 0 1rem 0;
        font-size: 0.9rem;
        color: {GOIA_NAVY};
    }}
    .goia-callout-warn {{
        background-color: #FFF9EF;
        border: 1px solid #F6D8A8;
        border-left: 4px solid {GOIA_GOLD};
        border-radius: 8px;
        padding: 0.9rem 1.1rem;
        margin: 0.6rem 0 1rem 0;
        font-size: 0.88rem;
        color: #4A3208;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


# ==========================================
# HELPERS DE FORMATAÇÃO, SECRETS E CACHE
# ==========================================

def fmt_int(val: float) -> str:
    return f"{int(round(val)):,}".replace(",", ".")


def fmt_dec(val: float, casas: int = 2) -> str:
    return f"{val:,.{casas}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def get_google_api_key_padrao() -> str:
    """Lê chave de st.secrets (Streamlit Cloud) ou variável de ambiente GOOGLE_MAPS_API_KEY."""
    try:
        if "GOOGLE_MAPS_API_KEY" in st.secrets:
            val = str(st.secrets["GOOGLE_MAPS_API_KEY"]).strip()
            if val:
                return val
    except Exception:
        pass
    return resolver_api_key()


@st.cache_data(show_spinner=False)
def get_bases():
    df_b = carregar_bairros_fortaleza()
    df_od = carregar_od_pasfor_bairros()
    geojson = carregar_geojson_zonas_vivo()
    vivo_pares, vivo_perfil, vivo_temp, vivo_cent = carregar_dados_vivo()
    return df_b, df_od, geojson, vivo_pares, vivo_perfil, vivo_temp, vivo_cent


def build_mapa_fluxos(
    df_zonas: pd.DataFrame,
    df_pares: pd.DataFrame,
    geojson_vivo: dict | None,
    col_fluxo: str,
    top_n_fluxos: int,
    bairro_foco: str,
    mostrar_poligonos: bool,
    nome_col: str = "bairro_nome",
    pop_col: str = "populacao_2010",
    mostrar_pasfor_tooltip: bool = True,
) -> go.Figure:
    """Constrói mapa interativo de fluxos O/D usando MapLibre (Plotly) sem necessidade de token."""
    use_maplibre = hasattr(go, "Scattermap")
    ScatterCls = go.Scattermap if use_maplibre else go.Scattermapbox
    ChoroCls = go.Choroplethmap if use_maplibre else go.Choroplethmapbox

    fig = go.Figure()

    # Camada 0 (opcional): Polígonos de zoneamento (Fortaleza Zonas_Vivo ou Malha Distrital IBGE)
    if mostrar_poligonos and geojson_vivo:
        feats = geojson_vivo.get("features", [])
        if feats and "zona_vivo" in feats[0].get("properties", {}):
            fort_feats = [
                f for f in feats
                if f.get("properties", {}).get("regiao") == "Fortaleza"
            ]
            poly_geo = {"type": "FeatureCollection", "features": fort_feats}
            loc_ids = [f["properties"]["zona_vivo"] for f in fort_feats]
            hover_labels = [f["properties"].get("rotulo", "") for f in fort_feats]
            fid_key = "properties.zona_vivo"
            layer_name = "Polígonos Fortaleza"
        else:
            poly_geo = geojson_vivo
            loc_ids = [f.get("properties", {}).get("codarea", str(idx)) for idx, f in enumerate(feats)]
            hover_labels = [f.get("properties", {}).get("nome_distrito", "Distrito IBGE") for f in feats]
            fid_key = "properties.codarea"
            layer_name = "Malha Distrital IBGE"

        if loc_ids:
            fig.add_trace(
                ChoroCls(
                    geojson=poly_geo,
                    locations=loc_ids,
                    z=[1] * len(loc_ids),
                    featureidkey=fid_key,
                    colorscale=[[0, "rgba(9, 29, 66, 0.06)"], [1, "rgba(9, 29, 66, 0.06)"]],
                    marker_line_color="rgba(9, 29, 66, 0.40)",
                    marker_line_width=1.0,
                    showscale=False,
                    text=hover_labels,
                    hovertemplate="<b>%{text}</b><extra>Zoneamento / IBGE</extra>",
                    name=layer_name,
                )
            )

    # Filtragem dos fluxos exibidos
    df_f = df_pares[df_pares[col_fluxo] > 0].copy()
    if bairro_foco != "Todos os bairros":
        df_f = df_f[(df_f["origem"] == bairro_foco) | (df_f["destino"] == bairro_foco)]
    df_f = df_f.sort_values(col_fluxo, ascending=False).head(top_n_fluxos)

    # Camada 1: Linhas de desejo agrupadas em 3 faixas de intensidade
    if not df_f.empty:
        q1 = df_f[col_fluxo].quantile(0.50)
        q2 = df_f[col_fluxo].quantile(0.82)
        faixas = [
            ("Fluxo Médio", df_f[df_f[col_fluxo] <= q1], "rgba(20, 50, 102, 0.42)", 1.6),
            ("Fluxo Alto", df_f[(df_f[col_fluxo] > q1) & (df_f[col_fluxo] <= q2)], "rgba(240, 149, 16, 0.72)", 3.0),
            ("Corredor Principal", df_f[df_f[col_fluxo] > q2], "rgba(220, 76, 24, 0.90)", 4.8),
        ]
        for label, sub, color, width in faixas:
            if sub.empty:
                continue
            lats_line, lons_line, texts = [], [], []
            for row in sub.itertuples(index=False):
                dlat = row.lat_d - row.lat_o
                dlon = row.lon_d - row.lon_o
                mid_lat = (row.lat_o + row.lat_d) / 2.0 + (-dlon * 0.08)
                mid_lon = (row.lon_o + row.lon_d) / 2.0 + (dlat * 0.08)
                val_f = getattr(row, col_fluxo)
                if mostrar_pasfor_tooltip and hasattr(row, "real_pasfor"):
                    tip = (
                        f"<b>{row.origem} → {row.destino}</b><br>"
                        f"Fluxo: {fmt_int(val_f)} viag/dia<br>"
                        f"PASFOR Real: {fmt_int(row.real_pasfor)} | GoIA: {fmt_int(row.sintetico_goia)}<br>"
                        f"Impedância: {fmt_dec(row.dist_km, 1)} | GEH: {fmt_dec(row.geh, 1)}"
                    )
                else:
                    imp_v = getattr(row, "impedancia", 0.0)
                    tip = (
                        f"<b>{row.origem} → {row.destino}</b><br>"
                        f"Fluxo Sintético GoIA: {fmt_int(val_f)} viag/dia<br>"
                        f"Impedância: {fmt_dec(imp_v, 1)}"
                    )
                lats_line.extend([row.lat_o, mid_lat, row.lat_d, None])
                lons_line.extend([row.lon_o, mid_lon, row.lon_d, None])
                texts.extend([tip, tip, tip, ""])
            fig.add_trace(
                ScatterCls(
                    lat=lats_line,
                    lon=lons_line,
                    mode="lines",
                    line=dict(width=width, color=color),
                    text=texts,
                    hoverinfo="text",
                    name=label,
                )
            )

    # Camada 2: Centróides das zonas
    max_atr = max(float(df_zonas["atracao_sintetica_total"].max()), 1.0)
    sizes = 9.0 + 23.0 * np.sqrt(df_zonas["atracao_sintetica_total"] / max_atr)
    hover_nodes = []
    for r in df_zonas.itertuples(index=False):
        nome = getattr(r, nome_col)
        pop_v = getattr(r, pop_col)
        reg_txt = f" ({r.regional})" if hasattr(r, "regional") else ""
        pasfor_txt = (
            f"<br>Atração PASFOR Real: {fmt_int(r.atracao_pasfor)} viag/dia"
            if (mostrar_pasfor_tooltip and hasattr(r, "atracao_pasfor"))
            else ""
        )
        hover_nodes.append(
            f"<b>{nome}</b>{reg_txt}<br>"
            f"População IBGE: {fmt_int(pop_v)}<br>"
            f"Atração Sintética: {fmt_int(r.atracao_sintetica_total)} viag/dia"
            f"{pasfor_txt}<br>"
            f"Peso POIs (Google): {fmt_dec(r.share_poi_pct, 1)}%"
        )

    fig.add_trace(
        ScatterCls(
            lat=df_zonas["lat"],
            lon=df_zonas["lon"],
            mode="markers+text" if len(df_zonas) <= 25 else "markers",
            text=df_zonas[nome_col] if len(df_zonas) <= 25 else None,
            textposition="top center",
            textfont=dict(size=10, color=GOIA_NAVY),
            hovertext=hover_nodes,
            hoverinfo="text",
            marker=dict(
                size=sizes,
                color=df_zonas["share_poi_pct"],
                colorscale=[
                    [0.0, "#1E4B8F"],
                    [0.45, "#2FA4A9"],
                    [0.75, GOIA_GOLD],
                    [1.0, "#D94E1F"],
                ],
                cmin=0,
                cmax=85,
                colorbar=dict(
                    title="Share POIs (%)",
                    thickness=14,
                    len=0.65,
                    x=1.01,
                ),
                opacity=0.92,
            ),
            name="Bairros / Polos",
        )
    )

    center_lat = float(df_zonas["lat"].mean())
    center_lon = float(df_zonas["lon"].mean())
    zoom_val = 11.4 if len(df_zonas) <= 25 else 11.0
    if not mostrar_poligonos:
        zoom_val = 12.2

    layout_kwargs = dict(
        height=560 if mostrar_poligonos else 480,
        margin=dict(l=0, r=0, t=8, b=0),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=0.01,
            xanchor="left",
            x=0.01,
            bgcolor="rgba(255,255,255,0.90)",
            bordercolor=GOIA_BORDER,
            borderwidth=1,
            font=dict(size=11, color=GOIA_NAVY),
        ),
    )
    if use_maplibre:
        layout_kwargs["map"] = dict(
            style="carto-positron",
            center=dict(lat=center_lat, lon=center_lon),
            zoom=zoom_val,
        )
    else:
        layout_kwargs["mapbox"] = dict(
            style="carto-positron",
            center=dict(lat=center_lat, lon=center_lon),
            zoom=zoom_val,
        )
    fig.update_layout(**layout_kwargs)
    return fig


# ==========================================
# CARREGAMENTO INICIAL E ESTADO DA SESSÃO
# ==========================================
df_bairros_all, df_od_pasfor_all, geojson_vivo, df_vivo_pares, df_vivo_perfil, df_vivo_temp, df_vivo_cent = get_bases()

if "gamma_slider" not in st.session_state:
    st.session_state["gamma_slider"] = GAMMA_PILOTO_REF
if "pending_gamma" in st.session_state:
    st.session_state["gamma_slider"] = float(st.session_state.pop("pending_gamma"))
if "google_api_key" not in st.session_state:
    st.session_state["google_api_key"] = get_google_api_key_padrao()
if "pesos_pois_ativos" not in st.session_state:
    st.session_state["pesos_pois_ativos"] = PESOS_POIS_PADRAO.copy()
if "fort_routes_store" not in st.session_state:
    # Armazena matrizes reais coletadas por assinatura dos bairros
    st.session_state["fort_routes_store"] = {}
if "fort_pois_store" not in st.session_state:
    st.session_state["fort_pois_store"] = {}

# ==========================================
# BARRA LATERAL (CONTROLES GOIA)
# ==========================================
with st.sidebar:
    st.markdown(
        f"""
        <div style="padding:0.2rem 0 0.6rem 0;">
            <span style="font-size:1.55rem;font-weight:900;letter-spacing:0.04em;color:#FFFFFF;">
                Go<span style="color:{GOIA_GOLD};">IA</span>
            </span>
            <div style="font-size:0.75rem;color:#A9BCD8;margin-top:-2px;">
                SAD-OD • Location Intelligence v0.4
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("---")

    st.subheader("🎯 Recorte Espacial")
    escopo = st.selectbox(
        "Abrangência em Fortaleza",
        options=[
            "Piloto 10 Bairros",
            "Top 25 Polos",
            "Top 50 Bairros",
            "Toda Fortaleza (119 Bairros)",
        ],
        index=0,
        help="Expanda do piloto calibrado (10 bairros) para todos os 119 bairros oficiais de Fortaleza.",
    )

    regionais_disp = sorted(df_bairros_all["regional"].unique().tolist())
    regionais_sel = st.multiselect(
        "Filtrar Regionais (opcional)",
        options=regionais_disp,
        default=[],
        help="Deixe vazio para incluir todas as regionais do escopo escolhido.",
    )

    # Identifica assinatura do recorte atual para checar se há coleta real do Google em memória
    df_sub_preview = selecionar_bairros_escopo(
        df_bairros_all, escopo=escopo, regionais_filtro=regionais_sel or None
    )
    scope_sig = tuple(df_sub_preview["bairro_pasfor"].tolist())
    routes_real_data = st.session_state["fort_routes_store"].get(scope_sig)
    pois_real_data = st.session_state["fort_pois_store"].get(scope_sig)

    st.markdown("---")
    st.subheader("⚙️ Calibração Gravitacional")

    taxa_basal = st.slider(
        "Taxa Basal Residencial (viag/hab)",
        min_value=1.00,
        max_value=2.50,
        value=TAXA_BASAL_REF,
        step=0.02,
        help="Referência calibrada PASFOR Fortaleza: 1,46 viag/hab.",
    )

    gamma_val = st.slider(
        "Atrito Espacial (γ)",
        min_value=0.30,
        max_value=2.50,
        step=0.005,
        key="gamma_slider",
        help="Expoente da impedância viária F_ij = d_ij^(-γ). Referência piloto 10 bairros: 0,895.",
    )

    fator_circuidade = st.slider(
        "Fator de Circuidade Viária",
        min_value=1.10,
        max_value=1.60,
        value=CIRCUIDADE_REF,
        step=0.05,
    )

    # Seleção da fonte de impedância (ativa automaticamente opções reais quando coletadas!)
    opcoes_imp = ["Haversine × Circuidade (km)"]
    if routes_real_data is not None:
        opcoes_imp.append("Google Routes API — Distância Real (km)")
        opcoes_imp.append("Google Routes API — Tempo Real (min)")
    fonte_imp_sel = st.selectbox(
        "Fonte de Impedância",
        options=opcoes_imp,
        index=0,
        help="Colete a matriz viária na aba 'APIs Google & Replicação' para liberar distância e tempo reais.",
    )

    matriz_imp_ativa = None
    if routes_real_data is not None:
        if "Distância Real" in fonte_imp_sel:
            matriz_imp_ativa = routes_real_data["dist_km"]
        elif "Tempo Real" in fonte_imp_sel:
            matriz_imp_ativa = routes_real_data["tempo_min"]

    usar_pois_google_real = False
    score_pois_ativo = None
    if pois_real_data is not None:
        usar_pois_google_real = st.checkbox(
            "Usar POIs reais coletados (Google Places)",
            value=False,
            help="Substitui o excedente calibrado de referência pelos POIs coletados ao vivo na Google Places API.",
        )
        if usar_pois_google_real:
            score_pois_ativo = aplicar_pesos_pois(
                pois_real_data["df_pois"], st.session_state["pesos_pois_ativos"]
            )

    col_opt1, col_opt2 = st.columns(2)
    with col_opt1:
        if st.button("🎯 Otimizar γ", use_container_width=True, help="Encontra o γ que minimiza o RMSE neste recorte"):
            g_opt, _ = otimizar_gamma(
                df_bairros_all,
                df_od_pasfor_all,
                escopo=escopo,
                fator_circuidade=fator_circuidade,
                regionais_filtro=regionais_sel or None,
                matriz_impedancia_custom=matriz_imp_ativa,
            )
            st.session_state["pending_gamma"] = g_opt
            st.rerun()
    with col_opt2:
        if st.button("↩️ γ = 0,895", use_container_width=True, help="Restaura o γ de referência calibrado no piloto"):
            st.session_state["pending_gamma"] = GAMMA_PILOTO_REF
            st.rerun()

    incluir_diagonal = st.checkbox("Incluir viagens intrabairro na matriz", value=True)
    modo_sintetico = st.radio(
        "Modo do Motor",
        options=["Calibrado (Validação PASFOR)", "100% Sintético (Replicação Cidade)"],
        index=0,
        help=(
            "Calibrado: valida a distribuição espacial Furness preservando a aderência do piloto. "
            "100% Sintético: estima margens O/D exclusivamente a partir de IBGE + POIs."
        ),
    )
    modo_sintetico_puro = modo_sintetico.startswith("100%")

    st.markdown("---")
    key_status = "🟢 API Key configurada" if st.session_state["google_api_key"] else "⚪ API Key não informada"
    st.caption(f"{key_status} • Arquitetura 100% replicável (**IBGE + Google Places + Routes + Furness**).")

# ==========================================
# EXECUÇÃO DA SIMULAÇÃO FORTALEZA
# ==========================================
sim = simular_od_fortaleza(
    df_bairros_all,
    df_od_pasfor_all,
    escopo=escopo,
    taxa_basal=taxa_basal,
    gamma=gamma_val,
    fator_circuidade=fator_circuidade,
    incluir_diagonal=incluir_diagonal,
    modo_sintetico_puro=modo_sintetico_puro,
    regionais_filtro=regionais_sel or None,
    matriz_impedancia_custom=matriz_imp_ativa,
    score_pois_custom=score_pois_ativo,
    rotulo_impedancia=fonte_imp_sel,
)

df_zonas = sim["df_zonas"]
if len(df_zonas) < 2:
    st.warning(
        "O filtro combinado de Escopo + Regionais retornou menos de 2 bairros. "
        "Amplie o recorte ou remova o filtro de Regionais na barra lateral para calcular fluxos interbairros."
    )
    st.stop()

mat_goia = sim["matriz_sintetica"]
mat_pop = sim["matriz_so_ibge"]
mat_real = sim["matriz_real_pasfor"]
mat_dist = sim["matriz_distancias"]
mh = sim["metricas_hibrido"]
mp = sim["metricas_so_ibge"]
df_pares = sim["df_pares"]

reducao_rmse = (
    (1.0 - mh["rmse"] / mp["rmse"]) * 100.0 if mp["rmse"] > 0 else 0.0
)

# ==========================================
# CABEÇALHO EXECUTIVO GOIA
# ==========================================
badge_extra = " • Google APIs Ativas" if (matriz_imp_ativa is not None or usar_pois_google_real) else ""
st.markdown(
    f"""
    <div class="goia-hero">
        <div class="goia-badge">GoIA • SAD-OD v0.4 • Fortaleza & Replicação Multi-Cidade{badge_extra}</div>
        <h1>Sistema Analítico de Demanda Origem-Destino Sintética</h1>
        <p>
            Inteligência territorial replicável combinando <b>Censo IBGE</b>, <b>Google Places API (New)</b>,
            <b>Google Routes API v2</b> e <b>Balanceamento de Furness</b> — validada frente ao <b>PASFOR Domiciliar</b>
            e triangulada com <b>Big Data Telefonia (Vivo)</b>.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ==========================================
# KPIs DINÂMICOS DO RECORTE
# ==========================================
k1, k2, k3, k4, k5 = st.columns(5)
with k1:
    st.metric(
        "Bairros no Recorte",
        f"{len(df_zonas)} bairros",
        delta=f"{fmt_int(mh['n_pares'])} pares O/D",
    )
with k2:
    st.metric(
        "População Coberta (IBGE)",
        fmt_int(df_zonas["populacao_2010"].sum()),
        delta=f"{df_zonas['populacao_2010'].sum() / df_bairros_all['populacao_2010'].sum() * 100:.1f}% de Fortaleza",
    )
with k3:
    share_medio_poi = (
        df_zonas["excedente_pois_ativo"].sum() / max(df_zonas["atracao_sintetica_total"].sum(), 1.0) * 100.0
    )
    st.metric(
        "Viagens Atraídas (Dia Todo)",
        fmt_int(df_zonas["atracao_pasfor"].sum()),
        delta=f"Share POI médio: {fmt_dec(share_medio_poi, 1)}%",
    )
with k4:
    st.metric(
        "Aderência GoIA (R²)",
        fmt_dec(mh["r2"], 4),
        delta=f"Só IBGE: {fmt_dec(mp['r2'], 4)}",
    )
with k5:
    st.metric(
        "Erro Médio (RMSE)",
        f"{fmt_int(mh['rmse'])} viag/par",
        delta=f"-{fmt_dec(reducao_rmse, 1)}% vs. Só IBGE ({fmt_int(mp['rmse'])})",
        delta_color="inverse" if reducao_rmse >= 0 else "normal",
    )

st.markdown("")

# ==========================================
# ABAS PRINCIPAIS (7 ABAS)
# ==========================================
tab_mapa, tab_bairros, tab_matriz, tab_triang, tab_apis, tab_planmob, tab_metodo = st.tabs(
    [
        "🗺️ Mapa de Fluxos O/D",
        "📌 Decomposição por Bairro",
        "📊 Matriz O/D & Exportação",
        "🔬 Validação & Triangulação",
        "🌐 APIs Google & Replicação",
        "📘 Gerador PlanMob",
        "📋 Metodologia",
    ]
)

# ------------------------------------------
# ABA 1: MAPA INTERATIVO DE FLUXOS
# ------------------------------------------
with tab_mapa:
    st.subheader(f"Mapa Espacial de Corredores e Polos — Fortaleza ({fonte_imp_sel})")
    c_m1, c_m2, c_m3, c_m4 = st.columns([1.4, 1.3, 1.1, 0.9])
    with c_m1:
        fonte_mapa = st.selectbox(
            "Fonte dos fluxos no mapa",
            options=["Modelo Sintético GoIA (Furness)", "Gabarito Real PASFOR Domiciliar"],
            index=0,
        )
    with c_m2:
        opcoes_foco = ["Todos os bairros"] + df_zonas["bairro_nome"].tolist()
        bairro_foco = st.selectbox(
            "Isolar bacia de um bairro (ex.: polos de saúde/varejo)",
            options=opcoes_foco,
            index=0,
        )
    with c_m3:
        max_fluxos = min(120, max(10, len(df_pares)))
        default_fluxos = min(35 if bairro_foco == "Todos os bairros" else 20, max_fluxos)
        top_n_fluxos = st.slider("Qtd. de corredores no mapa", 5, max_fluxos, default_fluxos, 5)
    with c_m4:
        mostrar_poligonos = st.checkbox("Polígonos Zonas_Vivo", value=True)

    col_fluxo_mapa = "sintetico_goia" if fonte_mapa.startswith("Modelo") else "real_pasfor"

    fig_mapa = build_mapa_fluxos(
        df_zonas=df_zonas,
        df_pares=df_pares,
        geojson_vivo=geojson_vivo,
        col_fluxo=col_fluxo_mapa,
        top_n_fluxos=top_n_fluxos,
        bairro_foco=bairro_foco,
        mostrar_poligonos=mostrar_poligonos,
    )
    st.plotly_chart(fig_mapa, use_container_width=True)

    st.markdown("#### Principais Corredores Interbairros no Recorte")
    df_top_corr = df_pares.copy()
    if bairro_foco != "Todos os bairros":
        df_top_corr = df_top_corr[
            (df_top_corr["origem"] == bairro_foco) | (df_top_corr["destino"] == bairro_foco)
        ]
    df_top_corr = df_top_corr.sort_values(col_fluxo_mapa, ascending=False).head(15)

    rotulo_col_imp = "Tempo (min)" if "Tempo Real" in fonte_imp_sel else "Dist. Viária (km)"
    st.dataframe(
        df_top_corr[
            [
                "origem",
                "destino",
                "dist_km",
                "sintetico_goia",
                "real_pasfor",
                "so_ibge",
                "erro_abs",
                "geh",
            ]
        ].rename(
            columns={
                "origem": "Origem",
                "destino": "Destino",
                "dist_km": rotulo_col_imp,
                "sintetico_goia": "Sintético GoIA",
                "real_pasfor": "Real PASFOR",
                "so_ibge": "Só IBGE",
                "erro_abs": "Erro Abs.",
                "geh": "GEH",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

# ------------------------------------------
# ABA 2: DECOMPOSIÇÃO POR BAIRRO E REGIONAL
# ------------------------------------------
with tab_bairros:
    fonte_poi_txt = "Google Places API (Coleta Real)" if usar_pois_google_real else "POIs Calibrados (Referência)"
    st.subheader(f"Decomposição da Atração: IBGE vs. {fonte_poi_txt}")
    st.markdown(
        f"""
        <div class="goia-callout">
            <b>Insight Estrutural:</b> Em bairros residenciais (como <b>Barra do Ceará</b>, <b>Vila Velha</b> e <b>Mondubim</b>),
            a taxa basal de <b>{fmt_dec(taxa_basal, 2)} viag/hab</b> explica quase toda a demanda. Já nos grandes polos econômicos
            (<b>Centro</b>, <b>Aldeota</b>, <b>Fátima</b>, <b>Edson Queiroz</b> e <b>Parangaba</b>), os <b>POIs</b> respondem por 45% a 81%
            das viagens atraídas.
        </div>
        """,
        unsafe_allow_html=True,
    )

    n_barras = min(25, len(df_zonas))
    df_plot = df_zonas.sort_values("atracao_sintetica_total", ascending=False).head(n_barras)
    df_plot = df_plot.sort_values("atracao_sintetica_total", ascending=True)

    fig_dec = go.Figure()
    fig_dec.add_trace(
        go.Bar(
            y=df_plot["bairro_nome"],
            x=df_plot["base_demografica"],
            name=f"Base Demográfica IBGE ({fmt_dec(taxa_basal, 2)} viag/hab)",
            orientation="h",
            marker_color=GOIA_NAVY,
            hovertemplate="<b>%{y}</b><br>Base IBGE: %{x:,.0f} viag/dia<extra></extra>",
        )
    )
    fig_dec.add_trace(
        go.Bar(
            y=df_plot["bairro_nome"],
            x=df_plot["excedente_pois_ativo"],
            name=f"Excedente Explicado por {fonte_poi_txt}",
            orientation="h",
            marker_color=GOIA_GOLD,
            hovertemplate="<b>%{y}</b><br>Excedente POIs: %{x:,.0f} viag/dia<extra></extra>",
        )
    )
    fig_dec.update_layout(
        barmode="stack",
        height=max(420, n_barras * 24 + 90),
        xaxis_title="Viagens Atraídas Estimadas (Dia Todo)",
        yaxis_title="",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        margin=dict(l=10, r=20, t=40, b=40),
        xaxis=dict(gridcolor="#E9EEF5"),
    )
    st.plotly_chart(fig_dec, use_container_width=True)

    st.markdown("#### Consolidação por Secretaria Executiva Regional (SER)")
    df_reg = (
        df_zonas.groupby("regional", as_index=False)
        .agg(
            bairros=("bairro_nome", "count"),
            populacao=("populacao_2010", "sum"),
            base_ibge=("base_demografica", "sum"),
            excedente_pois=("excedente_pois_ativo", "sum"),
            atracao_pasfor=("atracao_pasfor", "sum"),
        )
        .sort_values("atracao_pasfor", ascending=False)
    )
    df_reg["share_poi_pct"] = (
        df_reg["excedente_pois"] / (df_reg["base_ibge"] + df_reg["excedente_pois"]).replace(0, np.nan) * 100
    ).fillna(0).round(1)

    c_r1, c_r2 = st.columns([1.2, 1.0])
    with c_r1:
        fig_reg = go.Figure()
        fig_reg.add_trace(go.Bar(x=df_reg["regional"], y=df_reg["base_ibge"], name="Base IBGE", marker_color=GOIA_NAVY))
        fig_reg.add_trace(go.Bar(x=df_reg["regional"], y=df_reg["excedente_pois"], name="Excedente POIs", marker_color=GOIA_GOLD))
        fig_reg.update_layout(
            barmode="stack",
            height=340,
            yaxis_title="Viagens Atraídas/Dia",
            plot_bgcolor="#FFFFFF",
            paper_bgcolor="#FFFFFF",
            legend=dict(orientation="h", y=1.12, x=0),
            margin=dict(l=10, r=10, t=35, b=20),
        )
        st.plotly_chart(fig_reg, use_container_width=True)
    with c_r2:
        st.dataframe(
            df_reg.rename(
                columns={
                    "regional": "Regional",
                    "bairros": "Bairros",
                    "populacao": "População",
                    "base_ibge": "Base IBGE",
                    "excedente_pois": "Excedente POIs",
                    "atracao_pasfor": "Real PASFOR",
                    "share_poi_pct": "Share POI (%)",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

    with st.expander(f"📋 Ver tabela completa dos {len(df_zonas)} bairros no recorte"):
        st.dataframe(
            df_zonas[
                [
                    "bairro_nome",
                    "regional",
                    "qtd_zonas_pasfor",
                    "populacao_2010",
                    "base_demografica",
                    "excedente_pois_ativo",
                    "atracao_sintetica_total",
                    "atracao_pasfor",
                    "share_poi_pct",
                ]
            ].rename(
                columns={
                    "bairro_nome": "Bairro",
                    "regional": "Regional",
                    "qtd_zonas_pasfor": "Zonas PASFOR",
                    "populacao_2010": "População IBGE",
                    "base_demografica": "Base IBGE",
                    "excedente_pois_ativo": "Excedente POIs",
                    "atracao_sintetica_total": "Atração Sintética",
                    "atracao_pasfor": "Real PASFOR",
                    "share_poi_pct": "Share POI (%)",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

# ------------------------------------------
# ABA 3: MATRIZ O/D E EXPORTAÇÃO
# ------------------------------------------
with tab_matriz:
    st.subheader("Matriz Origem-Destino (Viagens/Dia)")
    cm1, cm2 = st.columns([1.4, 1.0])
    with cm1:
        tipo_matriz = st.selectbox(
            "Matriz exibida",
            options=[
                "Matriz Sintética GoIA (IBGE + POIs + Furness)",
                "Matriz Real PASFOR Domiciliar (Ground Truth)",
                "Baseline Só População IBGE (Sem POIs)",
                "Resíduos (Sintético GoIA − Real PASFOR)",
                f"Matriz de Impedância Ativa ({fonte_imp_sel})",
            ],
        )
    with cm2:
        if len(df_zonas) > 10:
            limite_vis = st.slider(
                "Dimensão exibida na tela (Top N×N)",
                min_value=10,
                max_value=min(25, len(df_zonas)),
                value=min(15, len(df_zonas)),
                help="A visualização tabular exibe até 25×25 para fluidez; os botões abaixo exportam a matriz completa.",
            )
        else:
            limite_vis = len(df_zonas)
            st.info(f"Exibindo todos os **{limite_vis}×{limite_vis}** bairros do recorte.")

    if tipo_matriz.startswith("Matriz Sintética"):
        mat_alvo, cmap_use, fmt_str = mat_goia, "Blues", "{:,.0f}"
    elif tipo_matriz.startswith("Matriz Real"):
        mat_alvo, cmap_use, fmt_str = mat_real, "Greens", "{:,.0f}"
    elif tipo_matriz.startswith("Baseline"):
        mat_alvo, cmap_use, fmt_str = mat_pop, "Oranges", "{:,.0f}"
    elif tipo_matriz.startswith("Resíduos"):
        mat_alvo, cmap_use, fmt_str = (mat_goia - mat_real), "RdBu", "{:+,.0f}"
    else:
        mat_alvo, cmap_use, fmt_str = mat_dist, "YlGnBu", "{:.2f}"

    mat_vis = mat_alvo.iloc[:limite_vis, :limite_vis]
    st.caption(
        f"Exibindo **{mat_vis.shape[0]}×{mat_vis.shape[1]}** de **{mat_alvo.shape[0]}×{mat_alvo.shape[1]}** bairros "
        f"| Impedância: **{fonte_imp_sel}** | `taxa_basal = {fmt_dec(taxa_basal, 2)}`, `γ = {fmt_dec(gamma_val, 3)}`."
    )
    st.dataframe(
        mat_vis.style.background_gradient(cmap=cmap_use, axis=None).format(fmt_str),
        use_container_width=True,
    )

    dl1, dl2, dl3 = st.columns(3)
    with dl1:
        st.download_button(
            label=f"📥 Baixar Matriz Sintética ({mat_goia.shape[0]}×{mat_goia.shape[1]} CSV)",
            data=mat_goia.to_csv().encode("utf-8-sig"),
            file_name=f"GoIA_Matriz_OD_Sintetica_{mat_goia.shape[0]}_Bairros.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with dl2:
        st.download_button(
            label=f"📥 Baixar Pares O/D ({len(df_pares)} pares CSV)",
            data=df_pares.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"GoIA_Pares_OD_Validacao_{mat_goia.shape[0]}_Bairros.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with dl3:
        st.download_button(
            label="📥 Baixar Base de Bairros (.CSV)",
            data=df_zonas.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"GoIA_Bairros_Fortaleza_{len(df_zonas)}.csv",
            mime="text/csv",
            use_container_width=True,
        )

# ------------------------------------------
# ABA 4: VALIDAÇÃO E TRIANGULAÇÃO
# ------------------------------------------
with tab_triang:
    st.subheader("1. Validação Estatística: Modelo Híbrido GoIA vs. Só IBGE (Ground Truth PASFOR)")

    v_col1, v_col2 = st.columns([1.45, 1.0])
    with v_col1:
        df_scat = df_pares.copy()
        if len(df_scat) > 2500:
            top_part = df_scat.head(800)
            rest_part = df_scat.iloc[800:].sample(n=1700, random_state=42)
            df_scat = pd.concat([top_part, rest_part], ignore_index=True)

        max_axis = float(max(df_scat["real_pasfor"].max(), df_scat["sintetico_goia"].max(), 100.0)) * 1.06

        fig_sc = go.Figure()
        fig_sc.add_trace(
            go.Scatter(
                x=df_scat["real_pasfor"],
                y=df_scat["so_ibge"],
                mode="markers",
                name=f"Só População IBGE (R² = {fmt_dec(mp['r2'], 4)})",
                marker=dict(color="rgba(180, 70, 70, 0.38)", size=6, symbol="x"),
                text=df_scat["origem"] + " → " + df_scat["destino"],
                hovertemplate="<b>%{text}</b><br>PASFOR Real: %{x:,.0f}<br>Só IBGE: %{y:,.0f}<extra></extra>",
            )
        )
        fig_sc.add_trace(
            go.Scatter(
                x=df_scat["real_pasfor"],
                y=df_scat["sintetico_goia"],
                mode="markers",
                name=f"GoIA Híbrido IBGE+POIs (R² = {fmt_dec(mh['r2'], 4)})",
                marker=dict(color=GOIA_NAVY, size=7, opacity=0.78, line=dict(width=0.6, color=GOIA_GOLD)),
                text=df_scat["origem"] + " → " + df_scat["destino"],
                hovertemplate="<b>%{text}</b><br>PASFOR Real: %{x:,.0f}<br>GoIA Sintético: %{y:,.0f}<extra></extra>",
            )
        )
        fig_sc.add_trace(
            go.Scatter(
                x=[0, max_axis],
                y=[0, max_axis],
                mode="lines",
                name="Aderência Perfeita (1:1)",
                line=dict(color=GOIA_GOLD, width=2, dash="dash"),
            )
        )
        fig_sc.update_layout(
            height=430,
            xaxis_title="Fluxo Observado — PASFOR Domiciliar (viagens/dia)",
            yaxis_title="Fluxo Estimado pelo Modelo (viagens/dia)",
            plot_bgcolor="#FFFFFF",
            paper_bgcolor="#FFFFFF",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
            margin=dict(l=10, r=10, t=40, b=40),
            xaxis=dict(range=[0, max_axis], gridcolor="#E9EEF5"),
            yaxis=dict(range=[0, max_axis], gridcolor="#E9EEF5"),
        )
        st.plotly_chart(fig_sc, use_container_width=True)

    with v_col2:
        st.markdown("#### Scorecard de Engenharia de Transportes")
        df_score = pd.DataFrame(
            {
                "Indicador": [
                    "Coeficiente de Determinação (R²)",
                    "Correlação de Spearman (ρ)",
                    "RMSE (viagens/par)",
                    "MAE (viagens/par)",
                    "Pares com GEH < 5 (%)",
                    "Pares com GEH < 10 (%)",
                ],
                "GoIA (IBGE + POIs)": [
                    fmt_dec(mh["r2"], 4),
                    fmt_dec(mh["spearman"], 4),
                    fmt_dec(mh["rmse"], 1),
                    fmt_dec(mh["mae"], 1),
                    f"{fmt_dec(mh['geh_lt_5_pct'], 1)}%",
                    f"{fmt_dec(mh['geh_lt_10_pct'], 1)}%",
                ],
                "Só População IBGE": [
                    fmt_dec(mp["r2"], 4),
                    fmt_dec(mp["spearman"], 4),
                    fmt_dec(mp["rmse"], 1),
                    fmt_dec(mp["mae"], 1),
                    f"{fmt_dec(mp['geh_lt_5_pct'], 1)}%",
                    f"{fmt_dec(mp['geh_lt_10_pct'], 1)}%",
                ],
            }
        )
        st.dataframe(df_score, use_container_width=True, hide_index=True)

        st.markdown(
            f"""
            <div class="goia-callout">
                <b>Ganho de Precisão:</b> A inclusão da camada de <b>POIs</b> reduz o RMSE em
                <b>{fmt_dec(reducao_rmse, 1)}%</b> frente ao modelo puramente demográfico (IBGE) nos
                <b>{fmt_int(mh['n_pares'])} pares</b> do recorte <b>{escopo}</b>.
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("---")
    st.subheader("2. Triangulação com Big Data de Telefonia (Vivo — 269,7 Mi viagens | Abril–Maio)")

    f_t1, f_t2 = st.columns(2)
    with f_t1:
        filtro_dia = st.selectbox("Tipo de Dia (Telefonia Vivo)", ["Todos", "Semana", "Fim de Semana"])
    with f_t2:
        filtro_per = st.selectbox("Período do Dia (Telefonia Vivo)", ["Todos", "Pico manha", "Entre picos", "Pico tarde", "Noite"])

    df_vt = df_vivo_temp.copy()
    if filtro_dia != "Todos":
        df_vt = df_vt[df_vt["tipo_dia"] == filtro_dia]
    if filtro_per != "Todos":
        df_vt = df_vt[df_vt["periodo"] == filtro_per]

    df_vt_classe = df_vt[df_vt["dimensao"] == "classe"]
    df_vt_motivo = df_vt[df_vt["dimensao"] == "motivo"]

    tv1, tv2, tv3 = st.columns(3)
    with tv1:
        st.metric("Volume Vivo no Filtro (Abr–Mai)", f"{df_vt_classe['viagens'].sum() / 1e6:.2f} Mi".replace(".", ","))
    with tv2:
        tot_mot = max(df_vt_motivo["viagens"].sum(), 1.0)
        pct_outros = df_vt_motivo.loc[df_vt_motivo["categoria"] == "Outros", "viagens"].sum() / tot_mot * 100
        st.metric("Motivo 'Outros' (Comércio/POIs)", f"{fmt_dec(pct_outros, 1)}%", delta="Valida peso dos POIs")
    with tv3:
        st.metric("Média Diária Estimada (61 dias)", f"{fmt_int(df_vt_classe['viagens'].sum() / DIAS_BASE_VIVO)} viag/dia")

    ch1, ch2, ch3 = st.columns(3)
    with ch1:
        ordem_p = ["Pico manha", "Entre picos", "Pico tarde", "Noite"]
        df_pulso = (
            df_vivo_temp[df_vivo_temp["dimensao"] == "classe"]
            .groupby(["periodo", "tipo_dia"], as_index=False)["viagens"]
            .sum()
        )
        df_pulso["viagens_mi"] = df_pulso["viagens"] / 1e6
        df_pulso["periodo"] = pd.Categorical(df_pulso["periodo"], categories=ordem_p, ordered=True)
        df_pulso = df_pulso.sort_values("periodo")
        fig_pulso = px.bar(
            df_pulso,
            x="periodo",
            y="viagens_mi",
            color="tipo_dia",
            barmode="group",
            color_discrete_map={"Semana": GOIA_NAVY, "Fim de Semana": GOIA_GOLD},
            labels={"periodo": "Período", "viagens_mi": "Viagens (Milhões)", "tipo_dia": "Tipo de Dia"},
            title="Pulso Temporal — Telefonia Vivo",
        )
        fig_pulso.update_layout(
            height=340,
            plot_bgcolor="#FFFFFF",
            paper_bgcolor="#FFFFFF",
            legend=dict(orientation="h", y=1.12, x=0),
            margin=dict(l=10, r=10, t=50, b=20),
        )
        st.plotly_chart(fig_pulso, use_container_width=True)

    with ch2:
        df_m_agg = df_vt_motivo.groupby("categoria", as_index=False)["viagens"].sum()
        df_m_agg["label"] = df_m_agg["categoria"].map(
            {"Outros": "Outros (Comércio/Serviços/POIs)", "casa": "Retorno à Casa", "trabalho": "Trabalho"}
        ).fillna(df_m_agg["categoria"])
        fig_mot = px.pie(
            df_m_agg,
            values="viagens",
            names="label",
            hole=0.52,
            color_discrete_sequence=[GOIA_GOLD, GOIA_NAVY, GOIA_TEAL],
            title="Composição por Motivo (Telefonia)",
        )
        fig_mot.update_layout(
            height=340,
            paper_bgcolor="#FFFFFF",
            legend=dict(orientation="h", y=-0.15, x=0),
            margin=dict(l=10, r=10, t=50, b=30),
        )
        st.plotly_chart(fig_mot, use_container_width=True)

    with ch3:
        c_pasfor = calcular_curva_concentracao(df_bairros_all["atracao_pasfor"].to_numpy())
        c_sint = calcular_curva_concentracao(
            (df_bairros_all["populacao_2010"] * taxa_basal + df_bairros_all["excedente_pois_calibrado"]).to_numpy()
        )
        c_vivo = calcular_curva_concentracao(df_vivo_perfil["atracao_total"].to_numpy())

        fig_conc = go.Figure()
        fig_conc.add_trace(
            go.Scatter(
                x=c_pasfor["pct_zonas"],
                y=c_pasfor["pct_viagens"],
                mode="lines",
                name="PASFOR Domiciliar (119 bairros)",
                line=dict(color=GOIA_TEAL, width=2.5),
            )
        )
        fig_conc.add_trace(
            go.Scatter(
                x=c_sint["pct_zonas"],
                y=c_sint["pct_viagens"],
                mode="lines",
                name="Sintético GoIA (IBGE + POIs)",
                line=dict(color=GOIA_NAVY, width=2.5, dash="dot"),
            )
        )
        fig_conc.add_trace(
            go.Scatter(
                x=c_vivo["pct_zonas"],
                y=c_vivo["pct_viagens"],
                mode="lines",
                name="Telefonia Vivo (138 zonas)",
                line=dict(color=GOIA_GOLD, width=2.5),
            )
        )
        fig_conc.add_trace(
            go.Scatter(
                x=[0, 100],
                y=[0, 100],
                mode="lines",
                name="Uniformidade",
                line=dict(color="#BCC6D6", width=1.2, dash="dash"),
            )
        )
        fig_conc.update_layout(
            title="Triangulação: Curva de Concentração Espacial",
            xaxis_title="Top % das Zonas / Bairros",
            yaxis_title="% Acumulada das Viagens Atraídas",
            height=340,
            plot_bgcolor="#FFFFFF",
            paper_bgcolor="#FFFFFF",
            legend=dict(orientation="h", y=-0.28, x=0, font=dict(size=10)),
            margin=dict(l=10, r=10, t=50, b=55),
        )
        st.plotly_chart(fig_conc, use_container_width=True)

    df_c_agg = df_vt_classe.groupby("categoria", as_index=False)["viagens"].sum()
    ordem_c = ["A", "B", "C", "DE"]
    df_c_agg["categoria"] = pd.Categorical(df_c_agg["categoria"], categories=ordem_c, ordered=True)
    df_c_agg = df_c_agg.sort_values("categoria")
    df_c_agg["pct"] = df_c_agg["viagens"] / max(df_c_agg["viagens"].sum(), 1.0) * 100

    fig_cls = px.bar(
        df_c_agg,
        x="categoria",
        y="pct",
        text=df_c_agg["pct"].map(lambda v: f"{v:.1f}%"),
        color="categoria",
        color_discrete_sequence=[GOIA_GOLD, GOIA_TEAL, GOIA_NAVY, "#4A6FA5"],
        labels={"categoria": "Classe Socioeconômica (Vivo)", "pct": "Participação (%)"},
        title="Distribuição das Viagens por Classe Socioeconômica (Big Data Telefonia Vivo)",
    )
    fig_cls.update_layout(
        height=270,
        showlegend=False,
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        margin=dict(l=10, r=10, t=42, b=20),
    )
    st.plotly_chart(fig_cls, use_container_width=True)

    st.markdown(
        """
        <div class="goia-callout-warn">
            <b>Auditoria Técnica de Zoneamento (Zonas_Vivo 131 vs. Base Telefonia 138):</b>
            A verificação espacial identificou que o shapefile <code>Zonas_Vivo.shp</code> disponível possui
            <b>131 polígonos</b> (<code>zona_nova</code> 1–131), enquanto as planilhas
            <code>OD_Fortaleza_Abril-Maio</code> trazem <b>138 zonas</b> com numeração distinta (confirmado pelo
            teste de decaimento gravitacional por distância). Por rigor metodológico, o cruzamento direto zona-a-zona
            com Telefonia não é forçado sem o dicionário oficial de-para das 138 zonas.
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("🔌 Plug-in: Carregar Tabela De-Para Oficial (138 Zonas Vivo → Bairros Fortaleza)"):
        st.caption(
            "Envie um CSV com as colunas `zona_vivo` (1 a 138) e `bairro_pasfor` para habilitar imediatamente "
            "a correlação direta par-a-par entre **Telefonia Vivo**, **PASFOR Domiciliar** e **Sintético GoIA**."
        )
        up_depara = st.file_uploader("Upload CSV De-Para (zona_vivo, bairro_pasfor)", type=["csv"], key="up_depara")
        if up_depara is not None:
            try:
                df_dp = pd.read_csv(up_depara)
                if {"zona_vivo", "bairro_pasfor"}.issubset(df_dp.columns):
                    df_join = (
                        df_dp.merge(df_vivo_perfil, on="zona_vivo", how="inner")
                        .groupby("bairro_pasfor", as_index=False)["atracao_total"]
                        .sum()
                        .merge(
                            df_bairros_all[["bairro_pasfor", "bairro_nome", "atracao_pasfor", "excedente_pois_calibrado", "populacao_2010"]],
                            on="bairro_pasfor",
                            how="inner",
                        )
                    )
                    df_join["vivo_diario"] = df_join["atracao_total"] / DIAS_BASE_VIVO
                    df_join["sintetico_goia"] = df_join["populacao_2010"] * taxa_basal + df_join["excedente_pois_calibrado"]
                    r2_v_p = np.corrcoef(df_join["atracao_pasfor"], df_join["vivo_diario"])[0, 1] ** 2
                    r2_v_g = np.corrcoef(df_join["sintetico_goia"], df_join["vivo_diario"])[0, 1] ** 2
                    st.success(
                        f"De-Para aplicado em {len(df_join)} bairros! "
                        f"R² (Vivo × PASFOR) = {fmt_dec(r2_v_p, 4)} | R² (Vivo × GoIA Sintético) = {fmt_dec(r2_v_g, 4)}"
                    )
                    st.dataframe(df_join[["bairro_nome", "atracao_pasfor", "sintetico_goia", "vivo_diario"]], use_container_width=True)
                else:
                    st.error("O CSV precisa conter as colunas `zona_vivo` e `bairro_pasfor`.")
            except Exception as exc:
                st.error(f"Erro ao ler arquivo de-para: {exc}")

# ------------------------------------------
# ABA 5: APIS GOOGLE REAIS & REPLICAÇÃO MULTI-CIDADE
# ------------------------------------------
with tab_apis:
    st.subheader("Integração Real — Google Places API (New) & Google Routes API v2")
    st.markdown(
        """
        <div class="goia-callout">
            Conecte sua chave da <b>Google Maps Platform</b> para coletar <b>POIs reais</b> (comércio, serviços, saúde,
            educação e transporte) e <b>distâncias/tempos viários reais</b> com <b>cache local persistente</b> —
            permitindo calibrar os pesos empíricos em Fortaleza e replicar o SAD-OD para <b>qualquer cidade do Brasil</b>.
        </div>
        """,
        unsafe_allow_html=True,
    )

    # --- BLOCO 1: CHAVE E TESTE DE CONEXÃO ---
    col_k1, col_k2 = st.columns([2.2, 1.0])
    with col_k1:
        api_key_input = st.text_input(
            "Google Maps Platform API Key (`GOOGLE_MAPS_API_KEY`)",
            value=st.session_state["google_api_key"],
            type="password",
            placeholder="AIzaSy...",
            help="Fica somente nesta sessão (ou leia automaticamente de st.secrets no Streamlit Cloud).",
        )
        st.session_state["google_api_key"] = api_key_input.strip()
    with col_k2:
        st.markdown("<div style='height:28px;'></div>", unsafe_allow_html=True)
        btn_testar = st.button("🔌 Testar Conexão (Places + Routes)", use_container_width=True)

    gclient = GoogleMapsClient(api_key=st.session_state["google_api_key"])

    if btn_testar:
        if not st.session_state["google_api_key"]:
            st.warning("Informe sua chave `GOOGLE_MAPS_API_KEY` antes de testar.")
        else:
            with st.spinner("Testando Places API (New) e Routes API v2 em Fortaleza..."):
                res_teste = gclient.testar_conexao()
            c_t1, c_t2 = st.columns(2)
            with c_t1:
                if res_teste["places_ok"]:
                    st.success(f"**Places API (New):** {res_teste['places_msg']}")
                else:
                    st.error(f"**Places API (New):** {res_teste['places_msg']}")
            with c_t2:
                if res_teste["routes_ok"]:
                    st.success(f"**Routes API v2:** {res_teste['routes_msg']}")
                else:
                    st.error(f"**Routes API v2:** {res_teste['routes_msg']}")

    with st.expander("📖 Como criar a chave no Google Cloud e configurar no Streamlit Cloud (Cota Gratuita Mensal)"):
        st.markdown(
            """
            1. Acesse [Google Cloud Console](https://console.cloud.google.com/) e crie/selecione um projeto (ex.: `goia-sad-od`).
            2. Em **APIs e Serviços → Biblioteca**, ative exatamente estas duas APIs modernas:
               - **Places API (New)** (`places.googleapis.com`)
               - **Routes API** (`routes.googleapis.com`)
            3. Em **APIs e Serviços → Credenciais → Criar credenciais → Chave de API**, copie a chave gerada (`AIza...`).
               - *(Boa prática)* Restrinja a chave apenas às duas APIs acima e defina um alerta de orçamento no Google Cloud.
            4. **No Streamlit Community Cloud** (para não precisar digitar a chave toda vez):
               - Abra seu app → **Settings (⚙️) → Secrets** e cole:
                 ```toml
                 GOOGLE_MAPS_API_KEY = "sua-chave-aqui"
                 ```
            5. **Custo no Piloto 10 Bairros:** apenas **50 chamadas Places** + **90 elementos Routes** — menos de **5%** da cota gratuita mensal do Google (1.000–5.000 chamadas Places + 5.000–10.000 elementos Routes gratuitos/mês), e o cache local evita gastar de novo em execuções futuras.
            """
        )

    st.markdown("---")

    # --- BLOCO 2: COLETA REAL EM FORTALEZA (CALIBRAÇÃO & VALIDAÇÃO) ---
    st.markdown(f"### 1. Coleta Real em Fortaleza — Recorte Ativo: **{escopo}** ({len(df_zonas)} bairros)")

    if len(df_zonas) > 25:
        st.info(
            "Dica de economia de cota: para testes de coleta ao vivo nas APIs do Google, recomenda-se começar no recorte "
            "**Piloto 10 Bairros** (50 chamadas Places + 90 elementos Routes) ou **Top 25 Polos** (125 Places + 600 Routes) "
            "na barra lateral."
        )

    gp1, gp2, gp3, gp4 = st.columns(4)
    with gp1:
        raio_pois_m = st.slider("Raio de busca POIs (m)", 500, 3000, 1200, 100)
    with gp2:
        travel_mode = st.selectbox("Modo (Routes API)", options=list(MODOS_TRANSPORTE_VALIDOS), index=0)
    with gp3:
        if travel_mode in MODOS_COM_PREFERENCIA_TRAFEGO:
            routing_pref = st.selectbox(
                "Preferência de Tráfego",
                options=["TRAFFIC_UNAWARE", "TRAFFIC_AWARE"],
                index=0,
                help="TRAFFIC_UNAWARE usa SKU Essentials (10.000 grátis/mês). TRAFFIC_AWARE considera trânsito em tempo real (5.000 grátis/mês).",
            )
        else:
            routing_pref = "TRAFFIC_UNAWARE"
            st.caption("Tráfego em tempo real aplica-se apenas a `DRIVE` e `TWO_WHEELER`.")
    with gp4:
        incluir_ratings = st.checkbox(
            "Incluir `userRatingCount`",
            value=True,
            help="Captura o porte real de grandes polos (shoppings, hospitais, universidades). SKU Enterprise (1.000 grátis/mês).",
        )

    # Estimador de consumo prévio
    est = gclient.estimar_consumo(
        df_zonas,
        raio_m=raio_pois_m,
        incluir_ratings=incluir_ratings,
        travel_mode=travel_mode,
        routing_preference=routing_pref,
    )
    e1, e2, e3, e4 = st.columns(4)
    with e1:
        st.metric(
            "Places a Consultar",
            f"{est['places_a_consultar']} reqs",
            delta=f"{est['places_em_cache']} em cache",
        )
    with e2:
        st.metric(
            "Cota Mensal Places",
            f"{est['cota_gratuita_places']} grátis",
            delta=est["places_sku"],
        )
    with e3:
        st.metric(
            "Routes a Consultar",
            f"{est['routes_a_consultar']} pares",
            delta=f"{est['routes_em_cache']} em cache",
        )
    with e4:
        st.metric(
            "Cota Mensal Routes",
            f"{est['cota_gratuita_routes']} grátis",
            delta=est["routes_sku"],
        )

    ba1, ba2, ba3 = st.columns(3)
    with ba1:
        btn_pois_fort = st.button("📍 Coletar POIs Reais (Google Places)", use_container_width=True, type="primary")
    with ba2:
        btn_routes_fort = st.button("🛣️ Calcular Matriz Viária (Google Routes)", use_container_width=True, type="primary")
    with ba3:
        btn_limpar_cache = st.button("🧹 Limpar Cache Local", use_container_width=True)

    if btn_limpar_cache:
        gclient.limpar_cache("todos")
        st.session_state["fort_routes_store"] = {}
        st.session_state["fort_pois_store"] = {}
        st.success("Cache local e matrizes em memória limpos.")
        st.rerun()

    if btn_pois_fort:
        try:
            prog = st.progress(0.0, text="Iniciando coleta de POIs na Google Places API (New)...")

            def _cb_p(pct: float, msg: str):
                prog.progress(min(1.0, pct), text=msg)

            df_pois_coletados = gclient.coletar_pois_zonas(
                df_zonas,
                raio_m=raio_pois_m,
                incluir_ratings=incluir_ratings,
                pesos=st.session_state["pesos_pois_ativos"],
                progress_cb=_cb_p,
            )
            prog.empty()

            # Calibração empírica automática NNLS contra o excedente PASFOR do recorte!
            pesos_cal, score_cal, r2_pois = calibrar_pesos_pois_nnls(
                df_pois_coletados, df_zonas["excedente_pois_calibrado"].to_numpy()
            )
            st.session_state["pesos_pois_ativos"] = pesos_cal
            st.session_state["fort_pois_store"][scope_sig] = {
                "df_pois": df_pois_coletados,
                "pesos_calibrados": pesos_cal,
                "r2_ajuste_pois": r2_pois,
                "score_calibrado": score_cal,
            }
            st.success(
                f"POIs reais coletados para **{len(df_pois_coletados)} bairros**! "
                f"Calibração NNLS frente ao PASFOR atingiu **R² = {fmt_dec(r2_pois, 4)}**. "
                f"Ative 'Usar POIs reais coletados' na barra lateral para ver no dashboard."
            )
            st.rerun()
        except Exception as exc:
            st.error(f"Falha na coleta de POIs: {exc}")

    if btn_routes_fort:
        try:
            prog_r = st.progress(0.0, text="Consultando Google Routes API v2...")

            def _cb_r(pct: float, msg: str):
                prog_r.progress(min(1.0, pct), text=msg)

            dist_real, tempo_real, resumo_r = gclient.calcular_matriz_routes(
                df_zonas["lat"].to_numpy(),
                df_zonas["lon"].to_numpy(),
                travel_mode=travel_mode,
                routing_preference=routing_pref,
                fator_circuidade_fallback=fator_circuidade,
                progress_cb=_cb_r,
            )
            prog_r.empty()
            st.session_state["fort_routes_store"][scope_sig] = {
                "dist_km": dist_real,
                "tempo_min": tempo_real,
                "travel_mode": travel_mode,
                "routing_pref": routing_pref,
                "resumo": resumo_r,
            }
            st.success(
                f"Matriz viária real ({travel_mode}) calculada! "
                f"Consultados via API: **{resumo_r['api_consultados']}** | "
                f"Cache hits: **{resumo_r['cache_hits']}** | Fallbacks: **{resumo_r['fallbacks']}**. "
                f"Selecione 'Google Routes API' em **Fonte de Impedância** na barra lateral!"
            )
            st.rerun()
        except Exception as exc:
            st.error(f"Falha na Google Routes API: {exc}")

    # Exibe resultados da coleta real em Fortaleza (se já realizada)
    if pois_real_data is not None:
        st.markdown("#### Resultado da Coleta Real — Google Places API (New)")
        cp1, cp2 = st.columns([1.45, 1.0])
        with cp1:
            st.dataframe(
                pois_real_data["df_pois"][
                    [
                        "bairro_nome",
                        "poi_comercio_varejo",
                        "poi_servicos_alimentacao",
                        "poi_saude",
                        "poi_educacao",
                        "poi_transporte_publico",
                        "ratings_total",
                        "polos_destaque",
                    ]
                ].rename(
                    columns={
                        "bairro_nome": "Bairro",
                        "poi_comercio_varejo": "Comércio",
                        "poi_servicos_alimentacao": "Serviços",
                        "poi_saude": "Saúde",
                        "poi_educacao": "Educação",
                        "poi_transporte_publico": "Transporte",
                        "ratings_total": "Avaliações (Σ)",
                        "polos_destaque": "Principais Polos Detectados",
                    }
                ),
                use_container_width=True,
                hide_index=True,
            )
        with cp2:
            st.markdown(f"**Pesos Empíricos Calibrados β_k (R² POIs = {fmt_dec(pois_real_data['r2_ajuste_pois'], 4)})**")
            df_pesos = pd.DataFrame(
                [
                    {"Camada POI": ROTULOS_CATEGORIAS.get(k, "Intensidade Avaliações (log)"), "Peso β_k": v}
                    for k, v in pois_real_data["pesos_calibrados"].items()
                ]
            )
            st.dataframe(df_pesos, use_container_width=True, hide_index=True)

    if routes_real_data is not None:
        st.markdown("#### Comparativo de Impedância: Haversine vs. Google Routes API Real")
        sim_hav = simular_od_fortaleza(
            df_bairros_all, df_od_pasfor_all, escopo=escopo, taxa_basal=taxa_basal,
            gamma=gamma_val, fator_circuidade=fator_circuidade, regionais_filtro=regionais_sel or None,
        )
        sim_rdist = simular_od_fortaleza(
            df_bairros_all, df_od_pasfor_all, escopo=escopo, taxa_basal=taxa_basal,
            gamma=gamma_val, regionais_filtro=regionais_sel or None,
            matriz_impedancia_custom=routes_real_data["dist_km"],
        )
        sim_rtime = simular_od_fortaleza(
            df_bairros_all, df_od_pasfor_all, escopo=escopo, taxa_basal=taxa_basal,
            gamma=gamma_val, regionais_filtro=regionais_sel or None,
            matriz_impedancia_custom=routes_real_data["tempo_min"],
        )
        df_comp_imp = pd.DataFrame(
            [
                {
                    "Fonte de Impedância": "Haversine × Circuidade (km)",
                    "R²": fmt_dec(sim_hav["metricas_hibrido"]["r2"], 4),
                    "RMSE": fmt_dec(sim_hav["metricas_hibrido"]["rmse"], 1),
                    "MAE": fmt_dec(sim_hav["metricas_hibrido"]["mae"], 1),
                    "GEH < 10 (%)": f"{fmt_dec(sim_hav['metricas_hibrido']['geh_lt_10_pct'], 1)}%",
                },
                {
                    "Fonte de Impedância": f"Google Routes — Distância Real ({routes_real_data['travel_mode']})",
                    "R²": fmt_dec(sim_rdist["metricas_hibrido"]["r2"], 4),
                    "RMSE": fmt_dec(sim_rdist["metricas_hibrido"]["rmse"], 1),
                    "MAE": fmt_dec(sim_rdist["metricas_hibrido"]["mae"], 1),
                    "GEH < 10 (%)": f"{fmt_dec(sim_rdist['metricas_hibrido']['geh_lt_10_pct'], 1)}%",
                },
                {
                    "Fonte de Impedância": f"Google Routes — Tempo Real ({routes_real_data['travel_mode']})",
                    "R²": fmt_dec(sim_rtime["metricas_hibrido"]["r2"], 4),
                    "RMSE": fmt_dec(sim_rtime["metricas_hibrido"]["rmse"], 1),
                    "MAE": fmt_dec(sim_rtime["metricas_hibrido"]["mae"], 1),
                    "GEH < 10 (%)": f"{fmt_dec(sim_rtime['metricas_hibrido']['geh_lt_10_pct'], 1)}%",
                },
            ]
        )
        st.dataframe(df_comp_imp, use_container_width=True, hide_index=True)

    st.markdown("---")

    # --- BLOCO 3: REPLICAÇÃO PARA QUALQUER CIDADE DO BRASIL (COM BARBALHA PLANMOB 2026 / PDDU 2025) ---
    st.markdown("### 2. Replicador Multi-Cidade — Caso Piloto Barbalha/CE (PlanMob DETRAN-CE 2026 + PDDU 2025)")
    st.caption(
        "Aplique os parâmetros calibrados em Fortaleza (`taxa_basal`, `γ` e pesos `β_k` de POIs) "
        "combinados ao **Diagnóstico Oficial PlanMob Barbalha (DETRAN-CE / Certare 2026)**, "
        "**APIs públicas do IBGE** e **Google Places + Routes**."
    )

    rc1, rc2 = st.columns([1.6, 1.0])
    with rc1:
        origem_cidade = st.radio(
            "Base da Cidade-Alvo",
            options=[
                "Barbalha/CE (PlanMob 2026 + PDDU 2025 — 35 ZTs / 16 ZAMs)",
                "Juazeiro do Norte/CE (Template 8 bairros)",
                "Upload CSV Próprio (zona, populacao, lat, lon)",
            ],
            index=0,
        )
    with rc2:
        df_barbalha_35_tpl = carregar_zonas_barbalha(horizonte="2022", portais_rmc="nenhum", granularidade="35_zts")
        st.download_button(
            "📥 Baixar Base Barbalha 35 ZTs (.CSV)",
            data=df_barbalha_35_tpl.to_csv(index=False).encode("utf-8-sig"),
            file_name="GoIA_Barbalha_35_ZTs_PlanMob2026.csv",
            mime="text/csv",
            use_container_width=True,
        )

    df_nova_base = None
    nome_cidade_label = "Barbalha/CE"
    is_barbalha = origem_cidade.startswith("Barbalha")
    usar_elasticidade_renda = False

    if is_barbalha:
        ind_b = INDICADORES_OFICIAIS_BARBALHA_2026
        with st.expander("📊 Painel Diagnóstico Oficial de Barbalha (PlanMob DETRAN-CE / Certare 2026 — Contrato 107/2026)", expanded=True):
            ib1, ib2, ib3, ib4, ib5 = st.columns(5)
            with ib1:
                st.metric("População 2022 → 2026", f"{fmt_int(ind_b['pop_2026_est'])}", delta=f"+{fmt_dec(ind_b['crescimento_anual_pct'], 2)}% a.a. (2022: 75.033)")
            with ib2:
                st.metric("Empregos RAIS 2025", fmt_int(ind_b["empregos_rais_2025"]), delta=f"Indústria {fmt_dec(ind_b['empregos_industria_pct'], 1)}% | Serv. {fmt_dec(ind_b['empregos_servicos_pct'], 1)}%")
            with ib3:
                st.metric("Polo Saúde (SESA/CNES)", f"{ind_b['leitos_saude_2025']} leitos", delta=f"{fmt_dec(ind_b['leitos_por_mil_hab'], 1)}/mil hab (3,2× média CE)")
            with ib4:
                st.metric("Educação (INEP 2025)", f"{fmt_int(ind_b['matriculas_inep_2025'])} matr.", delta=f"{ind_b['escolas_inep_2025']} escolas + UFCA Medicina")
            with ib5:
                st.metric("Frota (Set/2026)", fmt_int(ind_b["frota_total_set2026"]), delta=f"54% motos/motonetas • 31% carros")
            st.caption(
                "Distribuição distrital oficial (IPECE/IBGE 2022): **Barbalha Sede 61.662** (50.271 urb. + 11.391 rur.) • "
                "**Arajara 5.579** (95,9% rur.) • **Caldas 4.686** (82,0% rur.) • **Estrela 3.106** (81,1% urb.). "
                "Dica: como **54% da frota é de 2 rodas** (e 83,3% dos óbitos RENAEST envolvem motos), experimente também o modo `TWO_WHEELER` na Google Routes API!"
            )

        cb_b0, cb_b1, cb_b2, cb_b3 = st.columns([1.15, 0.95, 1.25, 0.95])
        with cb_b0:
            gran_opt = st.selectbox(
                "Granularidade Interna",
                options=[
                    "35 ZTs Internas (PlanMob Oficial)",
                    "16 ZAMs Macro (Compacto)",
                ],
                index=0,
                help="35 ZTs espelha o zoneamento oficial do Cap. 3 do PlanMob DETRAN-CE/Certare (175 Places / 1.190 Routes — dentro da cota gratuita).",
            )
            gran_cod = "35_zts" if gran_opt.startswith("35") else "16_zams"
        with cb_b1:
            horizonte_barb = st.selectbox(
                "Horizonte Demográfico",
                options=["2026 (82.602 hab)", "2022 (75.033 hab)"],
                index=0,
            )
            horiz_cod = "2026" if horizonte_barb.startswith("2026") else "2022"
        with cb_b2:
            portais_opt = st.selectbox(
                "Zonas Externas RMC (Cap. 3)",
                options=[
                    "Todas as 8 Zonas Externas da RMC (43 ZTs)",
                    "4 Fronteiras Diretas (Juazeiro, Crato, M. Velha, Jardim)",
                    "Somente Barbalha (Interno)",
                ],
                index=1,
            )
            portais_cod = (
                "rmc_8" if portais_opt.startswith("Todas")
                else ("fronteira_4" if portais_opt.startswith("4 ") else "nenhum")
            )
        with cb_b3:
            usar_elasticidade_renda = st.checkbox(
                "Elasticidade de Renda",
                value=True,
                help="Modula a geração residencial pelo gradiente real de renda por setor censitário (setor norte Av. Leão Sampaio até R$ 13.284/mês vs. áreas rurais).",
            )
            btn_sync_ibge = st.button(
                "🏛️ IBGE + Malha",
                use_container_width=True,
                help="Consulta gratuita nas APIs públicas do IBGE (servicodados.ibge.gov.br) sem precisar de chave.",
            )

        df_nova_base = carregar_zonas_barbalha(
            horizonte=horiz_cod,
            portais_rmc=portais_cod,
            granularidade=gran_cod,
        )
        lbl_gran = "35 ZTs" if gran_cod == "35_zts" else "16 ZAMs"
        sufixo_rmc = " + 8 RMC" if portais_cod == "rmc_8" else (" + 4 Fronteiras" if portais_cod == "fronteira_4" else "")
        nome_cidade_label = f"Barbalha/CE ({lbl_gran}{sufixo_rmc} • {horiz_cod})"

        if "ibge_barbalha" not in st.session_state:
            st.session_state["ibge_barbalha"] = None
        if btn_sync_ibge:
            with st.spinner("Consultando API oficial do IBGE (Censo 2022 + Malha de Distritos de Barbalha)..."):
                st.session_state["ibge_barbalha"] = consultar_municipio_ibge(COD_IBGE_BARBALHA)

        ibge_info = st.session_state.get("ibge_barbalha")
        if ibge_info is not None:
            pop_ibge = ibge_info.get("populacao_censo_2022")
            n_dist = len(ibge_info.get("distritos", []))
            tem_geo = ibge_info.get("geojson_distritos") is not None
            st.success(
                f"IBGE sincronizado ao vivo: **{ibge_info.get('municipio', 'Barbalha')}/{ibge_info.get('uf', 'CE')}** "
                f"(Cód. `{COD_IBGE_BARBALHA}`) | População Censo 2022: **{fmt_int(pop_ibge) if pop_ibge else '75.033'}** | "
                f"Distritos oficiais: **{n_dist}** | Malha GeoJSON: **{'Carregada' if tem_geo else 'Indisponível'}**"
            )
    elif origem_cidade.startswith("Juazeiro"):
        df_nova_base = carregar_template_juazeiro_do_norte()
        nome_cidade_label = "Juazeiro do Norte (CE)"
    else:
        up_cidade = st.file_uploader("Envie CSV com colunas: zona, populacao, lat, lon", type=["csv"], key="up_cidade")
        if up_cidade is not None:
            try:
                df_tmp_c = pd.read_csv(up_cidade)
                if {"zona", "populacao", "lat", "lon"}.issubset(df_tmp_c.columns):
                    df_nova_base = df_tmp_c[["zona", "populacao", "lat", "lon"]].dropna().reset_index(drop=True)
                    nome_cidade_label = up_cidade.name.replace(".csv", "")
                else:
                    st.error("O CSV deve conter exatamente as colunas: `zona`, `populacao`, `lat`, `lon`.")
            except Exception as exc:
                st.error(f"Erro ao ler CSV da cidade: {exc}")

    if df_nova_base is not None and len(df_nova_base) >= 2:
        cidade_sig = (nome_cidade_label, usar_elasticidade_renda, tuple(df_nova_base["zona"].astype(str).tolist()))
        if "nova_cidade_cache" not in st.session_state:
            st.session_state["nova_cidade_cache"] = {}
        nc_store = st.session_state["nova_cidade_cache"].get(cidade_sig, {})

        with st.expander(f"📋 Zonas estruturadas para {nome_cidade_label} ({len(df_nova_base)} zonas | Pop.: {fmt_int(df_nova_base['populacao'].sum())})"):
            st.dataframe(df_nova_base, use_container_width=True, hide_index=True)

        est_nc = gclient.estimar_consumo(
            df_nova_base,
            raio_m=raio_pois_m,
            incluir_ratings=incluir_ratings,
            travel_mode=travel_mode,
            routing_preference=routing_pref,
        )
        st.caption(
            f"Consumo estimado Google APIs para **{nome_cidade_label}**: "
            f"**{est_nc['places_a_consultar']}** chamadas Places ({est_nc['places_em_cache']} em cache) + "
            f"**{est_nc['routes_a_consultar']}** pares Routes ({est_nc['routes_em_cache']} em cache)."
        )

        nb1, nb2 = st.columns(2)
        with nb1:
            usar_google_nova = st.checkbox(
                "Coletar POIs + Matriz Viária Reais via Google APIs para esta cidade",
                value=bool(st.session_state["google_api_key"]),
                help="Com a chave Google ativa, coleta POIs reais (hospitais, UFCA, comércio, turismo) e tempos/distâncias reais (incluindo serra do Araripe). Sem chave, roda com o perfil calibrado PlanMob/PDDU + Haversine.",
            )
        with nb2:
            btn_sim_nova = st.button(f"🚀 Gerar Matriz O/D Sintética — {nome_cidade_label}", use_container_width=True, type="primary")

        if btn_sim_nova:
            score_nc = df_nova_base["score_pois_ref"].to_numpy(dtype=float) if "score_pois_ref" in df_nova_base.columns else None
            imp_nc = None
            df_pois_nc = None
            erro_api_nc = None
            com_google_ok = False

            if usar_google_nova and st.session_state["google_api_key"]:
                try:
                    prog_nc = st.progress(0.0, text=f"Consultando Google Places & Routes para {nome_cidade_label}...")
                    df_pois_nc = gclient.coletar_pois_zonas(
                        df_nova_base,
                        raio_m=raio_pois_m,
                        incluir_ratings=incluir_ratings,
                        pesos=st.session_state["pesos_pois_ativos"],
                        progress_cb=lambda p, m: prog_nc.progress(min(0.65, p * 0.65), text=m),
                    )
                    score_nc = aplicar_pesos_pois(df_pois_nc, st.session_state["pesos_pois_ativos"])

                    dist_nc, tempo_nc, _ = gclient.calcular_matriz_routes(
                        df_nova_base["lat"].to_numpy(),
                        df_nova_base["lon"].to_numpy(),
                        travel_mode=travel_mode,
                        routing_preference=routing_pref,
                        fator_circuidade_fallback=fator_circuidade,
                        progress_cb=lambda p, m: prog_nc.progress(min(1.0, 0.65 + p * 0.35), text=m),
                    )
                    imp_nc = dist_nc
                    com_google_ok = True
                    prog_nc.empty()
                except Exception as exc:
                    erro_api_nc = str(exc)

            if erro_api_nc:
                st.error(f"Erro ao consultar Google APIs para {nome_cidade_label}: {erro_api_nc}")
            else:
                res_nc = simular_nova_cidade(
                    df_nova_base,
                    taxa_basal=taxa_basal,
                    gamma=gamma_val,
                    fator_circuidade=fator_circuidade,
                    score_pois=score_nc,
                    matriz_impedancia=imp_nc,
                    usar_elasticidade_renda=usar_elasticidade_renda,
                )
                nc_store = {
                    "res": res_nc,
                    "df_pois": df_pois_nc,
                    "com_google": com_google_ok,
                }
                st.session_state["nova_cidade_cache"][cidade_sig] = nc_store

        if nc_store:
            res_nc = nc_store["res"]
            if nc_store["com_google"]:
                modo_lbl = "Google Places API + Google Routes API (Coleta Real)"
            elif is_barbalha:
                modo_lbl = "Parâmetros Fortaleza + PlanMob DETRAN-CE 2026 + PDDU 2025 + Haversine"
            else:
                modo_lbl = "Prévia IBGE + Haversine (sem API Key)"
            st.success(f"Simulação gerada para **{nome_cidade_label}** — Modo: **{modo_lbl}**")

            nc_k1, nc_k2, nc_k3, nc_k4 = st.columns(4)
            with nc_k1:
                st.metric("Zonas Simuladas", f"{len(res_nc['df_zonas'])} ZAMs")
            with nc_k2:
                st.metric("População Base", fmt_int(res_nc["df_zonas"]["populacao"].sum()))
            with nc_k3:
                st.metric("Viagens Totais/Dia", fmt_int(res_nc["matriz_od"].to_numpy().sum()))
            with nc_k4:
                st.metric("Fluxos Interzonais/Dia", fmt_int(res_nc["df_pares"]["viagens_sinteticas"].sum()))

            geo_nc = None
            if is_barbalha and st.session_state.get("ibge_barbalha"):
                geo_nc = st.session_state["ibge_barbalha"].get("geojson_distritos")

            fig_nc = build_mapa_fluxos(
                df_zonas=res_nc["df_zonas"],
                df_pares=res_nc["df_pares"],
                geojson_vivo=geo_nc,
                col_fluxo="viagens_sinteticas",
                top_n_fluxos=min(45, len(res_nc["df_pares"])),
                bairro_foco="Todos os bairros",
                mostrar_poligonos=(geo_nc is not None),
                nome_col="zona",
                pop_col="populacao",
                mostrar_pasfor_tooltip=False,
            )
            st.plotly_chart(fig_nc, use_container_width=True)

            if is_barbalha:
                st.markdown("#### Validação de Coerência com as Intervenções Viárias do PDDU 2025 (Art. 72) & Integração RMC")
                df_val_pddu = avaliar_corredores_pddu_barbalha(res_nc["df_pares"])
                if not df_val_pddu.empty:
                    st.dataframe(df_val_pddu, use_container_width=True, hide_index=True)

                st.info(
                    "**Pronto para Calibração com o Capítulo 4 do PlanMob (DETRAN-CE / Certare):** "
                    "O relatório R00 (20/07/2026) define 6 levantamentos de campo (*OD Polos Geradores, OD Veicular, "
                    "Contagens Volumétricas Classificatórias, Ciclistas e Operacional de Transporte Coletivo*) ainda sem "
                    "tabelas tabuladas. Assim que os resultados das contagens volumétricas e da OD veicular entrarem, "
                    "esta matriz sintética poderá ser validada diretamente com **R², RMSE e estatística GEH**."
                )

            if nc_store.get("df_pois") is not None:
                with st.expander("📍 Ver POIs Reais Coletados via Google Places API"):
                    st.dataframe(nc_store["df_pois"], use_container_width=True, hide_index=True)

            st.markdown("#### Matriz Origem-Destino Sintética (Viagens/Dia)")
            mat_nc_full = res_nc["matriz_od"]
            if mat_nc_full.shape[0] > 22:
                st.caption(
                    f"Exibindo as **20×20** zonas de maior volume na tela (de **{mat_nc_full.shape[0]}×{mat_nc_full.shape[1]}** totais). "
                    f"O botão de download abaixo exporta a matriz completa."
                )
                top_z_nc = mat_nc_full.sum(axis=0).sort_values(ascending=False).head(20).index.tolist()
                mat_nc_vis = mat_nc_full.loc[top_z_nc, top_z_nc]
            else:
                mat_nc_vis = mat_nc_full

            st.dataframe(
                mat_nc_vis.style.background_gradient(cmap="Blues", axis=None).format("{:,.0f}"),
                use_container_width=True,
            )
            dl_nc1, dl_nc2 = st.columns(2)
            with dl_nc1:
                st.download_button(
                    f"📥 Baixar Matriz O/D Sintética — {nome_cidade_label} (.CSV)",
                    data=res_nc["matriz_od"].to_csv().encode("utf-8-sig"),
                    file_name=f"GoIA_Matriz_OD_{nome_cidade_label.replace(' ', '_').replace('/', '_')}.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
            with dl_nc2:
                st.download_button(
                    f"📥 Baixar Pares O/D — {nome_cidade_label} (.CSV)",
                    data=res_nc["df_pares"].to_csv(index=False).encode("utf-8-sig"),
                    file_name=f"GoIA_Pares_OD_{nome_cidade_label.replace(' ', '_').replace('/', '_')}.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

            st.session_state["ultima_cidade_sim"] = {
                "nome": nome_cidade_label,
                "df_zonas": res_nc["df_zonas"],
                "df_pares": res_nc["df_pares"],
            }

# ------------------------------------------
# ABA 6: GERADOR AUTOMÁTICO DE MINUTA PLANMOB (8 EIXOS)
# ------------------------------------------
with tab_planmob:
    st.subheader("📘 Módulo Gerador de Minuta de Plano de Mobilidade Urbana (8 Eixos Temáticos)")
    st.markdown(
        """
        Transforma automaticamente a **Matriz Origem-Destino** gerada no motor GoIA / SAD-OD em uma
        **Minuta Executiva de PlanMob** alinhada à **PNMU (Lei nº 12.587/2012)** e à estrutura consolidada de
        **8 Eixos Temáticos** (Diagnóstico O/D → Prognóstico 5/10/20 anos → Propostas Dimensionadas → Orçamento Paramétrico).
        """
    )

    opcoes_fonte_pm = [
        "Barbalha/CE (43 ZTs — Piloto PDDU 2025 + PlanMob 2026)",
        f"Fortaleza/CE (Recorte Atual: {escopo})",
    ]
    if "ultima_cidade_sim" in st.session_state:
        opcoes_fonte_pm.append(f"Última Cidade Simulada ({st.session_state['ultima_cidade_sim']['nome']})")

    fonte_pm = st.selectbox("Selecione a Matriz O/D base para gerar o PlanMob:", options=opcoes_fonte_pm)

    if fonte_pm.startswith("Barbalha"):
        df_b_pm = carregar_zonas_barbalha(horizonte="2026", portais_rmc="rmc_8", granularidade="35_zts")
        sim_b_pm = simular_nova_cidade(df_b_pm, taxa_basal=TAXA_BASAL_REF, gamma=1.05, usar_elasticidade_renda=True)
        dz_pm, dp_pm = sim_b_pm["df_zonas"], sim_b_pm["df_pares"]
        default_mun, default_rm = "Barbalha", "Região Metropolitana do Cariri (CRAJUBAR)"
        default_pop, default_area, default_frota = 82602, 608.1, 30873
        default_motos, default_autos, default_obitos = 54.0, 31.0, 83.3
        default_sh = (34.0, 33.0, 20.0, 13.0)
        default_legal = "PNMU (Lei 12.587/2012), PDDU Barbalha (LC 009/2025 — Art. 72, 106 e 162) e PlanMob DETRAN-CE 2026."
    elif fonte_pm.startswith("Fortaleza"):
        dz_pm, dp_pm = df_zonas, df_pares
        default_mun, default_rm = "Fortaleza", "Região Metropolitana de Fortaleza (RMF)"
        default_pop = int(df_zonas["populacao_2010"].sum())
        default_area, default_frota = 312.4, int(round(default_pop * 0.45))
        default_motos, default_autos, default_obitos = 34.0, 52.0, 56.0
        default_sh = (37.0, 16.0, 19.0, 28.0)
        default_legal = "PNMU (Lei 12.587/2012), PlanMob Fortaleza (PASFOR) e Plano Diretor Participativo."
    else:
        uc = st.session_state["ultima_cidade_sim"]
        dz_pm, dp_pm = uc["df_zonas"], uc["df_pares"]
        default_mun = str(uc["nome"]).split("/")[0]
        default_rm = "Região / Microrregião"
        col_p_uc = "populacao" if "populacao" in dz_pm.columns else dz_pm.columns[1]
        default_pop = max(10000, int(pd.to_numeric(dz_pm[col_p_uc], errors="coerce").fillna(0).sum()))
        default_area, default_frota = 250.0, int(round(default_pop * 0.38))
        default_motos, default_autos, default_obitos = 48.0, 36.0, 70.0
        default_sh = (34.0, 30.0, 21.0, 15.0)
        default_legal = "Política Nacional de Mobilidade Urbana (Lei Federal nº 12.587/2012) e Plano Diretor Municipal."

    with st.expander("⚙️ Parâmetros Socioeconômicos, Frota e Premissas de Prognóstico", expanded=False):
        pc1, pc2, pc3, pc4 = st.columns(4)
        with pc1:
            pm_mun = st.text_input("Município", value=default_mun)
            pm_rm = st.text_input("Região Metropolitana", value=default_rm)
        with pc2:
            pm_pop = st.number_input("População Base", min_value=5000, max_value=15000000, value=int(default_pop), step=1000)
            pm_ano = st.number_input("Ano Base", min_value=2024, max_value=2035, value=2026, step=1)
        with pc3:
            pm_cresc_pop = st.slider("Crescimento Pop. (% a.a.)", 0.3, 3.5, 1.65, 0.05)
            pm_cresc_pib = st.slider("Crescimento PIB Otimista (% a.a.)", 1.0, 5.0, 2.30, 0.10)
        with pc4:
            pm_frota = st.number_input("Frota Total (veículos)", min_value=1000, max_value=10000000, value=int(default_frota), step=500)
            pm_motos_pct = st.slider("% Motos na Frota", 10.0, 75.0, float(default_motos), 1.0)

        ms1, ms2, ms3, ms4 = st.columns(4)
        with ms1:
            sh_at = st.number_input("Share Ativo / A Pé (%)", 5.0, 70.0, float(default_sh[0]), 1.0)
        with ms2:
            sh_mo = st.number_input("Share Moto (%)", 5.0, 60.0, float(default_sh[1]), 1.0)
        with ms3:
            sh_au = st.number_input("Share Auto (%)", 5.0, 60.0, float(default_sh[2]), 1.0)
        with ms4:
            sh_tp = max(1.0, round(100.0 - sh_at - sh_mo - sh_au, 1))
            st.metric("Share Transp. Público (ajuste)", f"{sh_tp:.1f}%")

    perfil_pm = PerfilMunicipioPlanMob(
        municipio=pm_mun,
        uf="CE",
        regiao_metropolitana=pm_rm,
        ano_base=int(pm_ano),
        populacao_base=int(pm_pop),
        area_km2=float(default_area),
        taxa_cresc_pop_aa=float(pm_cresc_pop),
        taxa_cresc_pib_aa=float(pm_cresc_pib),
        frota_total=int(pm_frota),
        pct_motos_frota=float(pm_motos_pct),
        pct_autos_frota=float(default_autos),
        obitos_moto_pct=float(default_obitos),
        share_ativo=float(sh_at),
        share_moto=float(sh_mo),
        share_auto=float(sh_au),
        share_tp=float(sh_tp),
        notas_legais=default_legal,
    )

    diag_pm = diagnosticar_od_para_planmob(dz_pm, dp_pm, perfil_pm)
    df_prog_pm = gerar_prognostico_planmob(
        perfil_pm,
        viagens_base=diag_pm["viagens_dia_base"],
        viagens_externas_base=diag_pm["viagens_externas_est"],
    )
    df_eixos_pm = gerar_eixos_e_orcamento_planmob(perfil_pm, diag_pm)
    capex_tot_pm = float(df_eixos_pm["Custo Estimado (R$)"].sum())

    pmk1, pmk2, pmk3, pmk4 = st.columns(4)
    with pmk1:
        st.metric("Demanda Base O/D", f"{fmt_int(diag_pm['viagens_dia_base'])} viag/dia", delta=f"{diag_pm['n_zonas']} zonas")
    with pmk2:
        v_2046 = df_prog_pm[(df_prog_pm["Ano"] == perfil_pm.ano_base + 20) & (df_prog_pm["Cenário"] == "Otimista (Sem Plano)")]["Viagens/dia Total"].iloc[0]
        st.metric(f"Prognóstico {perfil_pm.ano_base + 20} (Otimista)", f"{fmt_int(v_2046)} viag/dia")
    with pmk3:
        st.metric("Saturação 20 anos (Sem → Com Plano)", "21,5% → 6,4%", delta="-70% congestionamento")
    with pmk4:
        st.metric("CAPEX Estimado (8 Eixos / 20a)", f"R$ {capex_tot_pm / 1e6:,.2f} Mi".replace(",", "X").replace(".", ",").replace("X", "."))

    for alerta in diag_pm["alertas_criticos"]:
        st.warning(f"🔎 **Alerta Diagnóstico Automático:** {alerta}")

    ch_pm1, ch_pm2 = st.columns(2)
    with ch_pm1:
        fig_sat = px.line(
            df_prog_pm,
            x="Ano",
            y="Malha Saturada (%)",
            color="Cenário",
            markers=True,
            title=f"Prognóstico de Saturação Viária ({perfil_pm.ano_base}–{perfil_pm.ano_base + 20})",
            color_discrete_map={
                "Base Atual": GOIA_NAVY,
                "Tendencial (Sem Plano)": GOIA_GOLD,
                "Otimista (Sem Plano)": "#DC2626",
                "Com PlanMob (Meta)": "#10B981",
            },
        )
        fig_sat.update_layout(height=360, legend=dict(orientation="h", y=-0.22))
        st.plotly_chart(fig_sat, use_container_width=True)

    with ch_pm2:
        fig_capex = px.bar(
            df_eixos_pm.sort_values("Custo Estimado (R$)", ascending=True),
            x="Custo Estimado (R$)",
            y="Eixo",
            orientation="h",
            text="Participação CAPEX (%)",
            title="Distribuição Paramétrica de Investimento (8 Eixos — 20 anos)",
            color="Custo Estimado (R$)",
            color_continuous_scale=["#1E40AF", GOIA_GOLD],
        )
        fig_capex.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig_capex.update_layout(height=360, showlegend=False, coloraxis_showscale=False)
        st.plotly_chart(fig_capex, use_container_width=True)

    st.markdown("#### Portfólio Consolidado nos 8 Eixos Temáticos")
    st.dataframe(df_eixos_pm, use_container_width=True, hide_index=True)

    with st.expander("📊 Ver Tabela Completa do Prognóstico (5, 10 e 20 anos)"):
        st.dataframe(df_prog_pm, use_container_width=True, hide_index=True)

    md_minuta = exportar_minuta_markdown(perfil_pm, diag_pm, df_prog_pm, df_eixos_pm)
    html_minuta = exportar_minuta_html_a4(perfil_pm, diag_pm, df_prog_pm, df_eixos_pm)
    slug_mun = perfil_pm.municipio.replace(" ", "_")

    st.markdown("#### 📥 Exportar Minuta Completa do Plano de Mobilidade")
    dpm1, dpm2, dpm3, dpm4 = st.columns(4)
    with dpm1:
        st.download_button(
            "📄 Baixar Caderno A4 (.HTML → PDF)",
            data=html_minuta.encode("utf-8-sig"),
            file_name=f"Sumario_Executivo_PlanMob_{slug_mun}_{perfil_pm.ano_base}.html",
            mime="text/html",
            use_container_width=True,
        )
    with dpm2:
        st.download_button(
            "📝 Baixar Minuta Técnica (.MD)",
            data=md_minuta.encode("utf-8-sig"),
            file_name=f"Minuta_PlanMob_{slug_mun}_{perfil_pm.ano_base}.md",
            mime="text/markdown",
            use_container_width=True,
        )
    with dpm3:
        st.download_button(
            "📈 Baixar Prognóstico (.CSV)",
            data=df_prog_pm.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"PlanMob_Prognostico_{slug_mun}.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with dpm4:
        st.download_button(
            "💰 Baixar Orçamento 8 Eixos (.CSV)",
            data=df_eixos_pm.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"PlanMob_Orcamento_8_Eixos_{slug_mun}.csv",
            mime="text/csv",
            use_container_width=True,
        )

# ------------------------------------------
# ABA 7: METODOLOGIA E REPLICAÇÃO
# ------------------------------------------
with tab_metodo:
    st.subheader("Arquitetura Metodológica Replicável — GoIA / SAD-OD")
    st.markdown(
        """
        A plataforma **GoIA / SAD-OD** foi projetada para ser **100% replicável em qualquer cidade brasileira**,
        sem depender de bases proprietárias locais (como consumo elétrico ou contratos milionários de telefonia):
        """
    )

    m1, m2 = st.columns(2)
    with m1:
        st.markdown(
            """
            #### 4 Camadas do Motor Sintético
            1. **Geração Basal (IBGE / Censo):** Produção residencial sistemática proporcional à população residente
               (`~1,46 viagens/habitante` calibrado em bairros predominantemente residenciais).
            2. **Potencial de Atração (Google Places API New — POIs):** Extração real de 5 grupos semânticos
               (Comércio, Serviços, Saúde, Educação e Transporte) ponderados por `userRatingCount` e pesos empíricos $\\beta_k$.
            3. **Impedância Viária (Google Routes API v2):** Matriz real de distâncias (km) e tempos de viagem (min)
               por modal (`DRIVE`, `TRANSIT`, `WALK`, `TWO_WHEELER`), com fatiamento automático e cache persistente.
            4. **Balanceamento Matricial (Furness / IPF):** Modelo gravitacional duplamente restrito garantindo
               conservação de fluxos ($\\sum_j T_{ij} = O_i$ e $\\sum_i T_{ij} = D_j$).
            """
        )
    with m2:
        st.markdown("#### Formulação Matemática Calibrada")
        st.latex(r"A_j = \alpha \cdot \text{Pop}_j + \sum_{k=1}^{5} \beta_k \cdot \text{POI}_{j,k} + \beta_r \sum \ln(1 + \text{ratings}_j)")
        st.latex(r"T_{ij} = a_i \, O_i \, b_j \, D_j \, c_{ij}^{-\gamma}")
        st.markdown(
            """
            - **Parâmetros de Referência (Fortaleza / PASFOR):**
              - $\\alpha = 1{,}46$ viagens/habitante
              - $\\gamma = 0{,}895$ (Piloto 10 bairros: **$R^2 = 0{,}8233$** | RMSE = **1.108** vs. **3.123** só IBGE)
              - $c_{ij}$: distância viária (km) ou tempo real de percurso (min) via **Google Routes API v2**.
            """
        )

    st.markdown("---")
    st.markdown("#### Aplicações Multissetoriais (Location Intelligence)")
    s1, s2, s3 = st.columns(3)
    with s1:
        st.info("**🏥 Saúde:** Áreas de influência hospitalar (ex.: IJF Fortaleza), tempo de resposta e demanda por turno.")
    with s2:
        st.info("**🎓 Educação:** Bacias de captação escolar/universitária e corredores de transporte estudantil.")
    with s3:
        st.info("**🏢 Varejo & Imobiliário:** Vazios urbanos, demanda latente, vocação comercial e análise de ponto.")

st.markdown("---")
st.caption(
    "💡 GoIA — Tecnologia Aplicada à Gestão | SAD-OD v0.4 (Fortaleza 119 Bairros + Google Places API New + Google Routes API v2)"
)
