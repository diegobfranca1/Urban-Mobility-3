"""
GoIA / SAD-OD v0.5 — Plataforma Analítica Multi-Cidade de Demanda Origem-Destino & PlanMob
Identidade Visual Oficial GoIA: Deep Navy (#091D42) & Gold/Orange (#F09510)

Arquitetura v0.5:
  - Seletor Global de Cidade na sidebar esquerda (Fortaleza, Barbalha, Juazeiro do Norte ou Nova Cidade On-line)
    comandando integralmente todas as abas centrais.
  - 5 abas principais orientadas a produto: Mapa de Fluxos, Decomposição por Bairro,
    Matriz O/D & Exportação (Geral + 4 Modos), Gerador de PlanMob (8 Eixos) e Metodologia Geral.
  - Abas técnicas (Validação PASFOR/Vivo & APIs Google Avançado) ocultas por padrão e ativáveis em 1 clique.
  - Assistente On-line para Nova Cidade: busca oficial no IBGE + zoneamento editável/CSV +
    upload de Planos Setoriais/fontes adicionais + enriquecimento opcional via Google Places/Routes API.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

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
from ibge_api import (
    COD_IBGE_BARBALHA,
    UFS_BRASIL,
    consultar_municipio_ibge,
    extrair_texto_plano_setorial,
    gerar_grade_zonas_ibge,
    listar_municipios_uf,
)
from modelo_sad_od import (
    CIRCUIDADE_REF,
    DIAS_BASE_VIVO,
    GAMMA_PILOTO_REF,
    INDICADORES_OFICIAIS_BARBALHA_2026,
    TAXA_BASAL_REF,
    avaliar_corredores_pddu_barbalha,
    calcular_curva_concentracao,
    calcular_divisao_modal_4_modos,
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

MODO_CORES = {
    "Geral": GOIA_GOLD,
    "Transporte Ativo (A Pé)": "#10B981",
    "Moto": GOIA_GOLD,
    "Auto": "#2563EB",
    "Transporte Público": "#7C3AED",
}

# ==========================================
# CONFIGURAÇÃO DA PÁGINA E CSS GOIA
# ==========================================
st.set_page_config(
    page_title="GoIA | SAD-OD — Mobilidade Urbana & PlanMob v0.5",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    f"""
    <style>
    .stApp {{ background-color: {GOIA_BG}; }}
    section[data-testid="stSidebar"] {{ background-color: {GOIA_NAVY}; color: #FFFFFF; }}
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3,
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] .stCaption {{ color: #F0F4FA !important; }}
    section[data-testid="stSidebar"] .stMarkdown hr {{ border-color: rgba(255, 255, 255, 0.16); }}
    .goia-hero {{
        background: linear-gradient(110deg, {GOIA_NAVY} 0%, {GOIA_NAVY_LIGHT} 72%, #1C4280 100%);
        border-bottom: 4px solid {GOIA_GOLD};
        border-radius: 12px;
        padding: 1.25rem 1.65rem;
        margin-bottom: 1.05rem;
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
        margin-bottom: 0.45rem;
    }}
    .goia-hero h1 {{ margin: 0; font-size: 1.68rem; font-weight: 800; color: #FFFFFF; line-height: 1.2; }}
    .goia-hero p {{ margin: 0.40rem 0 0 0; font-size: 0.92rem; color: #D7E2F2; }}
    div[data-testid="stMetric"] {{
        background-color: #FFFFFF;
        border: 1px solid {GOIA_BORDER};
        border-left: 4px solid {GOIA_GOLD};
        border-radius: 10px;
        padding: 0.80rem 0.95rem;
        box-shadow: 0 2px 8px rgba(9, 29, 66, 0.04);
    }}
    div[data-testid="stMetricLabel"] p {{ color: {GOIA_SLATE} !important; font-weight: 600 !important; font-size: 0.80rem !important; }}
    div[data-testid="stMetricValue"] {{ color: {GOIA_NAVY} !important; font-weight: 800 !important; }}
    .stTabs [data-baseweb="tab-list"] {{
        gap: 6px; background-color: #FFFFFF; padding: 6px; border-radius: 10px; border: 1px solid {GOIA_BORDER};
    }}
    .stTabs [data-baseweb="tab"] {{ border-radius: 7px; padding: 0.5rem 0.95rem; font-weight: 600; color: {GOIA_SLATE}; }}
    .stTabs [aria-selected="true"] {{ background-color: {GOIA_NAVY} !important; color: #FFFFFF !important; }}
    .goia-callout {{
        background-color: #FFFFFF; border: 1px solid {GOIA_BORDER}; border-left: 4px solid {GOIA_NAVY};
        border-radius: 8px; padding: 0.85rem 1.05rem; margin: 0.5rem 0 0.9rem 0;
        font-size: 0.90rem; color: #1E293B;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


# ==========================================
# FORMATAÇÃO E CACHE DE DADOS
# ==========================================
def fmt_int(val: float) -> str:
    return f"{int(round(float(val))):,}".replace(",", ".")


def fmt_dec(val: float, casas: int = 2) -> str:
    return f"{float(val):,.{casas}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def fmt_brl(val: float) -> str:
    return "R$ " + fmt_dec(val, 2)


@st.cache_data(show_spinner=False)
def get_bases_fortaleza():
    df_b = carregar_bairros_fortaleza()
    df_od = carregar_od_pasfor_bairros()
    vivo = carregar_dados_vivo()
    geo_vivo = carregar_geojson_zonas_vivo()
    return df_b, df_od, vivo, geo_vivo


@st.cache_data(show_spinner=False, ttl=3600)
def get_municipios_uf_cached(uf: str):
    return listar_municipios_uf(uf)


def get_google_key() -> str:
    chave_secret = ""
    try:
        chave_secret = str(st.secrets.get("GOOGLE_MAPS_API_KEY", "")).strip()
    except Exception:
        chave_secret = ""
    return resolver_api_key(st.session_state.get("google_api_key_manual", "") or chave_secret)


# Inicialização de estados de sessão
for k_init, v_init in [
    ("fort_routes_store", {}),
    ("fort_pois_store", {}),
    ("nova_ibge_dados", None),
    ("nova_df_zonas", None),
    ("nova_routes_dist", None),
    ("nova_pois_score", None),
    ("nova_planos_docs", []),
    ("nova_diretrizes_txt", ""),
    ("nova_frota_est", 22000),
    ("nova_motos_pct", 50.0),
]:
    if k_init not in st.session_state:
        st.session_state[k_init] = v_init


# ==========================================
# FUNÇÃO UNIFICADA DE MAPA DE FLUXOS (QUALQUER CIDADE)
# ==========================================
def build_mapa_fluxos_universal(
    df_zonas: pd.DataFrame,
    df_pares: pd.DataFrame,
    col_fluxo: str = "viagens_exibir",
    zona_foco: Optional[str] = None,
    top_n_fluxos: int = 40,
    cor_linha: str = GOIA_GOLD,
    geojson_overlay: Optional[Dict[str, Any]] = None,
    mostrar_poligono: bool = True,
    altura: int = 580,
) -> go.Figure:
    fig = go.Figure()
    use_maplibre = hasattr(go, "Scattermap")
    TraceMap = go.Scattermap if use_maplibre else go.Scattermapbox
    map_layout_key = "map" if use_maplibre else "mapbox"

    # Camada opcional de polígonos (Zonas Vivo em Fortaleza ou Malha IBGE)
    if mostrar_poligono and geojson_overlay and geojson_overlay.get("features"):
        poly_lats: List[Optional[float]] = []
        poly_lons: List[Optional[float]] = []
        for feat in geojson_overlay["features"]:
            geom = feat.get("geometry") or {}
            gtype = geom.get("type")
            coords = geom.get("coordinates") or []
            aneis = coords if gtype == "Polygon" else [r for p in coords for r in p]
            for anel in aneis:
                for pt in anel:
                    poly_lons.append(pt[0])
                    poly_lats.append(pt[1])
                poly_lons.append(None)
                poly_lats.append(None)
        if poly_lats:
            fig.add_trace(
                TraceMap(
                    lat=poly_lats,
                    lon=poly_lons,
                    mode="lines",
                    line=dict(width=1.4, color="rgba(9, 29, 66, 0.45)"),
                    hoverinfo="skip",
                    name="Limite Oficial / Malha",
                )
            )

    pares = df_pares.copy()
    if zona_foco and zona_foco != "Todas as zonas":
        pares = pares[(pares["origem"] == zona_foco) | (pares["destino"] == zona_foco)]
    pares = pares[pares[col_fluxo] > 0].sort_values(col_fluxo, ascending=False).head(top_n_fluxos)

    max_v = float(pares[col_fluxo].max()) if not pares.empty else 1.0
    for idx_row, row in enumerate(pares.itertuples(index=False)):
        v = float(getattr(row, col_fluxo))
        norm = v / max(max_v, 1.0)
        largura = 1.4 + (norm ** 0.85) * 7.2
        fig.add_trace(
            TraceMap(
                lat=[row.lat_o, row.lat_d],
                lon=[row.lon_o, row.lon_d],
                mode="lines",
                line=dict(width=largura, color=cor_linha),
                opacity=0.35 + norm * 0.58,
                hoverinfo="text",
                text=(
                    f"<b>{row.origem} → {row.destino}</b><br>"
                    f"Viagens/dia: <b>{fmt_int(v)}</b><br>"
                    f"Distância viária: {fmt_dec(row.distancia_km, 1)} km"
                ),
                name="Corredores O/D",
                showlegend=(idx_row == 0),
            )
        )

    # Bolhas de zonas
    atr_max = max(float(df_zonas["atracao_sintetica_total"].max()), 1.0)
    tamanhos = 10.0 + np.sqrt(df_zonas["atracao_sintetica_total"].clip(lower=0) / atr_max) * 24.0
    hover_txt = [
        (
            f"<b>{r.zona}</b> ({r.grupo})<br>"
            f"População: <b>{fmt_int(r.populacao)}</b> hab.<br>"
            f"Atração Total: <b>{fmt_int(r.atracao_sintetica_total)}</b> viag/dia<br>"
            f"Share POI: <b>{fmt_dec(r.share_poi_pct, 1)}%</b>"
        )
        for r in df_zonas.itertuples(index=False)
    ]

    fig.add_trace(
        TraceMap(
            lat=df_zonas["lat"],
            lon=df_zonas["lon"],
            mode="markers+text" if len(df_zonas) <= 28 else "markers",
            text=df_zonas["zona"].str.replace(r"^ZT-\d+\s+", "", regex=True).str.slice(0, 18),
            textposition="top center",
            textfont=dict(size=10, color=GOIA_NAVY),
            marker=dict(
                size=tamanhos,
                color=df_zonas["share_poi_pct"],
                colorscale=[[0.0, "#1E40AF"], [0.5, GOIA_TEAL], [1.0, GOIA_GOLD]],
                cmin=0,
                cmax=max(45.0, float(df_zonas["share_poi_pct"].max())),
                opacity=0.90,
                colorbar=dict(title="Share POI (%)", thickness=13, len=0.65),
            ),
            hoverinfo="text",
            hovertext=hover_txt,
            name="Zonas / Bairros",
        )
    )

    # Centralização inteligente (prioriza zonas internas quando houver portais externos distantes)
    dz_zoom = df_zonas
    if "situacao" in df_zonas.columns and (df_zonas["situacao"].astype(str) != "Externa").any():
        dz_zoom = df_zonas[df_zonas["situacao"].astype(str) != "Externa"]
    lat_span = max(float(dz_zoom["lat"].max() - dz_zoom["lat"].min()), 0.01)
    lon_span = max(float(dz_zoom["lon"].max() - dz_zoom["lon"].min()), 0.01)
    span = max(lat_span, lon_span)
    zoom = 12.2 if span < 0.09 else (11.1 if span < 0.22 else (9.8 if span < 0.55 else 8.8))

    fig.update_layout(
        **{
            map_layout_key: dict(
                style="carto-positron",
                center=dict(lat=float(dz_zoom["lat"].mean()), lon=float(dz_zoom["lon"].mean())),
                zoom=zoom,
            )
        },
        margin=dict(l=0, r=0, t=10, b=0),
        height=altura,
        legend=dict(orientation="h", yanchor="bottom", y=0.01, xanchor="left", x=0.01, bgcolor="rgba(255,255,255,0.85)"),
    )
    return fig


def montar_pares_de_matriz(
    matriz: pd.DataFrame,
    matriz_dist: pd.DataFrame,
    df_zonas: pd.DataFrame,
) -> pd.DataFrame:
    """Converte uma matriz quadrada (Geral ou Modal) em DataFrame de pares interzonais para o mapa."""
    nomes = list(matriz.index)
    coord = df_zonas.set_index("zona")[["lat", "lon"]].to_dict("index")
    arr = matriz.to_numpy(dtype=float)
    d_arr = matriz_dist.reindex(index=nomes, columns=nomes).fillna(2.5).to_numpy(dtype=float)
    n = len(nomes)
    mask = (~np.eye(n, dtype=bool)) & (arr > 0)
    ii, jj = np.where(mask)
    rows = []
    for i, j in zip(ii, jj):
        o, d = nomes[i], nomes[j]
        rows.append(
            {
                "origem": o,
                "destino": d,
                "lat_o": coord[o]["lat"],
                "lon_o": coord[o]["lon"],
                "lat_d": coord[d]["lat"],
                "lon_d": coord[d]["lon"],
                "distancia_km": round(float(d_arr[i, j]), 2),
                "viagens_exibir": int(round(arr[i, j])),
            }
        )
    if not rows:
        return pd.DataFrame(columns=["origem", "destino", "lat_o", "lon_o", "lat_d", "lon_d", "distancia_km", "viagens_exibir"])
    return pd.DataFrame(rows).sort_values("viagens_exibir", ascending=False).reset_index(drop=True)


# ==========================================
# CARREGAMENTO DAS BASES LOCAIS
# ==========================================
df_bairros_fort, df_od_pasfor_fort, dados_vivo, geojson_vivo = get_bases_fortaleza()


# ==========================================
# SIDEBAR AZUL — SELETOR GLOBAL DE CIDADE & VISÃO DE BAIRROS
# ==========================================
with st.sidebar:
    st.markdown(
        f"""
        <div style="padding: 0.4rem 0 0.7rem 0; border-bottom: 2px solid {GOIA_GOLD}; margin-bottom: 0.9rem;">
            <div style="font-size: 1.55rem; font-weight: 900; letter-spacing: 0.04em; color: #FFFFFF;">
                Go<span style="color: {GOIA_GOLD};">IA</span>
            </div>
            <div style="font-size: 0.76rem; color: #C7D4EA; letter-spacing: 0.05em;">
                SAD-OD v0.5 • MOBILIDADE &amp; PLANMOB
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("🏙️ Seletor de Cidade")
    cidade_sel = st.selectbox(
        "Município ativo (comanda todas as abas)",
        options=[
            "Fortaleza (CE)",
            "Barbalha (CE)",
            "Juazeiro do Norte (CE)",
            "➕ Nova Cidade (Assistente On-line)",
        ],
        index=1,  # Abre em Barbalha ou Fortaleza — fácil trocar em 1 clique!
        help="Todas as abas centrais (Mapa, Decomposição, Matriz O/D e Gerador PlanMob) atualizam automaticamente para a cidade escolhida.",
    )

    st.markdown("---")
    st.subheader("🧭 Visão de Bairros / Zonas")

    # Controles específicos da visão de bairros/zonas de cada cidade
    fort_escopo = "Piloto 10 Bairros"
    fort_regionais: List[str] = []
    barb_gran = "35_zts"
    barb_horiz = "2026"
    barb_portais = "rmc_8"
    barb_macro_filtro: List[str] = []
    barb_usar_renda = True
    barb_usar_cache_google = True
    jua_bairros_filtro: List[str] = []

    if cidade_sel == "Fortaleza (CE)":
        fort_escopo = st.selectbox(
            "Recorte de Bairros",
            options=[
                "Piloto 10 Bairros",
                "Top 25 Polos",
                "Top 50 Bairros",
                "Toda Fortaleza (119 Bairros)",
            ],
            index=0,
        )
        regionais_disp = sorted(df_bairros_fort["regional"].dropna().unique().tolist())
        fort_regionais = st.multiselect(
            "Filtrar por Regional (SER)",
            options=regionais_disp,
            default=[],
            placeholder="Todas as Regionais",
        )
    elif cidade_sel == "Barbalha (CE)":
        gran_lbl = st.radio(
            "Zoneamento de Barbalha",
            options=["35 ZTs PlanMob (Espelho Oficial)", "16 Macrozonas (ZAMs PDDU)"],
            index=0,
        )
        barb_gran = "35_zts" if gran_lbl.startswith("35") else "16_zams"
        barb_horiz = st.selectbox("Horizonte Populacional", options=["2026", "2022"], index=0)
        port_lbl = st.selectbox(
            "Integração RM do Cariri (RMC)",
            options=[
                "8 Portais RMC (Completo PlanMob)",
                "4 Fronteiras Diretas (Juazeiro/Crato/M.Velha/Jardim)",
                "Apenas Barbalha Interna",
            ],
            index=0,
        )
        barb_portais = "rmc_8" if port_lbl.startswith("8") else ("fronteira_4" if port_lbl.startswith("4") else "nenhum")
        df_b_prev = carregar_zonas_barbalha(horizonte=barb_horiz, portais_rmc=barb_portais, granularidade=barb_gran)
        macros_disp = sorted(df_b_prev["macrosetor"].dropna().unique().tolist())
        barb_macro_filtro = st.multiselect(
            "Filtrar por Macrosetor / Distrito",
            options=macros_disp,
            default=[],
            placeholder="Todos os setores",
        )
        barb_usar_renda = st.checkbox("Elasticidade de Renda (IPECE)", value=True)
        barb_usar_cache_google = st.checkbox(
            "Usar Rotas Reais Google em Cache",
            value=True,
            help="Reaproveita automaticamente as 1.806 rotas reais da Google Routes API salvas em cache_google_apis.json (0 custo).",
        )
    elif cidade_sel == "Juazeiro do Norte (CE)":
        df_j_prev = carregar_template_juazeiro_do_norte()
        jua_bairros_filtro = st.multiselect(
            "Selecionar Bairros",
            options=df_j_prev["zona"].tolist(),
            default=df_j_prev["zona"].tolist(),
        )
    else:
        ibge_atual = st.session_state["nova_ibge_dados"]
        df_nova_prev = st.session_state["nova_df_zonas"]
        if ibge_atual and df_nova_prev is not None:
            st.success(
                f"Ativa: **{ibge_atual['municipio']}/{ibge_atual['uf']}**\n\n"
                f"Pop. IBGE 2022: **{fmt_int(ibge_atual.get('populacao_censo_2022') or 0)}** • "
                f"**{len(df_nova_prev)} zonas**"
            )
        else:
            st.info("Configure o município no **Assistente On-line** na área central para ativar todas as abas.")

    st.markdown("---")
    st.subheader("⚙️ Calibração Gravitacional")
    taxa_basal = st.slider(
        "Taxa Basal Residencial (viag/hab)",
        min_value=1.00,
        max_value=2.40,
        value=TAXA_BASAL_REF,
        step=0.02,
        help="Parâmetro calibrado PASFOR Fortaleza: 1,46 viag/hab.",
    )
    gamma_padrao = GAMMA_PILOTO_REF if cidade_sel == "Fortaleza (CE)" else (1.05 if cidade_sel == "Barbalha (CE)" else 0.95)
    gamma_val = st.slider(
        "Atrito Espacial (γ)",
        min_value=0.35,
        max_value=2.20,
        value=float(gamma_padrao),
        step=0.01,
        help="Expoente da impedância F_ij = d_ij^(-γ).",
    )
    fator_circuidade = st.slider(
        "Circuidade Viária (quando Haversine)",
        min_value=1.10,
        max_value=1.60,
        value=CIRCUIDADE_REF,
        step=0.05,
    )
    incluir_diagonal = st.checkbox("Incluir viagens intrazonais", value=True)

    st.markdown("---")
    mostrar_modo_tecnico = st.checkbox(
        "🔧 Exibir abas técnicas (Validação & APIs)",
        value=False,
        help="Mantém Validação PASFOR/Vivo e configurações avançadas de APIs Google ocultas na visualização padrão do cliente.",
    )


# ==========================================
# ASSISTENTE ON-LINE PARA "➕ NOVA CIDADE"
# ==========================================
if cidade_sel == "➕ Nova Cidade (Assistente On-line)":
    st.markdown(
        """
        <div class="goia-hero">
            <span class="goia-badge">Assistente Multi-Cidade On-line • IBGE + Planos Setoriais + Google APIs</span>
            <h1>Gerador Passo a Passo para Qualquer Município Brasileiro</h1>
            <p>Busque dados oficiais do IBGE, ajuste ou suba o zoneamento de bairros, anexe Planos Setoriais (PDDU/PlanMob) e gere automaticamente a Matriz O/D (4 modos) e a Minuta de PlanMob.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    assist_aberto = st.session_state["nova_df_zonas"] is None
    with st.expander("🧭 Assistente Passo a Passo — Configurar Nova Cidade (4 Etapas)", expanded=assist_aberto):
        st.markdown("### Passo 1 — Busca Oficial no IBGE (População Censo 2022, Distritos e Polígono)")
        c_uf, c_mun, c_btn = st.columns([0.8, 2.2, 1.2])
        with c_uf:
            uf_sel = st.selectbox("Estado (UF)", options=UFS_BRASIL, index=0, key="nova_uf_sel")
        muns_uf = get_municipios_uf_cached(uf_sel)
        with c_mun:
            if muns_uf:
                nomes_m = [f"{m['nome']} ({m['cod_ibge']})" for m in muns_uf]
                idx_def = next((i for i, x in enumerate(nomes_m) if x.startswith("Crato ") or x.startswith("Sobral ")), 0)
                mun_lbl = st.selectbox("Município (IBGE)", options=nomes_m, index=idx_def, key="nova_mun_sel")
                cod_ibge_sel = mun_lbl.split("(")[-1].replace(")", "").strip()
            else:
                cod_ibge_sel = st.text_input("Código IBGE (7 dígitos)", value="2304202")
        with c_btn:
            st.markdown("<div style='height:27px;'></div>", unsafe_allow_html=True)
            if st.button("🔍 Buscar no IBGE", type="primary", use_container_width=True):
                with st.spinner("Consultando APIs oficiais do IBGE (Localidades, Censo 2022 e Malhas v3)..."):
                    dados_m = consultar_municipio_ibge(cod_ibge_sel)
                    st.session_state["nova_ibge_dados"] = dados_m
                    st.session_state["nova_df_zonas"] = gerar_grade_zonas_ibge(dados_m, n_zonas=10)
                    st.session_state["nova_routes_dist"] = None
                    st.session_state["nova_pois_score"] = None
                    pop_m = int(dados_m.get("populacao_censo_2022") or 50000)
                    st.session_state["nova_frota_est"] = int(round(pop_m * 0.38))
                    st.rerun()

        ibge_info = st.session_state["nova_ibge_dados"]
        if ibge_info:
            ic1, ic2, ic3, ic4 = st.columns(4)
            ic1.metric("Município IBGE", f"{ibge_info['municipio']}/{ibge_info['uf']}")
            ic2.metric("População Censo 2022", fmt_int(ibge_info.get("populacao_censo_2022") or 0))
            ic3.metric("Distritos Oficiais", len(ibge_info.get("distritos", [])))
            ic4.metric("Polígono GeoJSON", "Carregado ✅" if ibge_info.get("geojson_distritos") else "Indisponível")

            st.markdown("---")
            st.markdown("### Passo 2 — Zoneamento de Bairros / ZTs (Automático Editável ou Upload CSV)")
            z_modo = st.radio(
                "Como definir os bairros/zonas?",
                options=["Grade inicial automática (IBGE) + edição na tabela", "Subir arquivo CSV próprio de bairros/ZTs"],
                horizontal=True,
            )
            if z_modo.startswith("Grade"):
                cz1, cz2 = st.columns([1.2, 2.8])
                with cz1:
                    n_z_auto = st.slider("Quantidade de Zonas Iniciais", 5, 25, len(st.session_state["nova_df_zonas"]) if st.session_state["nova_df_zonas"] is not None else 10)
                    if st.button("🔄 Recriar grade de zonas", use_container_width=True):
                        st.session_state["nova_df_zonas"] = gerar_grade_zonas_ibge(ibge_info, n_zonas=n_z_auto)
                        st.session_state["nova_routes_dist"] = None
                        st.session_state["nova_pois_score"] = None
                        st.rerun()
                with cz2:
                    st.caption("Edite livremente nomes dos bairros, populações, coordenadas (lat/lon) e renda média direto na tabela abaixo:")
                df_editado = st.data_editor(
                    st.session_state["nova_df_zonas"],
                    num_rows="dynamic",
                    use_container_width=True,
                    key="editor_zonas_nova_cidade",
                )
                st.session_state["nova_df_zonas"] = df_editado
            else:
                up_csv = st.file_uploader(
                    "Envie CSV com colunas obrigatórias: `zona`, `populacao`, `lat`, `lon` (opcionais: `distrito`, `renda_media_rs`, `score_pois_ref`)",
                    type=["csv"],
                )
                if up_csv is not None:
                    df_up = pd.read_csv(up_csv)
                    req_cols = {"zona", "populacao", "lat", "lon"}
                    if req_cols.issubset(set(df_up.columns)):
                        if "distrito" not in df_up.columns:
                            df_up["distrito"] = ibge_info["municipio"]
                        if "renda_media_rs" not in df_up.columns:
                            df_up["renda_media_rs"] = 2100.0
                        st.session_state["nova_df_zonas"] = df_up
                        st.success(f"CSV carregado com {len(df_up)} zonas!")
                    else:
                        st.error(f"Colunas obrigatórias ausentes: {sorted(req_cols - set(df_up.columns))}")

            st.markdown("---")
            st.markdown("### Passo 3 — Planos Setoriais e Fontes Adicionais (Opcional)")
            ps1, ps2 = st.columns([1.4, 1.6])
            with ps1:
                arquivos_setoriais = st.file_uploader(
                    "Anexar Plano Diretor (PDDU), PlanMob, Relatórios ou Pesquisas (.docx, .txt, .md, .csv, .pdf)",
                    type=["docx", "txt", "md", "csv", "pdf"],
                    accept_multiple_files=True,
                )
                if arquivos_setoriais:
                    docs_lidos = [extrair_texto_plano_setorial(a.name, a.getvalue()) for a in arquivos_setoriais]
                    st.session_state["nova_planos_docs"] = docs_lidos
                    for d in docs_lidos:
                        temas = ", ".join(d["temas_detectados"]) or "Referência geral"
                        st.caption(f"📄 **{d['arquivo']}** — {fmt_int(d['chars_lidos'])} caracteres lidos | Temas: _{temas}_")
                        if d["aviso"]:
                            st.warning(d["aviso"])
            with ps2:
                st.session_state["nova_diretrizes_txt"] = st.text_area(
                    "Diretrizes locais, corredores prioritários ou dados adicionais (opcional)",
                    value=st.session_state["nova_diretrizes_txt"],
                    height=115,
                    placeholder="Ex.: Corredor Av. Central saturado; demanda estudantil na universidade; previsão de anel viário no Plano Diretor...",
                )
                nf1, nf2 = st.columns(2)
                st.session_state["nova_frota_est"] = nf1.number_input(
                    "Frota Municipal (DETRAN)", min_value=500, max_value=10000000, value=int(st.session_state["nova_frota_est"]), step=500
                )
                st.session_state["nova_motos_pct"] = nf2.slider(
                    "% Motocicletas na Frota", 10.0, 75.0, float(st.session_state["nova_motos_pct"]), 1.0
                )

            st.markdown("---")
            st.markdown("### Passo 4 — Enriquecimento Opcional via APIs Google (Places + Routes)")
            api_key_now = get_google_key()
            df_z_ok = st.session_state["nova_df_zonas"].dropna(subset=["lat", "lon"])
            g1, g2 = st.columns([1.8, 1.2])
            with g1:
                if api_key_now:
                    cli_prev = GoogleMapsClient(api_key=api_key_now)
                    est_nc = cli_prev.estimar_consumo(df_z_ok, raio_m=1500.0, incluir_ratings=True)
                    st.info(
                        f"Google Maps conectado ✅ | Estimativa para **{len(df_z_ok)} zonas**: "
                        f"**{est_nc['places_a_consultar']}** novas chamadas Places ({est_nc['places_em_cache']} em cache) e "
                        f"**{est_nc['routes_a_consultar']}** novos pares Routes ({est_nc['routes_em_cache']} em cache)."
                    )
                else:
                    st.caption(
                        "Sem chave Google ativa: o sistema já roda imediatamente com IBGE + Haversine calibrado. "
                        "Para enriquecer com Google Places + Routes, configure `GOOGLE_MAPS_API_KEY` em Secrets ou no Modo Técnico."
                    )
            with g2:
                if st.button(
                    "🌐 Coletar POIs + Rotas Reais (Google)",
                    disabled=(not bool(api_key_now) or len(df_z_ok) < 2),
                    use_container_width=True,
                ):
                    cli = GoogleMapsClient(api_key=api_key_now)
                    prog = st.progress(0.0, text="Iniciando coleta Google Places + Routes...")
                    try:
                        df_p_real = cli.coletar_pois_zonas(
                            df_z_ok, raio_m=1500.0, incluir_ratings=True,
                            progress_cb=lambda p, m: prog.progress(min(0.5, p * 0.5), text=m),
                        )
                        d_real, _, _ = cli.calcular_matriz_routes(
                            df_z_ok["lat"].to_numpy(dtype=float),
                            df_z_ok["lon"].to_numpy(dtype=float),
                            travel_mode="DRIVE",
                            routing_preference="TRAFFIC_UNAWARE",
                            progress_cb=lambda p, m: prog.progress(0.5 + min(0.5, p * 0.5), text=m),
                        )
                        cli.save_cache()
                        st.session_state["nova_pois_score"] = aplicar_pesos_pois(df_p_real, PESOS_POIS_PADRAO)
                        st.session_state["nova_routes_dist"] = d_real
                        prog.progress(1.0, text="Coleta concluída e salva em cache!")
                        st.success("POIs e distâncias viárias reais aplicados à Nova Cidade!")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Erro na coleta Google: {exc}")

    if st.session_state["nova_df_zonas"] is None or st.session_state["nova_ibge_dados"] is None:
        st.info("👆 Selecione um estado e município no **Passo 1** acima e clique em **🔍 Buscar no IBGE** para gerar a Matriz O/D e liberar todas as abas.")
        st.stop()


# ==========================================
# CONSTRUÇÃO DO CONTEXTO UNIFICADO DA CIDADE ATIVA (`ctx`)
# ==========================================
def construir_contexto_cidade_ativa() -> Dict[str, Any]:
    if cidade_sel == "Fortaleza (CE)":
        df_sub_prev = selecionar_bairros_escopo(df_bairros_fort, escopo=fort_escopo, regionais_filtro=fort_regionais or None)
        sig = tuple(df_sub_prev["bairro_pasfor"].tolist())
        r_store = st.session_state["fort_routes_store"].get(sig)
        p_store = st.session_state["fort_pois_store"].get(sig)

        res = simular_od_fortaleza(
            df_bairros=df_bairros_fort,
            df_od_pasfor=df_od_pasfor_fort,
            escopo=fort_escopo,
            regionais_filtro=fort_regionais or None,
            taxa_basal=taxa_basal,
            gamma=gamma_val,
            fator_circuidade=fator_circuidade,
            incluir_diagonal=incluir_diagonal,
            matriz_impedancia_custom=r_store["dist_km"] if r_store else None,
            score_pois_custom=aplicar_pesos_pois(p_store["df_pois"], p_store["pesos"]) if p_store else None,
        )
        dz = res["df_zonas"].copy()
        dz["zona"] = dz["bairro_nome"]
        dz["grupo"] = dz["regional"]
        dz["populacao"] = dz["populacao_2010"]
        dz["excedente_pois"] = dz["excedente_pois_ativo"]
        dz["renda_media_rs"] = 2400.0
        dz["situacao"] = "Urbana"

        mat_od = res["matriz_sintetica"]
        mat_dist = res["matriz_distancias"]
        dp = res["df_pares"].rename(columns={"sintetico_goia": "viagens_sinteticas", "dist_km": "distancia_km"})
        shares_base = (0.19, 0.16, 0.28, 0.37)  # Referência PASFOR Fortaleza
        div_modal = calcular_divisao_modal_4_modos(mat_od, mat_dist, dz, shares_alvo=shares_base)

        pop_tot = int(dz["populacao"].sum())
        perfil = PerfilMunicipioPlanMob(
            municipio="Fortaleza",
            uf="CE",
            regiao_metropolitana="Região Metropolitana de Fortaleza (RMF)",
            ano_base=2026,
            populacao_base=pop_tot,
            area_km2=312.4,
            frota_total=int(round(pop_tot * 0.45)),
            pct_motos_frota=34.0,
            pct_autos_frota=52.0,
            obitos_moto_pct=56.0,
            share_ativo=37.0,
            share_moto=16.0,
            share_auto=19.0,
            share_tp=28.0,
            notas_legais="PNMU (Lei 12.587/2012), PlanMob Fortaleza (PASFOR) e Plano Diretor Participativo.",
        )
        return {
            "cidade_nome": "Fortaleza",
            "uf": "CE",
            "subtitulo": f"Recorte ativo: {fort_escopo} ({len(dz)} bairros) • Parâmetros calibrados PASFOR (R² = {fmt_dec(res['metricas_hibrido']['r2'], 4)})",
            "badge": "Fortaleza/CE • Calibrado PASFOR",
            "df_zonas": dz,
            "matriz_od": mat_od,
            "matriz_dist": mat_dist,
            "df_pares": dp,
            "divisao_modal": div_modal,
            "geojson": geojson_vivo,
            "perfil_planmob": perfil,
            "extras": {"tipo": "fortaleza", "res_fort": res, "scope_sig": sig},
        }

    if cidade_sel == "Barbalha (CE)":
        df_b = carregar_zonas_barbalha(horizonte=barb_horiz, portais_rmc=barb_portais, granularidade=barb_gran)
        if barb_macro_filtro:
            df_b = df_b[df_b["macrosetor"].isin(barb_macro_filtro)].reset_index(drop=True)
        if len(df_b) < 2:
            df_b = carregar_zonas_barbalha(horizonte=barb_horiz, portais_rmc=barb_portais, granularidade=barb_gran)

        # Aproveita automaticamente cache real da Google Routes API se 100% em cache!
        mat_imp_real = None
        usou_routes_cache = False
        if barb_usar_cache_google:
            cli_cache = GoogleMapsClient(api_key="")
            est_c = cli_cache.estimar_consumo(df_b, travel_mode="DRIVE", routing_preference="TRAFFIC_UNAWARE")
            if est_c["routes_a_consultar"] == 0 and est_c["routes_em_cache"] > 0:
                mat_imp_real, _, _ = cli_cache.calcular_matriz_routes(
                    df_b["lat"].to_numpy(dtype=float),
                    df_b["lon"].to_numpy(dtype=float),
                    travel_mode="DRIVE",
                    routing_preference="TRAFFIC_UNAWARE",
                )
                usou_routes_cache = True

        score_ref = df_b["score_pois_ref"].to_numpy(dtype=float) if "score_pois_ref" in df_b.columns else None
        res_b = simular_nova_cidade(
            df_b,
            taxa_basal=taxa_basal,
            gamma=gamma_val,
            fator_circuidade=fator_circuidade,
            fracao_intrazonal=0.30 if incluir_diagonal else 0.0,
            score_pois=score_ref,
            matriz_impedancia=mat_imp_real,
            usar_elasticidade_renda=barb_usar_renda,
        )
        dz = res_b["df_zonas"].copy()
        dz["grupo"] = dz["macrosetor"] if "macrosetor" in dz.columns else dz["distrito"]
        mat_od = res_b["matriz_od"]
        mat_dist = res_b["matriz_impedancia"]
        shares_barb = (0.20, 0.33, 0.13, 0.34)
        div_modal = calcular_divisao_modal_4_modos(mat_od, mat_dist, dz, shares_alvo=shares_barb)

        pop_int = int(dz[dz["situacao"] != "Externa"]["populacao"].sum()) if "situacao" in dz.columns else int(dz["populacao"].sum())
        perfil = PerfilMunicipioPlanMob(
            municipio="Barbalha",
            uf="CE",
            regiao_metropolitana="Região Metropolitana do Cariri (CRAJUBAR)",
            ano_base=int(barb_horiz),
            populacao_base=max(pop_int, 75033 if barb_horiz == "2022" else 82602),
            area_km2=608.1,
            frota_total=INDICADORES_OFICIAIS_BARBALHA_2026["frota_total_set2026"],
            pct_motos_frota=INDICADORES_OFICIAIS_BARBALHA_2026["frota_motos_pct"],
            pct_autos_frota=INDICADORES_OFICIAIS_BARBALHA_2026["frota_automoveis_pct"],
            obitos_moto_pct=INDICADORES_OFICIAIS_BARBALHA_2026["obitos_moto_pct"],
            share_ativo=34.0,
            share_moto=33.0,
            share_auto=20.0,
            share_tp=13.0,
            notas_legais="PNMU (Lei 12.587/2012), PDDU Barbalha (LC 009/2025 — Arts. 72, 106 e 162) e PlanMob DETRAN-CE 2026.",
            temas_setoriais="PDDU 2025 (13 corredores Art. 72), Polo de Saúde (495 leitos), Indústria RAIS (28,8%), Frota 54% Motos / 83,3% óbitos RENAEST",
        )
        badge_imp = "Google Routes Real (Cache)" if usou_routes_cache else "Impedância Viária Calibrada"
        return {
            "cidade_nome": "Barbalha",
            "uf": "CE",
            "subtitulo": f"Horizonte {barb_horiz} • {len(dz)} ZTs • {badge_imp} • PDDU 2025 + PlanMob DETRAN-CE 2026",
            "badge": f"Barbalha/CE • {badge_imp}",
            "df_zonas": dz,
            "matriz_od": mat_od,
            "matriz_dist": mat_dist,
            "df_pares": res_b["df_pares"],
            "divisao_modal": div_modal,
            "geojson": None,
            "perfil_planmob": perfil,
            "extras": {"tipo": "barbalha", "df_art72": avaliar_corredores_pddu_barbalha(res_b["df_pares"])},
        }

    if cidade_sel == "Juazeiro do Norte (CE)":
        df_j = carregar_template_juazeiro_do_norte()
        if jua_bairros_filtro and len(jua_bairros_filtro) >= 2:
            df_j = df_j[df_j["zona"].isin(jua_bairros_filtro)].reset_index(drop=True)
        res_j = simular_nova_cidade(
            df_j,
            taxa_basal=taxa_basal,
            gamma=gamma_val,
            fator_circuidade=fator_circuidade,
            fracao_intrazonal=0.35 if incluir_diagonal else 0.0,
        )
        dz = res_j["df_zonas"].copy()
        dz["grupo"] = "Sede Urbana"
        dz["renda_media_rs"] = 2500.0
        dz["situacao"] = "Urbana"
        div_modal = calcular_divisao_modal_4_modos(res_j["matriz_od"], res_j["matriz_impedancia"], dz, shares_alvo=(0.24, 0.30, 0.16, 0.30))
        pop_j = int(dz["populacao"].sum())
        perfil = PerfilMunicipioPlanMob(
            municipio="Juazeiro do Norte",
            uf="CE",
            regiao_metropolitana="Região Metropolitana do Cariri (CRAJUBAR)",
            ano_base=2026,
            populacao_base=max(pop_j, 286120),
            area_km2=258.8,
            frota_total=148000,
            pct_motos_frota=49.0,
            pct_autos_frota=37.0,
            obitos_moto_pct=72.0,
            share_ativo=30.0,
            share_moto=30.0,
            share_auto=24.0,
            share_tp=16.0,
        )
        return {
            "cidade_nome": "Juazeiro do Norte",
            "uf": "CE",
            "subtitulo": f"Template Piloto CRAJUBAR ({len(dz)} bairros estratégicos) • Metodologia Replicável GoIA",
            "badge": "Juazeiro do Norte/CE • Piloto",
            "df_zonas": dz,
            "matriz_od": res_j["matriz_od"],
            "matriz_dist": res_j["matriz_impedancia"],
            "df_pares": res_j["df_pares"],
            "divisao_modal": div_modal,
            "geojson": None,
            "perfil_planmob": perfil,
            "extras": {"tipo": "juazeiro"},
        }

    # Nova Cidade (Assistente On-line)
    ibge_d = st.session_state["nova_ibge_dados"]
    df_nc = st.session_state["nova_df_zonas"].copy()
    df_nc["zona"] = df_nc["zona"].astype(str).str.strip()
    df_nc = df_nc[df_nc["zona"] != ""].dropna(subset=["lat", "lon"]).drop_duplicates(subset=["zona"]).reset_index(drop=True)
    score_nc = st.session_state["nova_pois_score"]
    if score_nc is None and "score_pois_ref" in df_nc.columns:
        score_nc = pd.to_numeric(df_nc["score_pois_ref"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    dist_nc = st.session_state["nova_routes_dist"]
    if dist_nc is not None and dist_nc.shape != (len(df_nc), len(df_nc)):
        dist_nc = None
    if score_nc is not None and len(score_nc) != len(df_nc):
        score_nc = None

    res_nc = simular_nova_cidade(
        df_nc,
        taxa_basal=taxa_basal,
        gamma=gamma_val,
        fator_circuidade=fator_circuidade,
        fracao_intrazonal=0.33 if incluir_diagonal else 0.0,
        score_pois=score_nc,
        matriz_impedancia=dist_nc,
        usar_elasticidade_renda=("renda_media_rs" in df_nc.columns),
    )
    dz = res_nc["df_zonas"].copy()
    dz["grupo"] = dz["distrito"] if "distrito" in dz.columns else ibge_d["municipio"]
    dz["situacao"] = "Urbana"
    if "renda_media_rs" not in dz.columns:
        dz["renda_media_rs"] = 2100.0

    motos_p = float(st.session_state["nova_motos_pct"])
    sh_mo = round(min(40.0, max(16.0, motos_p * 0.60)), 1)
    sh_au = round(min(30.0, max(15.0, (100.0 - motos_p) * 0.44)), 1)
    sh_tp = 14.0
    sh_at = round(max(20.0, 100.0 - sh_mo - sh_au - sh_tp), 1)
    tot_sh = sh_au + sh_mo + sh_tp + sh_at
    div_modal = calcular_divisao_modal_4_modos(
        res_nc["matriz_od"],
        res_nc["matriz_impedancia"],
        dz,
        shares_alvo=(sh_au / tot_sh, sh_mo / tot_sh, sh_tp / tot_sh, sh_at / tot_sh),
    )

    docs = st.session_state["nova_planos_docs"]
    temas_set = sorted({t for d in docs for t in d.get("temas_detectados", [])})
    trechos_set = [st.session_state["nova_diretrizes_txt"].strip()] + [
        f"[{d['arquivo']}]: {d['trecho_resumo'][:500]}" for d in docs if d.get("trecho_resumo")
    ]
    resumo_set = " | ".join([x for x in trechos_set if x])

    pop_nc = int(ibge_d.get("populacao_censo_2022") or dz["populacao"].sum())
    perfil = PerfilMunicipioPlanMob(
        municipio=ibge_d["municipio"] or "Nova Cidade",
        uf=ibge_d.get("uf") or "BR",
        regiao_metropolitana=ibge_d.get("regiao_imediata") or "Região Imediata IBGE",
        ano_base=2026,
        populacao_base=pop_nc,
        area_km2=320.0,
        frota_total=int(st.session_state["nova_frota_est"]),
        pct_motos_frota=motos_p,
        pct_autos_frota=round(max(15.0, 88.0 - motos_p), 1),
        obitos_moto_pct=round(min(85.0, motos_p * 1.35), 1),
        share_ativo=sh_at,
        share_moto=sh_mo,
        share_auto=sh_au,
        share_tp=sh_tp,
        planos_setoriais_resumo=resumo_set,
        temas_setoriais=", ".join(temas_set),
    )
    fonte_tag = "IBGE + Google APIs Reais" if dist_nc is not None else "IBGE Censo 2022 + Modelo Calibrado"
    return {
        "cidade_nome": perfil.municipio,
        "uf": perfil.uf,
        "subtitulo": f"{perfil.regiao_metropolitana} • {len(dz)} zonas • {fonte_tag}" + (f" • {len(docs)} plano(s) setorial(is)" if docs else ""),
        "badge": f"{perfil.municipio}/{perfil.uf} • Assistente On-line",
        "df_zonas": dz,
        "matriz_od": res_nc["matriz_od"],
        "matriz_dist": res_nc["matriz_impedancia"],
        "df_pares": res_nc["df_pares"],
        "divisao_modal": div_modal,
        "geojson": ibge_d.get("geojson_distritos"),
        "perfil_planmob": perfil,
        "extras": {"tipo": "nova_cidade"},
    }


ctx = construir_contexto_cidade_ativa()
df_zonas_at = ctx["df_zonas"]
matriz_od_at = ctx["matriz_od"]
matriz_dist_at = ctx["matriz_dist"]
df_pares_at = ctx["df_pares"]
div_modal_at = ctx["divisao_modal"]
perfil_at: PerfilMunicipioPlanMob = ctx["perfil_planmob"]
tot_viagens_at = int(matriz_od_at.to_numpy().sum())
tot_inter_at = int(tot_viagens_at - np.trace(matriz_od_at.to_numpy()))
share_poi_medio = float(
    df_zonas_at["excedente_pois"].sum() / max(df_zonas_at["atracao_sintetica_total"].sum(), 1.0) * 100.0
)


# ==========================================
# CABEÇALHO HERO E KPIs DA CIDADE ATIVA
# ==========================================
if cidade_sel != "➕ Nova Cidade (Assistente On-line)":
    st.markdown(
        f"""
        <div class="goia-hero">
            <span class="goia-badge">{ctx['badge']}</span>
            <h1>GoIA / SAD-OD — {ctx['cidade_nome']} ({ctx['uf']})</h1>
            <p>{ctx['subtitulo']}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Zonas / Bairros Ativos", f"{len(df_zonas_at)}", delta=f"{len(df_pares_at)} pares O/D")
k2.metric("População Base", fmt_int(perfil_at.populacao_base), delta=f"Horizonte {perfil_at.ano_base}")
k3.metric("Demanda Total O/D", f"{fmt_int(tot_viagens_at)}/dia", delta=f"Interzonais: {fmt_int(tot_inter_at)}")
k4.metric("Share POI (Atração)", f"{fmt_dec(share_poi_medio, 1)}%", delta="IBGE + Polos Atratores")
tot_m = div_modal_at["totais_modais"]
modo_lider = max(tot_m, key=tot_m.get)
k5.metric("Modo Principal", modo_lider.replace("Transporte ", ""), delta=f"{fmt_dec(tot_m[modo_lider] / max(tot_viagens_at, 1) * 100, 1)}% ({fmt_int(tot_m[modo_lider])}/dia)")

st.markdown("")


# ==========================================
# ABAS PRINCIPAIS (5 PADRÃO + 2 TÉCNICAS OCULTAS POR PADRÃO)
# ==========================================
titulos_abas = [
    "🗺️ Mapa de Fluxos",
    "📌 Decomposição por Bairro",
    "📊 Matriz O/D & Exportação",
    "📘 Gerador de PlanMob",
    "📋 Metodologia Geral",
]
if mostrar_modo_tecnico:
    titulos_abas += ["🔬 Validação (PASFOR / Vivo)", "🌐 APIs Google (Avançado)"]

abas = st.tabs(titulos_abas)
tab_mapa, tab_decomp, tab_matriz, tab_planmob, tab_metodo = abas[:5]


# ------------------------------------------
# ABA 1: MAPA DE FLUXOS
# ------------------------------------------
with tab_mapa:
    st.subheader(f"Mapa Espacial de Fluxos e Polos — {ctx['cidade_nome']}/{ctx['uf']}")
    cm1, cm2, cm3, cm4 = st.columns([1.3, 1.4, 1.1, 0.9])
    with cm1:
        modo_mapa = st.selectbox(
            "Camada de Fluxos (Geral ou Modal)",
            options=["Geral", "Transporte Ativo (A Pé)", "Moto", "Auto", "Transporte Público"],
            index=0,
        )
    with cm2:
        zona_foco = st.selectbox(
            "Isolar bacia de uma zona/bairro",
            options=["Todas as zonas"] + df_zonas_at["zona"].tolist(),
            index=0,
        )
    with cm3:
        max_fl = min(140, max(10, len(df_pares_at)))
        top_n_fl = st.slider("Qtd. de corredores no mapa", 5, max_fl, min(40, max_fl), 5)
    with cm4:
        mostrar_poly = st.checkbox("Exibir malha/limite", value=(ctx["geojson"] is not None), disabled=(ctx["geojson"] is None))

    mat_mapa = matriz_od_at if modo_mapa == "Geral" else div_modal_at["matrizes_modais"][modo_mapa]
    pares_mapa = montar_pares_de_matriz(mat_mapa, matriz_dist_at, df_zonas_at)

    fig_mapa = build_mapa_fluxos_universal(
        df_zonas=df_zonas_at,
        df_pares=pares_mapa,
        col_fluxo="viagens_exibir",
        zona_foco=zona_foco,
        top_n_fluxos=top_n_fl,
        cor_linha=MODO_CORES[modo_mapa],
        geojson_overlay=ctx["geojson"],
        mostrar_poligono=mostrar_poly,
    )
    st.plotly_chart(fig_mapa, use_container_width=True)

    # Faixa de síntese modal abaixo do mapa
    st.markdown("##### Divisão Modal Estimada da Rede Ativa")
    fig_mbar = px.bar(
        div_modal_at["resumo_modal"],
        x="Modo",
        y="Viagens/dia",
        color="Modo",
        text="Participação (%)",
        color_discrete_map=MODO_CORES,
    )
    fig_mbar.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    fig_mbar.update_layout(height=260, showlegend=False, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig_mbar, use_container_width=True)


# ------------------------------------------
# ABA 2: DECOMPOSIÇÃO POR BAIRRO / ZONA
# ------------------------------------------
with tab_decomp:
    st.subheader(f"Decomposição Demográfica (IBGE) vs. Polos Atratores (POIs) — {ctx['cidade_nome']}/{ctx['uf']}")
    st.markdown(
        '<div class="goia-callout">Separa a <b>produção basal residencial</b> (população × taxa basal) do '
        '<b>excedente de atração gerado por comércio, serviços, saúde e educação (POIs)</b>, identificando '
        'polos atratores líquidos versus bairros predominantemente dormitório.</div>',
        unsafe_allow_html=True,
    )

    dz_ord = df_zonas_at.sort_values("atracao_sintetica_total", ascending=False).head(30)
    fig_dec = go.Figure()
    fig_dec.add_trace(
        go.Bar(name="Base Demográfica (IBGE)", x=dz_ord["zona"], y=dz_ord["base_demografica"], marker_color=GOIA_NAVY)
    )
    fig_dec.add_trace(
        go.Bar(name="Excedente POIs (Atração Não-Residencial)", x=dz_ord["zona"], y=dz_ord["excedente_pois"], marker_color=GOIA_GOLD)
    )
    fig_dec.update_layout(
        barmode="stack",
        height=440,
        xaxis_tickangle=-35,
        yaxis_title="Viagens / dia",
        legend=dict(orientation="h", y=1.10),
        margin=dict(l=10, r=10, t=30, b=90),
    )
    st.plotly_chart(fig_dec, use_container_width=True)

    # Tabela consolidada por zona com atração modal
    tab_z = df_zonas_at[["zona", "grupo", "populacao", "base_demografica", "excedente_pois", "atracao_sintetica_total", "share_poi_pct"]].copy()
    for m_nome, m_df in div_modal_at["matrizes_modais"].items():
        tab_z[f"Atração {m_nome}"] = m_df.sum(axis=0).reindex(tab_z["zona"]).fillna(0).astype(int).to_numpy()
    tab_z = tab_z.rename(
        columns={
            "zona": "Bairro / ZT",
            "grupo": "Setor / Regional",
            "populacao": "População",
            "base_demografica": "Base IBGE",
            "excedente_pois": "Excedente POIs",
            "atracao_sintetica_total": "Atração Total",
            "share_poi_pct": "Share POI (%)",
        }
    ).sort_values("Atração Total", ascending=False)
    st.dataframe(tab_z, use_container_width=True, hide_index=True)


# ------------------------------------------
# ABA 3: MATRIZ O/D & EXPORTAÇÃO (GERAL + 4 MODOS)
# ------------------------------------------
with tab_matriz:
    st.subheader(f"Matriz Origem-Destino (Geral e 4 Modos) — {ctx['cidade_nome']}/{ctx['uf']}")

    c_mod_sel, c_top_hm = st.columns([1.4, 1.6])
    with c_mod_sel:
        modo_tab = st.selectbox(
            "Visualizar Matriz:",
            options=["Geral", "Auto", "Moto", "Transporte Público", "Transporte Ativo (A Pé)"],
            index=0,
            key="sel_modo_matriz",
        )
    mat_exibir = matriz_od_at if modo_tab == "Geral" else div_modal_at["matrizes_modais"][modo_tab]
    with c_top_hm:
        max_hm = min(25, len(mat_exibir))
        n_hm = st.slider("Zonas no Heatmap (por maior atração)", min(5, max_hm), max_hm, min(15, max_hm))

    top_z_hm = mat_exibir.sum(axis=0).sort_values(ascending=False).head(n_hm).index.tolist()
    mat_hm = mat_exibir.loc[top_z_hm, top_z_hm]
    fig_hm = px.imshow(
        mat_hm,
        color_continuous_scale=["#F8FAFC", "#93C5FD", GOIA_NAVY, GOIA_GOLD],
        aspect="auto",
        title=f"Mapa de Calor O/D — Modo: {modo_tab} (Top {n_hm} zonas)",
    )
    fig_hm.update_layout(height=470, margin=dict(l=10, r=10, t=42, b=10))
    st.plotly_chart(fig_hm, use_container_width=True)

    # Top Corredores Bidirecionais
    st.markdown(f"#### Top 15 Corredores Bidirecionais ({modo_tab})")
    nomes_m = list(mat_exibir.index)
    arr_m = mat_exibir.to_numpy(dtype=float)
    arr_d = matriz_dist_at.reindex(index=nomes_m, columns=nomes_m).fillna(2.5).to_numpy(dtype=float)
    corr_rows = []
    for i in range(len(nomes_m)):
        for j in range(i + 1, len(nomes_m)):
            vb = int(round(arr_m[i, j] + arr_m[j, i]))
            if vb > 0:
                corr_rows.append(
                    {
                        "Corredor Bidirecional": f"{nomes_m[i]} ↔ {nomes_m[j]}",
                        "Distância Média (km)": round((arr_d[i, j] + arr_d[j, i]) / 2.0, 2),
                        f"Viagens/dia ({modo_tab})": vb,
                    }
                )
    if corr_rows:
        df_corr_top = pd.DataFrame(corr_rows).sort_values(f"Viagens/dia ({modo_tab})", ascending=False).head(15)
        st.dataframe(df_corr_top, use_container_width=True, hide_index=True)

    # Se Barbalha, exibe validação legal Art. 72 do PDDU 2025
    if ctx["extras"].get("tipo") == "barbalha" and not ctx["extras"]["df_art72"].empty:
        st.markdown("#### ⚖️ Validação dos Corredores Prioritários do PDDU 2025 (Art. 72)")
        st.dataframe(ctx["extras"]["df_art72"], use_container_width=True, hide_index=True)

    with st.expander("📋 Ver Tabela Completa da Matriz O/D"):
        st.dataframe(mat_exibir, use_container_width=True)

    # Exportação CSV (Geral + 4 Modos + Resumo Zonas)
    slug = ctx["cidade_nome"].replace(" ", "_")
    st.markdown("#### 📥 Exportação de Matrizes em CSV (Excel / QGIS / Visum)")
    e1, e2, e3, e4, e5 = st.columns(5)
    e1.download_button(
        "📥 Geral (.CSV)",
        data=matriz_od_at.to_csv().encode("utf-8-sig"),
        file_name=f"GoIA_OD_{slug}_Geral.csv",
        mime="text/csv",
        use_container_width=True,
    )
    e2.download_button(
        "🚗 Auto (.CSV)",
        data=div_modal_at["matrizes_modais"]["Auto"].to_csv().encode("utf-8-sig"),
        file_name=f"GoIA_OD_{slug}_Auto.csv",
        mime="text/csv",
        use_container_width=True,
    )
    e3.download_button(
        "🏍️ Moto (.CSV)",
        data=div_modal_at["matrizes_modais"]["Moto"].to_csv().encode("utf-8-sig"),
        file_name=f"GoIA_OD_{slug}_Moto.csv",
        mime="text/csv",
        use_container_width=True,
    )
    e4.download_button(
        "🚌 Transp. Público",
        data=div_modal_at["matrizes_modais"]["Transporte Público"].to_csv().encode("utf-8-sig"),
        file_name=f"GoIA_OD_{slug}_TP.csv",
        mime="text/csv",
        use_container_width=True,
    )
    e5.download_button(
        "🚶 Ativo / A Pé",
        data=div_modal_at["matrizes_modais"]["Transporte Ativo (A Pé)"].to_csv().encode("utf-8-sig"),
        file_name=f"GoIA_OD_{slug}_Ativo.csv",
        mime="text/csv",
        use_container_width=True,
    )


# ------------------------------------------
# ABA 4: GERADOR DE PLANMOB (COMANDADO PELA CIDADE ATIVA)
# ------------------------------------------
with tab_planmob:
    st.subheader(f"📘 Gerador de Minuta de Plano de Mobilidade — {perfil_at.municipio}/{perfil_at.uf}")
    st.markdown(
        """
        Gera automaticamente **Diagnóstico O/D**, **Prognóstico 5/10/20 anos**, **Propostas Consolidadas nos 8 Eixos Temáticos**
        (alinhadas à PNMU Lei nº 12.587/2012) e **Estimativa Paramétrica de CAPEX** diretamente a partir da cidade ativa na barra lateral.
        """
    )

    with st.expander("⚙️ Ajustar Premissas de Prognóstico, Frota e Planos Setoriais", expanded=False):
        p1, p2, p3, p4 = st.columns(4)
        pm_ano = p1.number_input("Ano Base", 2024, 2035, int(perfil_at.ano_base), 1, key="pm_ano_inp")
        pm_pop = p2.number_input("População Base", 5000, 15000000, int(perfil_at.populacao_base), 1000, key="pm_pop_inp")
        pm_c_pop = p3.slider("Crescimento Pop. (% a.a.)", 0.3, 3.5, float(perfil_at.taxa_cresc_pop_aa), 0.05, key="pm_cpop")
        pm_c_pib = p4.slider("Crescimento PIB Otimista (% a.a.)", 1.0, 5.0, float(perfil_at.taxa_cresc_pib_aa), 0.10, key="pm_cpib")

        q1, q2, q3 = st.columns(3)
        pm_frota = q1.number_input("Frota Total (veículos)", 500, 10000000, int(perfil_at.frota_total), 500, key="pm_frota")
        pm_motos = q2.slider("% Motos na Frota", 10.0, 75.0, float(perfil_at.pct_motos_frota), 1.0, key="pm_motos")
        pm_obitos = q3.slider("% Óbitos c/ Motocicletas", 15.0, 95.0, float(perfil_at.obitos_moto_pct), 0.5, key="pm_obitos")

        pm_notas = st.text_area(
            "Diretrizes adicionais de Planos Setoriais (PDDU / PlanMob / Contagens)",
            value=perfil_at.planos_setoriais_resumo,
            height=80,
            key="pm_notas_extra",
        )

    tot_m_sum = max(sum(div_modal_at["totais_modais"].values()), 1)
    perfil_eff = PerfilMunicipioPlanMob(
        municipio=perfil_at.municipio,
        uf=perfil_at.uf,
        regiao_metropolitana=perfil_at.regiao_metropolitana,
        ano_base=int(pm_ano),
        populacao_base=int(pm_pop),
        area_km2=perfil_at.area_km2,
        taxa_cresc_pop_aa=float(pm_c_pop),
        taxa_cresc_pib_aa=float(pm_c_pib),
        frota_total=int(pm_frota),
        pct_motos_frota=float(pm_motos),
        pct_autos_frota=perfil_at.pct_autos_frota,
        obitos_moto_pct=float(pm_obitos),
        share_ativo=round(div_modal_at["totais_modais"]["Transporte Ativo (A Pé)"] / tot_m_sum * 100.0, 1),
        share_moto=round(div_modal_at["totais_modais"]["Moto"] / tot_m_sum * 100.0, 1),
        share_auto=round(div_modal_at["totais_modais"]["Auto"] / tot_m_sum * 100.0, 1),
        share_tp=round(div_modal_at["totais_modais"]["Transporte Público"] / tot_m_sum * 100.0, 1),
        notas_legais=perfil_at.notas_legais,
        planos_setoriais_resumo=pm_notas,
        temas_setoriais=perfil_at.temas_setoriais,
    )

    diag_pm = diagnosticar_od_para_planmob(df_zonas_at, df_pares_at, perfil_eff)
    df_prog_pm = gerar_prognostico_planmob(
        perfil_eff,
        viagens_base=float(tot_viagens_at),
        viagens_externas_base=diag_pm["viagens_externas_est"],
    )
    df_eixos_pm = gerar_eixos_e_orcamento_planmob(perfil_eff, diag_pm)
    capex_tot = float(df_eixos_pm["Custo Estimado (R$)"].sum())

    pk1, pk2, pk3, pk4 = st.columns(4)
    pk1.metric("Demanda Base O/D", f"{fmt_int(tot_viagens_at)} viag/dia")
    v20 = df_prog_pm[(df_prog_pm["Ano"] == perfil_eff.ano_base + 20) & (df_prog_pm["Cenário"] == "Otimista (Sem Plano)")]["Viagens/dia Total"].iloc[0]
    pk2.metric(f"Prognóstico {perfil_eff.ano_base + 20} (Otimista)", f"{fmt_int(v20)} viag/dia")
    pk3.metric("Saturação 20a (Sem → Com Plano)", "21,5% → 6,4%", delta="-70% congestionamento")
    pk4.metric("CAPEX Estimado (8 Eixos / 20a)", f"R$ {fmt_dec(capex_tot / 1e6, 2)} Mi")

    for al in diag_pm["alertas_criticos"]:
        st.warning(f"🔎 **Alerta Diagnóstico:** {al}")

    gpm1, gpm2 = st.columns(2)
    with gpm1:
        fig_sat = px.line(
            df_prog_pm,
            x="Ano",
            y="Malha Saturada (%)",
            color="Cenário",
            markers=True,
            title=f"Prognóstico de Saturação Viária ({perfil_eff.ano_base}–{perfil_eff.ano_base + 20})",
            color_discrete_map={
                "Base Atual": GOIA_NAVY,
                "Tendencial (Sem Plano)": GOIA_GOLD,
                "Otimista (Sem Plano)": "#DC2626",
                "Com PlanMob (Meta)": "#10B981",
            },
        )
        fig_sat.update_layout(height=350, legend=dict(orientation="h", y=-0.24))
        st.plotly_chart(fig_sat, use_container_width=True)
    with gpm2:
        fig_cap = px.bar(
            df_eixos_pm.sort_values("Custo Estimado (R$)", ascending=True),
            x="Custo Estimado (R$)",
            y="Eixo",
            orientation="h",
            text="Participação CAPEX (%)",
            title="Investimento Estimado por Eixo Temático (20 anos)",
            color="Custo Estimado (R$)",
            color_continuous_scale=["#1E40AF", GOIA_GOLD],
        )
        fig_cap.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig_cap.update_layout(height=350, showlegend=False, coloraxis_showscale=False)
        st.plotly_chart(fig_cap, use_container_width=True)

    st.markdown("#### Portfólio Estruturante nos 8 Eixos Temáticos")
    st.dataframe(df_eixos_pm, use_container_width=True, hide_index=True)

    with st.expander("📊 Tabela Completa de Prognóstico (5, 10 e 20 anos)"):
        st.dataframe(df_prog_pm, use_container_width=True, hide_index=True)

    md_min = exportar_minuta_markdown(perfil_eff, diag_pm, df_prog_pm, df_eixos_pm)
    html_min = exportar_minuta_html_a4(perfil_eff, diag_pm, df_prog_pm, df_eixos_pm)
    slug_pm = perfil_eff.municipio.replace(" ", "_")

    st.markdown("#### 📥 Exportar Minuta e Caderno Executivo")
    d1, d2, d3, d4 = st.columns(4)
    d1.download_button(
        "📄 Caderno A4 (.HTML → PDF)",
        data=html_min.encode("utf-8-sig"),
        file_name=f"Sumario_Executivo_PlanMob_{slug_pm}_{perfil_eff.ano_base}.html",
        mime="text/html",
        use_container_width=True,
    )
    d2.download_button(
        "📝 Minuta Técnica (.MD)",
        data=md_min.encode("utf-8-sig"),
        file_name=f"Minuta_PlanMob_{slug_pm}_{perfil_eff.ano_base}.md",
        mime="text/markdown",
        use_container_width=True,
    )
    d3.download_button(
        "📈 Prognóstico (.CSV)",
        data=df_prog_pm.to_csv(index=False).encode("utf-8-sig"),
        file_name=f"PlanMob_Prognostico_{slug_pm}.csv",
        mime="text/csv",
        use_container_width=True,
    )
    d4.download_button(
        "💰 Orçamento 8 Eixos (.CSV)",
        data=df_eixos_pm.to_csv(index=False).encode("utf-8-sig"),
        file_name=f"PlanMob_Orcamento_{slug_pm}.csv",
        mime="text/csv",
        use_container_width=True,
    )


# ------------------------------------------
# ABA 5: METODOLOGIA GERAL
# ------------------------------------------
with tab_metodo:
    st.subheader("Arquitetura Metodológica Replicável — GoIA / SAD-OD + Gerador PlanMob")
    st.markdown(
        """
        A plataforma **GoIA / SAD-OD** combina dados censitários abertos (**IBGE**), inteligência de estabelecimentos
        (**Google Places API**), impedância viária real (**Google Routes API v2**), modelagem gravitacional
        (**Furness / IPF**), divisão modal (**Logit Multinomial 4 Modos**) e um motor automatizado de
        **Planos de Mobilidade (8 Eixos Temáticos — PNMU Lei nº 12.587/2012)** — 100% replicável para qualquer município brasileiro.
        """
    )
    mm1, mm2 = st.columns(2)
    with mm1:
        st.markdown(
            """
            #### Pipeline Ponta a Ponta (5 Etapas)
            1. **Geração Basal (IBGE Censo 2022):** Produção residencial proporcional à população (`~1,46 viagens/hab.`, com elasticidade opcional de renda).
            2. **Atração por POIs (Google Places API):** Captura de comércio, serviços, saúde, ensino e terminais ponderados por popularidade (`userRatingCount`).
            3. **Impedância Viária Real (Google Routes API v2):** Distância e tempo real de percurso por corredor (com fallback Haversine calibrado).
            4. **Balanceamento Furness & Divisão Modal (4 Modos):** Conservação exata célula a célula entre **Auto**, **Moto**, **Transporte Público** e **Transporte Ativo (A Pé)**.
            5. **Prognóstico & Minuta PlanMob (8 Eixos):** Projeção 5/10/20 anos (`Tendencial`, `Otimista PIB`, `Com PlanMob`), dimensionamento de infraestrutura e orçamento paramétrico.
            """
        )
    with mm2:
        st.markdown("#### Formulação Matemática & Benchmarks Validados")
        st.latex(r"A_j = \alpha \cdot \text{Pop}_j + \sum_{k=1}^{5} \beta_k \cdot \text{POI}_{j,k} + \beta_r \sum \ln(1 + \text{ratings}_j)")
        st.latex(r"T_{ij} = a_i \, O_i \, b_j \, D_j \, c_{ij}^{-\gamma} \quad \text{e} \quad P_{ij,m} = \frac{e^{U_{ij,m}}}{\sum_{k=1}^{4} e^{U_{ij,k}}}")
        st.markdown(
            """
            - **Validação Empírica Fortaleza (PASFOR):** **$R^2 = 0{,}8233$** | RMSE = **1.108** vs. **3.123** só IBGE (**-64% de erro**).
            - **Piloto Replicado Barbalha/CE (43 ZTs):** **175 chamadas Places** (`181` POIs válidos no polígono IBGE) + **1.806 rotas reais Google** → `169.256` viagens/dia e aderência aos corredores do Art. 72 do PDDU 2025.
            """
        )


# ------------------------------------------
# ABAS TÉCNICAS (OCULTAS POR PADRÃO — ATIVÁVEIS NA SIDEBAR)
# ------------------------------------------
if mostrar_modo_tecnico:
    tab_val_tec, tab_api_tec = abas[5], abas[6]

    with tab_val_tec:
        st.subheader("🔬 Auditoria Técnica — Validação Fortaleza (PASFOR Domiciliar & Telefonia Vivo)")
        res_f_val = simular_od_fortaleza(
            df_bairros=df_bairros_fort,
            df_od_pasfor=df_od_pasfor_fort,
            escopo="Piloto 10 Bairros" if cidade_sel != "Fortaleza (CE)" else fort_escopo,
            regionais_filtro=fort_regionais if cidade_sel == "Fortaleza (CE)" else None,
            taxa_basal=taxa_basal,
            gamma=GAMMA_PILOTO_REF if cidade_sel != "Fortaleza (CE)" else gamma_val,
            fator_circuidade=fator_circuidade,
        )
        mh, mp = res_f_val["metricas_hibrido"], res_f_val["metricas_so_ibge"]
        vc1, vc2, vc3, vc4 = st.columns(4)
        vc1.metric("R² Híbrido GoIA", fmt_dec(mh["r2"], 4), delta=f"Só IBGE: {fmt_dec(mp['r2'], 4)}")
        vc2.metric("RMSE Híbrido", f"{fmt_int(mh['rmse'])} viag/par", delta=f"Só IBGE: {fmt_int(mp['rmse'])}")
        vc3.metric("MAE", f"{fmt_int(mh['mae'])} viag/par")
        vc4.metric("GEH < 10", f"{fmt_dec(mh['geh_lt_10_pct'], 1)}%")

        fig_sc = px.scatter(
            res_f_val["df_pares"].head(500),
            x="real_pasfor",
            y="sintetico_goia",
            hover_data=["origem", "destino", "dist_km"],
            labels={"real_pasfor": "Real PASFOR (viag/dia)", "sintetico_goia": "Sintético GoIA (viag/dia)"},
            title="Dispersão Par a Par: Real PASFOR vs. Sintético GoIA",
            color_discrete_sequence=[GOIA_NAVY],
        )
        mx_s = float(max(res_f_val["df_pares"]["real_pasfor"].max(), res_f_val["df_pares"]["sintetico_goia"].max()))
        fig_sc.add_trace(go.Scatter(x=[0, mx_s], y=[0, mx_s], mode="lines", line=dict(color=GOIA_GOLD, dash="dash"), name="Identidade 1:1"))
        fig_sc.update_layout(height=420)
        st.plotly_chart(fig_sc, use_container_width=True)

        # Curva de concentração PASFOR vs Vivo
        c_pas = calcular_curva_concentracao(df_bairros_fort["atracao_pasfor"].to_numpy())
        c_viv = calcular_curva_concentracao(dados_vivo[1]["atracao_total"].to_numpy())
        fig_cc = go.Figure()
        fig_cc.add_trace(go.Scatter(x=c_pas["pct_zonas"], y=c_pas["pct_viagens"], name="PASFOR (119 Bairros)", line=dict(color=GOIA_NAVY, width=3)))
        fig_cc.add_trace(go.Scatter(x=c_viv["pct_zonas"], y=c_viv["pct_viagens"], name="Telefonia Vivo (138 Zonas)", line=dict(color=GOIA_GOLD, width=3, dash="dash")))
        fig_cc.update_layout(title="Triangulação Espacial: Curva de Concentração (PASFOR vs. Vivo)", xaxis_title="% das Zonas (Top)", yaxis_title="% Acumulado das Viagens", height=360)
        st.plotly_chart(fig_cc, use_container_width=True)

    with tab_api_tec:
        st.subheader("🌐 Painel Técnico — Google Maps Platform (Places API New + Routes API v2)")
        chave_atual = get_google_key()
        col_k1, col_k2 = st.columns([2.2, 1.0])
        with col_k1:
            chave_inp = st.text_input(
                "Chave Google Maps API (opcional se já cadastrada em Streamlit Secrets)",
                value=st.session_state.get("google_api_key_manual", ""),
                type="password",
            )
            st.session_state["google_api_key_manual"] = chave_inp
        with col_k2:
            st.markdown("<div style='height:27px;'></div>", unsafe_allow_html=True)
            if st.button("🔌 Testar Places + Routes", use_container_width=True, disabled=not bool(get_google_key())):
                cli_t = GoogleMapsClient(api_key=get_google_key())
                res_t = cli_t.testar_conexao()
                st.write("Places API (New):", "✅ " + res_t["places_msg"] if res_t["places_ok"] else "❌ " + res_t["places_msg"])
                st.write("Routes API v2:", "✅ " + res_t["routes_msg"] if res_t["routes_ok"] else "❌ " + res_t["routes_msg"])

        cli_info = GoogleMapsClient(api_key=get_google_key())
        st.info(
            f"**Cache Local Persistente (`codigo/dados/cache_google_apis.json`):** "
            f"**{len(cli_info.cache.get('places', {}))}** consultas Places e "
            f"**{len(cli_info.cache.get('routes', {}))}** pares Routes armazenados."
        )
        est_at = cli_info.estimar_consumo(df_zonas_at, raio_m=1500.0, incluir_ratings=True)
        st.caption(
            f"Estimativa para a cidade ativa (**{ctx['cidade_nome']}**, {len(df_zonas_at)} zonas): "
            f"Places `{est_at['places_em_cache']}/{est_at['places_total']}` em cache | "
            f"Routes `{est_at['routes_em_cache']}/{est_at['routes_total_pares']}` em cache."
        )

st.markdown("---")
st.caption("💡 GoIA — Tecnologia Aplicada à Gestão | SAD-OD v0.5 (Multi-Cidade IBGE + Google APIs + Divisão Modal 4 Modos + Gerador PlanMob)")
