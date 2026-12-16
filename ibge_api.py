"""
GoIA / SAD-OD — Cliente Oficial das APIs Públicas do IBGE (100% Gratuito, sem API Key)

Consulta diretamente:
  1. API de Localidades v1: distritos oficiais de qualquer município brasileiro
  2. API de Agregados v3 (SIDRA Censo 2022 — Tabela 9923): população oficial do município e distritos
  3. API de Malhas Geográficas v3: polígonos GeoJSON oficiais do município e seus distritos
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import requests

IBGE_LOCALIDADES_URL = "https://servicodados.ibge.gov.br/api/v1/localidades"
IBGE_AGREGADOS_URL = "https://servicodados.ibge.gov.br/api/v3/agregados"
IBGE_MALHAS_URL = "https://servicodados.ibge.gov.br/api/v3/malhas"

COD_IBGE_BARBALHA = "2301901"
COD_IBGE_JUAZEIRO_NORTE = "2307304"
COD_IBGE_CRATO = "2304202"
COD_IBGE_FORTALEZA = "2304400"


def consultar_municipio_ibge(cod_ibge: str, timeout: int = 20) -> Dict[str, Any]:
    """
    Busca dados oficiais do IBGE (Censo 2022 + distritos + malha GeoJSON distrital)
    para qualquer município brasileiro pelo código IBGE de 7 dígitos.
    """
    cod = str(cod_ibge).strip()
    resultado: Dict[str, Any] = {
        "cod_ibge": cod,
        "municipio": "",
        "uf": "",
        "populacao_censo_2022": None,
        "distritos": [],
        "geojson_distritos": None,
        "erros": [],
    }

    # 1. Metadados do município
    try:
        r_mun = requests.get(f"{IBGE_LOCALIDADES_URL}/municipios/{cod}", timeout=timeout)
        if r_mun.status_code == 200:
            data_m = r_mun.json()
            resultado["municipio"] = data_m.get("nome", "")
            resultado["uf"] = (
                data_m.get("microrregiao", {})
                .get("mesorregiao", {})
                .get("UF", {})
                .get("sigla", "")
            )
    except Exception as exc:
        resultado["erros"].append(f"Localidades município: {exc}")

    # 2. Lista oficial de distritos
    distritos_map: Dict[str, str] = {}
    try:
        r_dist = requests.get(f"{IBGE_LOCALIDADES_URL}/municipios/{cod}/distritos", timeout=timeout)
        if r_dist.status_code == 200:
            for d in r_dist.json():
                did = str(d.get("id", ""))
                dnome = str(d.get("nome", ""))
                if did:
                    distritos_map[did] = dnome
                    resultado["distritos"].append({"id_distrito": did, "nome": dnome, "populacao_2022": None})
    except Exception as exc:
        resultado["erros"].append(f"Localidades distritos: {exc}")

    # 3. População Censo 2022 — Tabela 9923 (Município N6)
    try:
        url_pop_mun = f"{IBGE_AGREGADOS_URL}/9923/periodos/2022/variaveis/93?localidades=N6[{cod}]"
        r_pop = requests.get(url_pop_mun, timeout=timeout)
        if r_pop.status_code == 200:
            js = r_pop.json()
            series = js[0]["resultados"][0]["series"]
            if series:
                val = series[0]["serie"].get("2022")
                if val is not None and str(val).isdigit():
                    resultado["populacao_censo_2022"] = int(val)
    except Exception as exc:
        resultado["erros"].append(f"SIDRA 9923 município: {exc}")

    # 4. População Censo 2022 por Distrito (N10) — se disponível na Tabela 9923
    if distritos_map:
        try:
            ids_str = ",".join(distritos_map.keys())
            url_pop_d = f"{IBGE_AGREGADOS_URL}/9923/periodos/2022/variaveis/93?localidades=N10[{ids_str}]"
            r_pd = requests.get(url_pop_d, timeout=timeout)
            if r_pd.status_code == 200:
                js_d = r_pd.json()
                series_d = js_d[0]["resultados"][0]["series"]
                pop_by_id = {}
                for s in series_d:
                    loc_id = str(s.get("localidade", {}).get("id", ""))
                    val = s.get("serie", {}).get("2022")
                    if loc_id and val is not None and str(val).isdigit():
                        pop_by_id[loc_id] = int(val)
                for item in resultado["distritos"]:
                    if item["id_distrito"] in pop_by_id:
                        item["populacao_2022"] = pop_by_id[item["id_distrito"]]
        except Exception as exc:
            resultado["erros"].append(f"SIDRA 9923 distritos: {exc}")

    # 5. Malha GeoJSON oficial do município (API de Malhas v3)
    try:
        url_geo = (
            f"{IBGE_MALHAS_URL}/municipios/{cod}"
            f"?formato=application/vnd.geo+json&qualidade=intermediaria"
        )
        r_geo = requests.get(url_geo, timeout=timeout)
        if r_geo.status_code == 200:
            geo = r_geo.json()
            if isinstance(geo, dict) and geo.get("features"):
                for feat in geo["features"]:
                    props = feat.setdefault("properties", {})
                    props["nome_distrito"] = resultado["municipio"] or f"Município {cod}"
                resultado["geojson_distritos"] = geo
    except Exception as exc:
        resultado["erros"].append(f"Malha GeoJSON IBGE: {exc}")

    return resultado
