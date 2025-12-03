import json
import os
import sqlite3
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import pydeck as pdk
import requests
import streamlit as st

DATASETS = {
    "weather": {"id": "O-A0001-001", "label": "自動氣象站 (氣溫/風速)", "type": "weather"},
    "rainfall": {"id": "O-A0002-001", "label": "自動雨量站", "type": "rainfall"},
    "radar": {"id": "O-A0058-003", "label": "雷達回波圖-臺灣", "type": "radar"},
}

DB_PATH = os.getenv("CWA_CACHE_DB", "cwa_cache.db")


def _default_token() -> str:
    try:
        return st.secrets["CWA_TOKEN"]
    except Exception:
        pass
    return os.getenv("CWA_TOKEN") or "CWA-627ED87D-0E91-44B2-9D8C-EF1BE406D350"


DEFAULT_TOKEN = _default_token()


@st.cache_resource
def get_db_conn(path: str = DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(path, check_same_thread=False)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS cache (
            dataset TEXT NOT NULL,
            fetched_at TEXT NOT NULL,
            payload TEXT NOT NULL
        )
        """
    )
    conn.commit()
    return conn


def save_cache(dataset_id: str, data: Dict[str, Any]) -> None:
    conn = get_db_conn()
    conn.execute(
        "INSERT INTO cache (dataset, fetched_at, payload) VALUES (?, ?, ?)",
        (dataset_id, datetime.utcnow().isoformat(), json.dumps(data)),
    )
    conn.commit()


def load_cache(dataset_id: str, ttl_minutes: int) -> Optional[Tuple[Dict[str, Any], str]]:
    conn = get_db_conn()
    row = conn.execute(
        "SELECT payload, fetched_at FROM cache WHERE dataset = ? ORDER BY fetched_at DESC LIMIT 1",
        (dataset_id,),
    ).fetchone()
    if not row:
        return None
    payload, fetched_at = row
    try:
        ts = datetime.fromisoformat(fetched_at)
    except ValueError:
        return None
    if datetime.utcnow() - ts > timedelta(minutes=ttl_minutes):
        return None
    try:
        data = json.loads(payload)
    except json.JSONDecodeError:
        return None
    return data, fetched_at


def fetch_remote(meta: Dict[str, str], token: str, verify_ssl: bool) -> Dict[str, Any]:
    if meta["type"] == "radar":
        url = f"https://opendata.cwa.gov.tw/fileapi/v1/opendataapi/{meta['id']}"
        params = {"Authorization": token, "downloadType": "WEB", "format": "JSON"}
    else:
        url = f"https://opendata.cwa.gov.tw/api/v1/rest/datastore/{meta['id']}"
        params = {"Authorization": token}
    resp = requests.get(url, params=params, timeout=20, verify=verify_ssl)
    resp.raise_for_status()
    data = resp.json()
    if meta["type"] != "radar" and not data.get("success"):
        raise RuntimeError("CWA 回傳 success=false，請確認 token 或稍後再試。")
    save_cache(meta["id"], data)
    return data


def fetch_dataset(
    dataset_key: str, token: str, ttl_minutes: int, force_refresh: bool, verify_ssl: bool
) -> Tuple[Dict[str, Any], str, bool]:
    meta = DATASETS[dataset_key]
    if not force_refresh:
        cached = load_cache(meta["id"], ttl_minutes)
        if cached:
            data, fetched_at = cached
            return data, fetched_at, True
    data = fetch_remote(meta, token, verify_ssl)
    return data, datetime.utcnow().isoformat(), False


def safe_float(value: Any) -> Optional[float]:
    if value in (None, "-99", " ", ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def pick_wgs84_coordinate(station: Dict[str, Any]) -> Tuple[Optional[float], Optional[float]]:
    coords = station.get("GeoInfo", {}).get("Coordinates", [])
    target = None
    for c in coords:
        if c.get("CoordinateName") == "WGS84":
            target = c
            break
    if not target and coords:
        target = coords[0]
    if not target:
        return None, None
    return safe_float(target.get("StationLatitude")), safe_float(target.get("StationLongitude"))


def parse_weather_station(station: Dict[str, Any]) -> Dict[str, Any]:
    weather = station.get("WeatherElement", {}) or {}
    now = weather.get("Now", {}) or {}
    gust_info = weather.get("GustInfo", {}) or {}
    lat, lon = pick_wgs84_coordinate(station)
    obs_time = station.get("ObsTime", {}).get("DateTime")
    return {
        "station_name": station.get("StationName"),
        "station_id": station.get("StationId"),
        "county": station.get("GeoInfo", {}).get("CountyName"),
        "town": station.get("GeoInfo", {}).get("TownName"),
        "latitude": lat,
        "longitude": lon,
        "weather": weather.get("Weather"),
        "precipitation": safe_float(now.get("Precipitation")),
        "wind_direction": safe_float(weather.get("WindDirection")),
        "wind_speed": safe_float(weather.get("WindSpeed")),
        "gust_speed": safe_float(gust_info.get("PeakGustSpeed")),
        "air_temperature": safe_float(weather.get("AirTemperature")),
        "relative_humidity": safe_float(weather.get("RelativeHumidity")),
        "air_pressure": safe_float(weather.get("AirPressure")),
        "obs_time": pd.to_datetime(obs_time) if obs_time else None,
    }


def parse_rain_station(station: Dict[str, Any]) -> Dict[str, Any]:
    rainfall = station.get("RainfallElement", {}) or {}

    def get_precip(key: str) -> Optional[float]:
        return safe_float(rainfall.get(key, {}).get("Precipitation"))

    lat, lon = pick_wgs84_coordinate(station)
    obs_time = station.get("ObsTime", {}).get("DateTime")
    return {
        "station_name": station.get("StationName"),
        "station_id": station.get("StationId"),
        "county": station.get("GeoInfo", {}).get("CountyName"),
        "town": station.get("GeoInfo", {}).get("TownName"),
        "latitude": lat,
        "longitude": lon,
        "rain_10min": get_precip("Past10Min"),
        "rain_1hr": get_precip("Past1hr"),
        "rain_3hr": get_precip("Past3hr"),
        "rain_6hr": get_precip("Past6Hr"),
        "rain_12hr": get_precip("Past12hr"),
        "rain_24hr": get_precip("Past24hr"),
        "rain_2days": get_precip("Past2days"),
        "rain_3days": get_precip("Past3days"),
        "obs_time": pd.to_datetime(obs_time) if obs_time else None,
    }


def build_weather_df(data: Dict[str, Any]) -> pd.DataFrame:
    stations = data.get("records", {}).get("Station", [])
    if not stations:
        raise RuntimeError("找不到氣象站資料。")
    rows = [parse_weather_station(station) for station in stations]
    df = pd.DataFrame(rows)
    df.sort_values(by="obs_time", ascending=False, inplace=True, ignore_index=True)
    return df


def build_rain_df(data: Dict[str, Any]) -> pd.DataFrame:
    stations = data.get("records", {}).get("Station", [])
    if not stations:
        raise RuntimeError("找不到雨量站資料。")
    rows = [parse_rain_station(station) for station in stations]
    df = pd.DataFrame(rows)
    df.sort_values(by="obs_time", ascending=False, inplace=True, ignore_index=True)
    return df


def render_map(df: pd.DataFrame, dataset_key: str) -> None:
    map_df = df.dropna(subset=["latitude", "longitude"])
    if map_df.empty:
        st.info("目前沒有可繪製地圖的站點。")
        return
    map_df = map_df.copy()

    def temp_to_color(temp: Optional[float]) -> List[int]:
        if temp is None or pd.isna(temp):
            return [160, 160, 160, 180]
        if temp >= 30:
            return [255, 87, 34, 180]
        if temp >= 25:
            return [255, 167, 38, 180]
        if temp >= 20:
            return [76, 175, 80, 180]
        if temp >= 10:
            return [33, 150, 243, 180]
        return [63, 81, 181, 180]

    def rain_to_color(rain: Optional[float]) -> List[int]:
        if rain is None or pd.isna(rain):
            return [170, 170, 170, 180]
        if rain >= 50:
            return [76, 0, 153, 200]
        if rain >= 20:
            return [3, 155, 229, 200]
        if rain >= 5:
            return [0, 184, 148, 200]
        if rain > 0:
            return [129, 199, 132, 200]
        return [200, 200, 200, 180]

    if dataset_key == "weather":
        map_df["color"] = map_df["air_temperature"].apply(temp_to_color)
        tooltip_text = "{station_name}\\n溫度: {air_temperature}°C\\n濕度: {relative_humidity}%\\n風速: {wind_speed} m/s\\n時間: {obs_time}"
    else:
        map_df["color"] = map_df["rain_1hr"].apply(rain_to_color)
        tooltip_text = "{station_name}\\n1hr雨量: {rain_1hr} mm\\n3hr雨量: {rain_3hr} mm\\n時間: {obs_time}"

    layer = pdk.Layer(
        "ScatterplotLayer",
        map_df,
        get_position="[longitude, latitude]",
        get_radius=7000,
        get_fill_color="color",
        pickable=True,
    )
    view_state = pdk.ViewState(
        latitude=map_df["latitude"].mean(),
        longitude=map_df["longitude"].mean(),
        zoom=6.7,
        pitch=0,
    )
    st.pydeck_chart(pdk.Deck(layers=[layer], initial_view_state=view_state, tooltip={"text": tooltip_text}))


def render_metrics_weather(df: pd.DataFrame) -> None:
    latest_time = df["obs_time"].max()
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("站點數", f"{len(df)}")
    if latest_time:
        col2.metric("最新觀測時間", latest_time.strftime("%Y-%m-%d %H:%M"))
    if df["air_temperature"].notna().any():
        max_row = df.loc[df["air_temperature"].idxmax()]
        min_row = df.loc[df["air_temperature"].idxmin()]
        col3.metric("最高氣溫", f"{max_row['air_temperature']:.1f}°C", f"{max_row['station_name']} ({max_row['county']})")
        col4.metric("最低氣溫", f"{min_row['air_temperature']:.1f}°C", f"{min_row['station_name']} ({min_row['county']})")


def render_metrics_rain(df: pd.DataFrame) -> None:
    latest_time = df["obs_time"].max()
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("站點數", f"{len(df)}")
    if latest_time:
        col2.metric("最新觀測時間", latest_time.strftime("%Y-%m-%d %H:%M"))
    if df["rain_1hr"].notna().any():
        max_row = df.loc[df["rain_1hr"].idxmax()]
        col3.metric("1hr最大雨量", f"{max_row['rain_1hr']:.1f} mm", f"{max_row['station_name']} ({max_row['county']})")
    if df["rain_24hr"].notna().any():
        day_row = df.loc[df["rain_24hr"].idxmax()]
        col4.metric("24hr最大雨量", f"{day_row['rain_24hr']:.1f} mm", f"{day_row['station_name']} ({day_row['county']})")


def build_history(dataset_key: str, station_id: str) -> pd.DataFrame:
    dataset_id = DATASETS[dataset_key]["id"]
    conn = get_db_conn()
    rows = conn.execute(
        "SELECT payload, fetched_at FROM cache WHERE dataset = ? ORDER BY fetched_at ASC",
        (dataset_id,),
    ).fetchall()
    history: List[Dict[str, Any]] = []
    for payload, fetched_at in rows:
        try:
            data = json.loads(payload)
            ts = datetime.fromisoformat(fetched_at)
        except Exception:
            continue
        stations = data.get("records", {}).get("Station", [])
        for s in stations:
            if s.get("StationId") == station_id:
                parsed = parse_weather_station(s) if dataset_key == "weather" else parse_rain_station(s)
                parsed["fetched_at"] = ts
                history.append(parsed)
                break
    if not history:
        return pd.DataFrame()
    return pd.DataFrame(history)


def render_history_chart(dataset_key: str, station_id: str) -> None:
    label = "氣溫 (°C)" if dataset_key == "weather" else "1hr 雨量 (mm)"
    value_col = "air_temperature" if dataset_key == "weather" else "rain_1hr"
    history_df = build_history(dataset_key, station_id)
    if history_df.empty or history_df[value_col].dropna().shape[0] < 2:
        st.info("歷史資料不足，請多按幾次重新整理累積資料。")
        return
    chart_df = history_df.dropna(subset=[value_col]).set_index("fetched_at")[[value_col]]
    chart_df.rename(columns={value_col: label}, inplace=True)
    st.line_chart(chart_df)


def render_weather_section(data: Dict[str, Any], filter_keyword: str) -> None:
    df = build_weather_df(data)
    render_metrics_weather(df)
    counties = sorted([c for c in df["county"].dropna().unique()])
    selected_counties = st.multiselect("篩選縣市", counties, default=counties)
    filtered = df[df["county"].isin(selected_counties)] if selected_counties else df.copy()
    if filter_keyword:
        key = filter_keyword.lower()
        filtered = filtered[
            filtered["station_name"].str.lower().str.contains(key, na=False)
            | filtered["station_id"].str.lower().str.contains(key, na=False)
        ]

    sort_option = st.selectbox("排序方式", ["最新時間", "氣溫高→低", "氣溫低→高", "風速高→低"])
    if sort_option == "最新時間":
        filtered = filtered.sort_values(by="obs_time", ascending=False)
    elif sort_option == "氣溫高→低":
        filtered = filtered.sort_values(by="air_temperature", ascending=False, na_position="last")
    elif sort_option == "氣溫低→高":
        filtered = filtered.sort_values(by="air_temperature", ascending=True, na_position="last")
    elif sort_option == "風速高→低":
        filtered = filtered.sort_values(by="wind_speed", ascending=False, na_position="last")

    st.subheader("地圖")
    render_map(filtered, "weather")

    st.subheader("資料表")
    cols = [
        "station_name",
        "station_id",
        "county",
        "town",
        "air_temperature",
        "relative_humidity",
        "wind_speed",
        "wind_direction",
        "precipitation",
        "air_pressure",
        "obs_time",
    ]
    st.dataframe(filtered[cols], use_container_width=True, height=420)

    st.subheader("氣溫折線圖（需累積多次更新）")
    options = (filtered["station_id"] + " - " + filtered["station_name"]).tolist()
    if not options:
        st.info("目前沒有站點可供繪圖。")
    else:
        station_choice = st.selectbox("選擇站點", options)
        if station_choice:
            station_id = station_choice.split(" - ")[0]
            render_history_chart("weather", station_id)

    with st.expander("查看原始 JSON"):
        st.json(data)


def render_rainfall_section(data: Dict[str, Any], filter_keyword: str) -> None:
    df = build_rain_df(data)
    render_metrics_rain(df)
    counties = sorted([c for c in df["county"].dropna().unique()])
    selected_counties = st.multiselect("篩選縣市", counties, default=counties)
    filtered = df[df["county"].isin(selected_counties)] if selected_counties else df.copy()
    if filter_keyword:
        key = filter_keyword.lower()
        filtered = filtered[
            filtered["station_name"].str.lower().str.contains(key, na=False)
            | filtered["station_id"].str.lower().str.contains(key, na=False)
        ]

    sort_option = st.selectbox("排序方式", ["最新時間", "1hr 雨量高→低", "24hr 雨量高→低"])
    if sort_option == "最新時間":
        filtered = filtered.sort_values(by="obs_time", ascending=False)
    elif sort_option == "1hr 雨量高→低":
        filtered = filtered.sort_values(by="rain_1hr", ascending=False, na_position="last")
    elif sort_option == "24hr 雨量高→低":
        filtered = filtered.sort_values(by="rain_24hr", ascending=False, na_position="last")

    st.subheader("地圖")
    render_map(filtered, "rainfall")

    st.subheader("資料表")
    cols = [
        "station_name",
        "station_id",
        "county",
        "town",
        "rain_10min",
        "rain_1hr",
        "rain_3hr",
        "rain_6hr",
        "rain_12hr",
        "rain_24hr",
        "obs_time",
    ]
    st.dataframe(filtered[cols], use_container_width=True, height=420)

    st.subheader("雨量折線圖（需累積多次更新）")
    options = (filtered["station_id"] + " - " + filtered["station_name"]).tolist()
    if not options:
        st.info("目前沒有站點可供繪圖。")
    else:
        station_choice = st.selectbox("選擇站點", options)
        if station_choice:
            station_id = station_choice.split(" - ")[0]
            render_history_chart("rainfall", station_id)

    with st.expander("查看原始 JSON"):
        st.json(data)


def render_radar_section(data: Dict[str, Any]) -> None:
    cwa = data.get("cwaopendata", {})
    dataset = cwa.get("dataset", {}) or {}
    resource = dataset.get("resource", {}) or {}
    product_url = resource.get("ProductURL")
    timestamp = dataset.get("DateTime")
    if not product_url:
        st.error("雷達資料缺少圖片網址。")
        return
    st.subheader("雷達回波圖")
    st.image(product_url, caption=f"雷達合成圖 {timestamp or ''}")
    st.caption(f"來源資料集：{dataset.get('resourceDesc', 'O-A0058-003')}")
    with st.expander("查看原始 JSON"):
        st.json(data)


def main() -> None:
    st.set_page_config(page_title="中央氣象局爬蟲監看", layout="wide")
    st.title("中央氣象局即時資料")
    st.markdown(
        "即時抓取中央氣象署開放資料，包含氣象站、雨量站與雷達回波。"
        " 透過 SQLite 快取資料，並可累積折線圖歷史。"
    )

    with st.sidebar:
        st.header("設定")
        dataset_key = st.selectbox("資料集", options=list(DATASETS.keys()), format_func=lambda k: DATASETS[k]["label"])
        token = st.text_input("CWA API Token", value=DEFAULT_TOKEN, type="password")
        ttl_minutes = st.slider("快取 TTL (分鐘)", min_value=1, max_value=60, value=10, step=1)
        filter_keyword = st.text_input("站名/站號關鍵字", "")
        ignore_ssl = st.checkbox("忽略 SSL 憑證驗證（若環境有憑證問題再開）", value=False)
        force_refresh = st.button("重新整理（強制呼叫 API）")
        st.caption("提示：折線圖需要多次重新整理累積資料；快取能減少 API 呼叫次數。")

    if not token:
        st.warning("請輸入 CWA API token。")
        st.stop()

    verify_ssl = not ignore_ssl
    if ignore_ssl:
        st.warning("已忽略 SSL 憑證驗證：僅在信任的網路環境下使用。")

    try:
        data, fetched_at, from_cache = fetch_dataset(dataset_key, token, ttl_minutes, force_refresh, verify_ssl)
    except Exception as exc:  # noqa: BLE001
        st.error(f"取得資料時發生錯誤：{exc}")
        st.stop()

    status = "（快取）" if from_cache else "（即時）"
    st.success(f"資料取得成功 {status}，抓取時間：{fetched_at}")

    if dataset_key == "weather":
        render_weather_section(data, filter_keyword)
    elif dataset_key == "rainfall":
        render_rainfall_section(data, filter_keyword)
    else:
        render_radar_section(data)

    st.caption("若需其它資料集，可在 DATASETS 增加 id；SQLite 快取檔名可用環境變數 CWA_CACHE_DB 覆寫。")


if __name__ == "__main__":
    main()
