import pandas as pd
import numpy as np
import folium
from folium import FeatureGroup, LayerControl
from folium.plugins import HeatMap
import polyline
from utils import km_to_miles
from pathlib import Path
from typing import Optional
from map_utils import (
    COLOR_MAP,
    EMOJI_MAP,
    METRIC_COLUMN_MAP,
    apply_metric_coloring,
    build_popup_html,
    build_type_legend_html,
    build_metric_legend_html
)

def load_raw_data(csv_path: str = 'strava_data.csv') -> pd.DataFrame:
    if not Path(csv_path).exists():
        return pd.DataFrame()
    df = pd.read_csv(csv_path)
    # Build datetime if possible
    if 'date' in df.columns and 'time_of_day' in df.columns:
        try:
            df['start_dt'] = pd.to_datetime(df['date'] + ' ' + df['time_of_day'])
        except Exception:
            df['start_dt'] = pd.to_datetime(df['date'], errors='coerce')
    elif 'date' in df.columns:
        df['start_dt'] = pd.to_datetime(df['date'], errors='coerce')
    # Normalize type
    if 'type' in df.columns:
        df['type_clean'] = (df['type'].astype(str)
                            .str.replace('root=','', regex=False)
                            .str.replace("'","", regex=False)
                            .str.title())
    # Extract lat/lon from start_location if present
    if 'start_location' in df.columns:
        lats, lons = [], []
        for val in df['start_location']:
            lat, lon = None, None
            if isinstance(val, str) and val.startswith('(') and val.endswith(')'):
                parts = val[1:-1].split(',')
                if len(parts) == 2:
                    try:
                        lat = float(parts[0].strip())
                        lon = float(parts[1].strip())
                    except ValueError:
                        lat, lon = None, None
            lats.append(lat)
            lons.append(lon)
        df['lat'] = lats
        df['lon'] = lons
    return df

def create_folium_map(
    df: pd.DataFrame,
    output_file: str = 'folium_map.html',
    year: int = 2025,
    activity_types: Optional[list] = None,
    start_date: Optional[pd.Timestamp] = None,
    end_date: Optional[pd.Timestamp] = None,
    min_distance_miles: Optional[float] = None,
    max_distance_miles: Optional[float] = None,
    color_by: str = 'Type'
) -> str:
    """Create a Folium map restricted to a given year with:
    - Optional polyline routes (if present)
    - Color-coded start points by activity type
    - Heatmap of all GPS points
    - Legend
    Falls back to start_location points if polyline data is absent."""
    if df.empty:
        m = folium.Map(location=[0, 0], zoom_start=2, tiles='CartoDB positron')
        m.save(output_file)
        return output_file

    # Filter to the requested year (use start_dt if present else date string matching)
    if 'start_dt' in df.columns:
        df_year = df[df['start_dt'].dt.year == year]
    else:
        if 'date' in df.columns:
            df_year = df[df['date'].astype(str).str.startswith(str(year))]
        else:
            df_year = df.copy()

    if df_year.empty:
        m = folium.Map(location=[0, 0], zoom_start=2, tiles='CartoDB positron')
        m.save(output_file)
        return output_file

    # Apply additional filters
    working = df_year.copy()
    if activity_types:
        working = working[working['type_clean'].isin(activity_types)]
    if start_date is not None and 'start_dt' in working.columns:
        working = working[working['start_dt'] >= start_date]
    if end_date is not None and 'start_dt' in working.columns:
        working = working[working['start_dt'] <= end_date]
    # Distance filters (convert km to miles if needed)
    if 'distance_km' in working.columns:
        working['distance_miles'] = working['distance_km'].apply(km_to_miles)
    if min_distance_miles is not None:
        working = working[working.get('distance_miles', 0) >= min_distance_miles]
    if max_distance_miles is not None:
        working = working[working.get('distance_miles', 0) <= max_distance_miles]

    gps_points = []
    poly_col = next((c for c in ['map.summary_polyline', 'summary_polyline', 'polyline'] if c in working.columns), None)

    if poly_col:
        for _, row in working.iterrows():
            poly = row.get(poly_col)
            if isinstance(poly, str) and poly:
                try:
                    coords = polyline.decode(poly)
                    gps_points.extend(coords)
                except Exception:
                    continue
    else:
        if 'lat' in working.columns and 'lon' in working.columns:
            gps_points = [(la, lo) for la, lo in zip(working['lat'], working['lon']) if pd.notna(la) and pd.notna(lo)]

    if not gps_points:
        m = folium.Map(location=[0, 0], zoom_start=2, tiles='CartoDB positron')
    else:
        center_lat = float(np.mean([p[0] for p in gps_points]))
        center_lon = float(np.mean([p[1] for p in gps_points]))
        m = folium.Map(location=[center_lat, center_lon], zoom_start=11, tiles='CartoDB positron')
        min_lat, max_lat = min(p[0] for p in gps_points), max(p[0] for p in gps_points)
        min_lon, max_lon = min(p[1] for p in gps_points), max(p[1] for p in gps_points)
        m.fit_bounds([[min_lat, min_lon], [max_lat, max_lon]])

    # Use shared COLOR_MAP from map_utils

    # Routes layer (only if polylines present)
    if poly_col:
        routes_layer = FeatureGroup(name='Routes', show=False)
        for _, row in working.iterrows():
            poly = row.get(poly_col)
            if isinstance(poly, str) and poly:
                try:
                    coords = polyline.decode(poly)
                except Exception:
                    coords = []
                if coords:
                    folium.PolyLine(coords, color='blue', weight=3, opacity=0.7).add_to(routes_layer)
        routes_layer.add_to(m)

    # Points layer (color-coded)
    points_layer = FeatureGroup(name=f'{year} Start Points', show=True)
    if 'lat' in working.columns and 'lon' in working.columns:
        for _, r in working.dropna(subset=['lat', 'lon']).iterrows():
            marker_color = apply_metric_coloring(working, color_by, r, '#666666')
            popup_html = build_popup_html(r)
            emoji = EMOJI_MAP.get(r.get('type_clean','Activity'), '📍')
            folium.CircleMarker(
                location=[r['lat'], r['lon']],
                radius=5,
                color=marker_color,
                fill=True,
                fill_color=marker_color,
                fill_opacity=0.85,
                popup=folium.Popup(popup_html, max_width=260),
                tooltip=folium.Tooltip(f"<span style='font-size:24px;'>{emoji}</span>", sticky=True)
            ).add_to(points_layer)
    points_layer.add_to(m)

    # Heatmap layer
    heatmap_layer = FeatureGroup(name=f'{year} Heatmap', show=True)
    if gps_points:
        HeatMap(gps_points, radius=8, blur=7, min_opacity=0.4).add_to(heatmap_layer)
    heatmap_layer.add_to(m)

    # Legend (simple HTML)
    if color_by == 'Type':
        m.get_root().html.add_child(folium.Element(build_type_legend_html(year)))
    else:
        m.get_root().html.add_child(folium.Element(build_metric_legend_html(year, color_by)))

    LayerControl(collapsed=True).add_to(m)
    m.save(output_file)
    return output_file

def create_hour_day_heatmap(df: pd.DataFrame):
    """Create a Plotly heatmap of activity counts by hour and day of week."""
    import plotly.express as px
    if 'start_dt' not in df.columns:
        return None
    temp = df[df['start_dt'].notna()].copy()
    temp['hour'] = temp['start_dt'].dt.hour
    temp['day'] = temp['start_dt'].dt.day_name()
    pivot = temp.groupby(['hour','day']).size().unstack(fill_value=0)
    # Ensure column order
    desired_cols = ['Sunday','Monday','Tuesday','Wednesday','Thursday','Friday','Saturday']
    pivot = pivot.reindex(columns=desired_cols)
    custom_text = pivot.where(pivot > 0, '').astype(str).values
    hour_labels = {h: pd.to_datetime(str(h), format='%H').strftime('%I:%M %p') for h in range(24)}
    fig = px.imshow(
        pivot,
        labels=dict(x='Day', y='Hour', color='Count'),
        color_continuous_scale='Reds'
    )
    fig.update_traces(
        text=custom_text,
        texttemplate='%{text}',
        textfont=dict(color='#666666', size=10)
    )
    vmin, vmax = pivot.values.min(), pivot.values.max()
    fig.update_layout(
        font=dict(color='#666666'),
        xaxis=dict(title='', side='top', tickfont=dict(color='#666666')),
        yaxis=dict(
            title='',
            autorange='reversed',
            tickmode='array',
            tickvals=list(range(24)),
            ticktext=[hour_labels[h] for h in range(24)],
            tickfont=dict(color='#666666')
        ),
        margin=dict(l=40, r=20, t=40, b=60),
        template='plotly_white',
        coloraxis_colorbar=dict(
            orientation='h',
            yanchor='bottom', y=-0.3,
            xanchor='left', x=0,
            tickvals=[vmin, vmax],
            ticktext=['low','high'],
            title='', ticks='outside', len=0.4, thickness=10,
            tickfont=dict(color='#666666', size=10)
        )
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(showgrid=False)
    return fig

if __name__ == '__main__':
    df = load_raw_data()
    outfile = create_folium_map(df)
    print(f"Folium map saved to {outfile}")
