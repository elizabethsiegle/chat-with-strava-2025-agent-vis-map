#!/usr/bin/env python3
"""
Map visualization utilities for Strava data.
Handles coordinate clustering and intelligent map centering.
"""

import numpy as np
import pandas as pd
import plotly.express as px
import folium
import branca.colormap as cm
from utils import km_to_miles
from collections import Counter
from typing import List, Tuple, Dict
import streamlit as st


def find_activity_clusters(lats: List[float], longs: List[float], cluster_radius: float = 0.05) -> List[Tuple[float, float, int]]:
    """
    Find clusters of activities using simple distance-based clustering.
    
    Args:
        lats: List of latitudes
        longs: List of longitudes  
        cluster_radius: Distance threshold for clustering (degrees, ~5km default)
        
    Returns:
        List of (center_lat, center_lng, count) for each cluster
    """
    if not lats or not longs:
        return []
    
    coordinates = list(zip(lats, longs))
    clusters = []
    used = set()
    
    for i, (lat, lng) in enumerate(coordinates):
        if i in used:
            continue
            
        # Find all points within cluster_radius
        cluster_points = [(lat, lng)]
        cluster_indices = [i]
        
        for j, (other_lat, other_lng) in enumerate(coordinates):
            if j != i and j not in used:
                # Simple Euclidean distance approximation
                distance = ((lat - other_lat) ** 2 + (lng - other_lng) ** 2) ** 0.5
                if distance <= cluster_radius:
                    cluster_points.append((other_lat, other_lng))
                    cluster_indices.append(j)
        
        # Mark points as used
        for idx in cluster_indices:
            used.add(idx)
        
        # Calculate cluster center
        cluster_lat = sum(p[0] for p in cluster_points) / len(cluster_points)
        cluster_lng = sum(p[1] for p in cluster_points) / len(cluster_points)
        
        clusters.append((cluster_lat, cluster_lng, len(cluster_points)))
    
    return clusters


def get_optimal_map_center(lats: List[float], longs: List[float]) -> Tuple[float, float, int]:
    """
    Find the optimal center point for the map based on activity density.
    
    Args:
        lats: List of latitudes
        longs: List of longitudes
        
    Returns:
        Tuple of (center_lat, center_lng, zoom_level)
    """
    if not lats or not longs:
        return 0.0, 0.0, 10
    
    # Find activity clusters
    clusters = find_activity_clusters(lats, longs)
    
    if not clusters or len(clusters) == 1:
        # Use weighted center based on all activities
        center_lat = sum(lats) / len(lats)
        center_lng = sum(longs) / len(longs)
        cluster_size = len(lats)
    else:
        # Find the largest cluster but also consider nearby clusters
        largest_cluster = max(clusters, key=lambda x: x[2])
        
        # If there are multiple significant clusters, use weighted average
        total_activities = sum(c[2] for c in clusters)
        significant_clusters = [c for c in clusters if c[2] >= max(3, total_activities * 0.1)]
        
        if len(significant_clusters) > 1:
            # Weighted average of significant clusters
            weighted_lat = sum(c[0] * c[2] for c in significant_clusters)
            weighted_lng = sum(c[1] * c[2] for c in significant_clusters)
            total_weight = sum(c[2] for c in significant_clusters)
            center_lat = weighted_lat / total_weight
            center_lng = weighted_lng / total_weight
            cluster_size = total_weight
        else:
            # Use the largest cluster
            center_lat, center_lng, cluster_size = largest_cluster
    
    # Calculate coordinate spread for zoom level
    lat_range = max(lats) - min(lats)
    lng_range = max(longs) - min(longs)
    max_range = max(lat_range, lng_range)
    
    # Determine zoom level based on spread and cluster density
    if max_range < 0.005:  # Very tight cluster
        zoom_level = 16
    elif max_range < 0.02:  # Local neighborhood
        zoom_level = 14
    elif max_range < 0.1:   # City district
        zoom_level = 12
    elif max_range < 0.5:   # City level
        zoom_level = 10
    else:                   # Regional level
        zoom_level = 8
    
    # Adjust zoom based on cluster density
    if cluster_size > 20:  # High density cluster
        zoom_level = min(zoom_level + 1, 16)
    elif cluster_size < 5:  # Low density
        zoom_level = max(zoom_level - 1, 6)
    
    return center_lat, center_lng, zoom_level

# -------------------------------------------------------------
# Folium-specific shared utilities (extracted from folium_map.py)
# -------------------------------------------------------------

COLOR_MAP = {
    'Run': 'red',
    'Ride': 'blue',
    'Walk': 'green',
    'Swim': 'turquoise',
    'Hike': 'purple',
    'Tennis': 'gold',
    'Pickleball': 'orange',
    'Elliptical': 'gray'
}

EMOJI_MAP = {
    'Run': '🏃‍♀️',
    'Walk': '🚶‍♀️',
    'Pickleball': '🥒',
    'Swim': '🏊',
    'Tennis': '🎾'
}

METRIC_COLUMN_MAP = {
    'Distance': 'distance_miles',
    'Duration': 'duration_min',
    'Elevation': 'elevation_gain_m'
}

def apply_metric_coloring(df: pd.DataFrame, color_by: str, row: pd.Series, fallback_color: str = '#666666') -> str:
    if color_by == 'Type':
        t_clean = row.get('type_clean', 'Activity')
        return COLOR_MAP.get(t_clean, fallback_color)
    metric_col = METRIC_COLUMN_MAP.get(color_by)
    if not metric_col or metric_col not in df.columns:
        return fallback_color
    vals = df[metric_col].dropna()
    if vals.empty:
        return fallback_color
    vmin, vmax = float(vals.min()), float(vals.max())
    colormap = cm.LinearColormap(['green','yellow','red'], vmin=vmin, vmax=vmax)
    val = row.get(metric_col, vmin)
    return colormap(val)

def build_popup_html(row: pd.Series) -> str:
    t_clean = row.get('type_clean', 'Activity')
    dist_km = row.get('distance_km', '')
    if dist_km == '' or pd.isna(dist_km):
        dist_mi_str = ''
    else:
        dist_mi_str = f"{km_to_miles(dist_km):.2f} mi"
    activity_id = row.get('id','')
    strava_link = f"https://www.strava.com/activities/{activity_id}" if activity_id not in (None, '', 'nan') else ''
    return (
        f"<b>{t_clean}</b><br>"
        f"Date: {row.get('date','')}<br>"
        f"Distance: {dist_mi_str} ({dist_km} km)<br>"
        f"ID: {activity_id}<br>"
        + (f"<a href='{strava_link}' target='_blank' style='color:#FC4C02;text-decoration:underline;'>View on Strava</a>" if strava_link else '')
    )

def build_type_legend_html(year: int) -> str:
    items = ''.join([
        f"<li style='margin:4px 0;'><span style='display:inline-block;width:14px;height:14px;background:{c};border-radius:50%;margin-right:6px;'></span>{t}</li>"
        for t, c in COLOR_MAP.items()
    ])
    return f"""
    <div style='position: fixed; bottom: 20px; left: 20px; z-index:9999; background: white; padding:10px 14px; border:1px solid #ccc; border-radius:8px; box-shadow:0 2px 6px rgba(0,0,0,0.2); font-size:12px;'>
        <b>{year} Activity Types</b><ul style='list-style:none;padding-left:0;margin:6px 0 0 0;'>{items}</ul>
    </div>
    """

def build_metric_legend_html(year: int, metric_label: str) -> str:
    return f"""
    <div style='position: fixed; bottom: 20px; left: 20px; z-index:9999; background: white; padding:10px 14px; border:1px solid #ccc; border-radius:8px; box-shadow:0 2px 6px rgba(0,0,0,0.2); font-size:12px;'>
        <b>{year} {metric_label} Scale</b><br>
        <span style='display:inline-block;width:120px;height:14px;background:linear-gradient(to right, green, yellow, red); margin-top:6px;'></span>
        <div style='display:flex;justify-content:space-between;font-size:10px;'>
            <span>Low</span><span>High</span>
        </div>
    </div>
    """


def create_activity_map(activities: List[Dict], show_debug: bool = False) -> None:
    """
    Create an interactive map of activity start locations with enhanced styling.
    
    Args:
        activities: List of activity dictionaries
        show_debug: Whether to show debug information
    """
    if show_debug:
        if activities:
            sample_activity = activities[0]
            available_fields = list(sample_activity.keys())
            st.write(f"Debug - Available fields: {available_fields}")
            
            # Check for coordinate data in various possible formats
            has_separate_coords = any('start_lat' in act and 'start_lng' in act and 
                                    act.get('start_lat') is not None and act.get('start_lng') is not None 
                                    for act in activities)
            has_location_string = any('start_location' in act and act.get('start_location') 
                                    for act in activities)
            
            st.write(f"Debug - Has separate coordinates: {has_separate_coords}")
            st.write(f"Debug - Has location strings: {has_location_string}")
    
    # Collect coordinates from activities
    lats = []
    longs = []
    activity_names = []
    activity_ids = []
    activity_links = []
    activity_types = []
    activity_distances = []
    activity_dates = []
    activity_durations = []
    
    # Try to use separate lat/lng fields first
    if any('start_lat' in act and 'start_lng' in act and 
           act.get('start_lat') is not None and act.get('start_lng') is not None 
           for act in activities):
        
        for act in activities:
            if ('start_lat' in act and 'start_lng' in act and 
                act.get('start_lat') is not None and act.get('start_lng') is not None):
                try:
                    lat = float(act['start_lat'])
                    lng = float(act['start_lng'])
                    if -90 <= lat <= 90 and -180 <= lng <= 180:  # Valid coordinates
                        # Use workout name if available, otherwise use type + distance
                        workout_name = act.get('name', act.get('title', ''))
                        if not workout_name:
                            # Clean up activity type name as fallback
                            activity_type = act.get('type', 'Activity')
                            clean_type = activity_type.replace('root=', '').replace("'", '').title()
                            workout_name = f"{clean_type} - {act.get('distance_miles', 0):.1f}mi"
                        
                        # Clean up activity type for color mapping
                        activity_type = act.get('type', 'Activity')
                        clean_type = activity_type.replace('root=', '').replace("'", '').strip()
                        
                        lats.append(lat)
                        longs.append(lng)
                        activity_names.append(workout_name)
                        activity_ids.append(act.get('id', 'unknown'))
                        activity_types.append(clean_type)
                        activity_distances.append(act.get('distance_miles', 0))
                        activity_dates.append(act.get('start_date_local', ''))
                        activity_durations.append(act.get('duration_min', 0))
                        
                        # Create Strava link
                        activity_link = f"https://www.strava.com/activities/{act.get('id', 'unknown')}"
                        activity_links.append(activity_link)
                except (ValueError, TypeError):
                    continue
    
    # Fallback: try to parse location strings if separate coords not available
    elif any('start_location' in act and act.get('start_location') and 
             act['start_location'] not in [None, '', 'None'] for act in activities):
        
        if show_debug:
            st.write("Using parsed location data...")
        
        for act in activities:
            location_str = act.get('start_location', '')
            if location_str and location_str not in [None, '', 'None']:
                try:
                    # Parse "(lat, lng)" format
                    if location_str.startswith('(') and location_str.endswith(')'):
                        coords = location_str[1:-1].split(',')
                        if len(coords) == 2:
                            lat = float(coords[0].strip())
                            lng = float(coords[1].strip())
                            
                            if show_debug:
                                activity_name = act.get('name', 'Unknown Activity')
                                activity_type = act.get('type', 'Unknown')
                                st.write(f"Debug - Activity {act.get('id', 'unknown')} '{activity_name}' ({activity_type}): Raw location='{location_str}' Parsed lat={lat} lng={lng}")
                            if -90 <= lat <= 90 and -180 <= lng <= 180:  # Valid coordinates
                                
                                # Use workout name if available, otherwise use type + distance
                                workout_name = act.get('name', act.get('title', ''))
                                if not workout_name:
                                    # Clean up activity type name as fallback
                                    activity_type = act.get('type', 'Activity')
                                    clean_type = activity_type.replace('root=', '').replace("'", '').title()
                                    workout_name = f"{clean_type} - {act.get('distance_miles', 0):.1f}mi"
                                
                                # Clean up activity type for color mapping
                                activity_type = act.get('type', 'Activity')
                                clean_type = activity_type.replace('root=', '').replace("'", '').strip()
                                
                                lats.append(lat)
                                longs.append(lng)
                                activity_names.append(workout_name)
                                activity_ids.append(act.get('id', 'unknown'))
                                activity_types.append(clean_type)
                                activity_distances.append(act.get('distance_miles', 0))
                                activity_dates.append(act.get('start_date_local', ''))
                                activity_durations.append(act.get('duration_min', 0))
                                
                                # Create Strava link
                                activity_link = f"https://www.strava.com/activities/{act.get('id', 'unknown')}"
                                activity_links.append(activity_link)
                except (ValueError, TypeError, IndexError):
                    continue
    
    # Create map if we have coordinates
    if not lats or not longs:
        st.info("No valid coordinate data found for mapping")
        if activities:
            st.write("💡 To see your activity map, please re-fetch your data to include coordinates.")
        return
    
    try:
        # Use custom styled container
        st.markdown('<div class="map-container">', unsafe_allow_html=True)
        st.markdown('<h3 class="section-header">🗺️ Your Activity Start Locations</h3>', unsafe_allow_html=True)
        
        # Get optimal map center using clustering
        center_lat, center_lng, zoom_level = get_optimal_map_center(lats, longs)
        
        if show_debug:
            clusters = find_activity_clusters(lats, longs)
            st.write(f"Found {len(clusters)} activity clusters")
            st.write(f"Centering map on: ({center_lat:.6f}, {center_lng:.6f}) with zoom {zoom_level}")
            st.write(f"Total activities with coordinates: {len(lats)}")
            st.write(f"Coordinate ranges: Lat {min(lats):.6f} to {max(lats):.6f}, Lng {min(longs):.6f} to {max(longs):.6f}")
            
        # Add region selection for better visibility
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            if st.button("🇺🇸 Focus on USA"):
                # Filter for US coordinates and update center
                us_mask = (map_df['lat'] >= 24) & (map_df['lat'] <= 50) & (map_df['lon'] >= -125) & (map_df['lon'] <= -65)
                if us_mask.any():
                    center_lat = map_df[us_mask]['lat'].mean()
                    center_lng = map_df[us_mask]['lon'].mean()
                    zoom_level = 5
        with col2:
            if st.button("🌴 Focus on CA"):
                # Filter for California coordinates
                ca_mask = (map_df['lat'] >= 32) & (map_df['lat'] <= 42) & (map_df['lon'] >= -125) & (map_df['lon'] <= -114)
                if ca_mask.any():
                    center_lat = map_df[ca_mask]['lat'].mean()
                    center_lng = map_df[ca_mask]['lon'].mean()
                    zoom_level = 7
        with col3:
            if st.button("🏃 Focus on SF Bay"):
                # Filter for SF Bay Area
                sf_mask = (map_df['lat'] >= 37.3) & (map_df['lat'] <= 38.1) & (map_df['lon'] >= -122.7) & (map_df['lon'] <= -121.5)
                if sf_mask.any():
                    center_lat = map_df[sf_mask]['lat'].mean()
                    center_lng = map_df[sf_mask]['lon'].mean()
                    zoom_level = 10
        with col4:
            # Removed region-specific focus button for portability
            
            # Show sample coordinates for verification
            st.write("Sample coordinates for verification:")
            for i in range(min(5, len(lats))):
                st.write(f"  Point {i+1}: ({lats[i]:.6f}, {longs[i]:.6f}) - {activity_names[i]}")
            
            # Generic coordinate sampling; region-specific detection removed
            
            st.write(f"Total coordinates collected before DataFrame: {len(lats)}")        # Enhanced color scheme for different activity types
        activity_colors = {
            'Run': '#e74c3c',           # Vibrant red
            'Ride': '#3498db',          # Blue  
            'Walk': '#27ae60',          # Green
            'Hike': '#f39c12',          # Orange
            'Swim': '#9b59b6',          # Purple
            'Workout': '#34495e',       # Dark gray
            'VirtualRun': '#e67e22',    # Dark orange
            'WeightTraining': '#95a5a6', # Light gray
            'Yoga': '#1abc9c',          # Turquoise
            'Activity': '#7f8c8d'       # Default gray
        }
        
        # Create DataFrame for better control over hover data
        map_df = pd.DataFrame({
            'lat': lats,
            'lon': longs,
            'activity_name': activity_names,
            'activity_id': activity_ids,
            'activity_link': activity_links,
            'activity_type': activity_types,
            'distance': activity_distances,
            'date': activity_dates,
            'duration': activity_durations
        })
        
        # Clean data to prevent JSON serialization errors
        def clean_text(text):
            if text is None or text == '':
                return "Activity"
            
            try:
                # Convert to string and handle Unicode properly
                original = str(text)
                text = original[:50]  # Limit length
                
                # First, encode to ASCII and decode to remove Unicode issues
                text = text.encode('ascii', 'ignore').decode('ascii')
                
                # Keep only safe characters for JSON
                safe_chars = 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 .-_'
                text = ''.join(char for char in text if char in safe_chars)
                
                # Clean up multiple spaces and strip
                text = ' '.join(text.split())
                cleaned = text.strip() or "Activity"
                
                # Debug hook retained (region-agnostic)
                if show_debug and ('run' in original.lower() and '13' in original):
                    st.write(f"Cleaning text: '{original}' -> '{cleaned}'")
                
                return cleaned
            except Exception as e:
                if show_debug:
                    st.write(f"Error cleaning text '{text}': {e}")
                return "Activity"
        
        def clean_url(url):
            if url is None:
                return ""
            try:
                # Convert to string and clean
                url = str(url).strip()
                
                # If it's already a full URL, validate and return
                if 'strava.com/activities/' in url:
                    # Remove any problematic characters
                    url = url.encode('ascii', 'ignore').decode('ascii')
                    return url if url.startswith('http') else f"https://{url}"
                else:
                    # Assume it's just an ID and build URL
                    clean_id = ''.join(char for char in str(url) if char.isdigit())
                    return f"https://www.strava.com/activities/{clean_id}" if clean_id else ""
            except Exception:
                return ""
        
        # Clean all text fields thoroughly to prevent JSON serialization errors
        try:
            map_df['activity_name'] = map_df['activity_name'].apply(clean_text)
            map_df['activity_type'] = map_df['activity_type'].apply(clean_text) 
            map_df['activity_link'] = map_df['activity_link'].apply(clean_url)
            map_df['activity_id'] = map_df['activity_id'].apply(lambda x: ''.join(char for char in str(x) if char.isdigit()) if x else "0")
            map_df['date'] = map_df['date'].apply(lambda x: clean_text(str(x)[:10]) if x else "2025-01-01")
            
            # Ensure numeric fields are properly formatted
            map_df['distance'] = pd.to_numeric(map_df['distance'], errors='coerce').fillna(0.0)
            map_df['duration'] = pd.to_numeric(map_df['duration'], errors='coerce').fillna(0.0)
            map_df['lat'] = pd.to_numeric(map_df['lat'], errors='coerce')
            map_df['lon'] = pd.to_numeric(map_df['lon'], errors='coerce')
            
            # Remove any rows with invalid coordinates
            original_count = len(map_df)
            map_df = map_df.dropna(subset=['lat', 'lon'])
            final_count = len(map_df)
            
            if show_debug:
                st.write(f"DataFrame: {original_count} rows before cleaning, {final_count} rows after")
                
                # Removed region-specific post-cleaning debug section
            
        except Exception as e:
            st.error(f"Data cleaning error: {e}")
            return
        
        # Add activity-specific emojis
        def get_activity_emoji(activity_type):
            activity_lower = activity_type.lower()
            if 'ride' in activity_lower or 'bike' in activity_lower or 'cycling' in activity_lower:
                return '🚴'
            elif 'run' in activity_lower or 'jog' in activity_lower:
                return '🏃'
            elif 'walk' in activity_lower or 'hike' in activity_lower:
                return '🚶'
            elif 'swim' in activity_lower:
                return '🏊'
            elif 'pickleball' in activity_lower:
                return '🥒'
            elif 'tennis' in activity_lower:
                return '🎾'
            elif 'workout' in activity_lower or 'training' in activity_lower:
                return '💪'
            else:
                return '🏃'  # Default to run emoji
        
        # Create clean hover text with activity-specific emojis
        map_df['hover_text'] = map_df.apply(lambda row: 
            f"{clean_text(row['activity_name'])}\n"
            f"{get_activity_emoji(row['activity_type'])} {clean_text(row['activity_type'])} • {row['distance']:.1f} miles\n"
            f"View on Strava", axis=1)
        
        # Create map using scatter_map with enhanced styling
        fig_map = px.scatter_map(
            map_df,
            lat='lat',
            lon='lon',
            hover_name='hover_text',
            color='activity_type',
            color_discrete_map=activity_colors,
            size='distance',
            size_max=50,
            zoom=zoom_level,
            height=650,
            title="🗺️ Your 2025 Activity Map",
            map_style='carto-positron'  # Clean, modern map style
        )
        
        # Enhanced map layout and styling
        fig_map.update_layout(
            title={
                'text': "🗺️ Your 2025 Activity Map",
                'x': 0.5,
                'xanchor': 'center',
                'font': {'size': 24, 'family': '-apple-system, BlinkMacSystemFont, sans-serif', 'color': '#2c3e50'}
            },
            font={'family': '-apple-system, BlinkMacSystemFont, sans-serif'},
            margin={'l': 0, 'r': 0, 't': 60, 'b': 0},
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            legend={
                'bgcolor': 'rgba(255,255,255,0.95)',
                'bordercolor': '#e0e0e0',
                'borderwidth': 1,
                'font': {'size': 12, 'family': '-apple-system, BlinkMacSystemFont, sans-serif'},
                'title': {'text': 'Activity Type', 'font': {'size': 14, 'color': '#2c3e50'}},
                'orientation': 'v',
                'x': 1.02,
                'y': 1
            }
        )
        
        # Add emoji column for hover template
        map_df['activity_emoji'] = map_df['activity_type'].apply(get_activity_emoji)
        
        if show_debug:
            st.write(f"🔍 DEBUG: Final map_df has {len(map_df)} total activities")

        # Removed region-specific exclusion; all activities retained
        
        # Basic marker sizing/color only
        map_df['marker_size'] = map_df['distance'].clip(lower=0.5)
        map_df['marker_color'] = map_df['activity_type']
        enhanced_colors = activity_colors.copy()

        # Create scatter plot map
        fig_map = px.scatter_map(
            map_df,
            lat='lat',
            lon='lon',
            hover_name='activity_name',
            color='marker_color',
            color_discrete_map=enhanced_colors,
            size='marker_size',
            size_max=100,  # Increased from 50
            zoom=zoom_level,
            title="🗺️ Your 2025 Activity Map",
            map_style='carto-positron',
            center={'lat': center_lat, 'lon': center_lng}
        )
        
        # Enhanced map layout and styling for scatter_map
        fig_map.update_layout(
            title={
                'text': "🗺️ Your 2025 Activity Map",
                'x': 0.5,
                'xanchor': 'center',
                'font': {'size': 24, 'family': '-apple-system, BlinkMacSystemFont, sans-serif', 'color': '#2c3e50'}
            },
            font={'family': '-apple-system, BlinkMacSystemFont, sans-serif'},
            margin={'l': 0, 'r': 0, 't': 60, 'b': 0},
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            legend={
                'bgcolor': 'rgba(255,255,255,0.95)',
                'bordercolor': '#e0e0e0',
                'font': {'size': 12, 'family': '-apple-system, BlinkMacSystemFont, sans-serif'},
                'title': {'text': 'Activity Type', 'font': {'size': 14, 'color': '#2c3e50'}},
                'orientation': 'v',
                'x': 1.02,
                'y': 1
            }
        )
        
        # Prepare clean customdata to prevent JSON Unicode errors
        def safe_str(val):
            """Convert value to JSON-safe string"""
            try:
                if val is None:
                    return ""
                s = str(val)
                # Remove any problematic Unicode characters
                s = s.encode('ascii', 'ignore').decode('ascii')
                # Replace any remaining problematic characters
                s = ''.join(c for c in s if ord(c) < 128)
                return s
            except:
                return ""
        
        # Clean all customdata columns
        clean_customdata = []
        for _, row in map_df.iterrows():
            clean_row = [
                safe_str(row['activity_name']),
                safe_str(row['activity_emoji']), 
                safe_str(row['activity_type']),
                float(row['distance']) if pd.notnull(row['distance']) else 0.0,
                safe_str(row['activity_link']),
                safe_str(row['date']),
                float(row['duration']) if pd.notnull(row['duration']) else 0.0
            ]
            clean_customdata.append(clean_row)
        
        # Update hover template to include emojis and clickable links
        fig_map.update_traces(
            marker=dict(
                opacity=0.9,
                sizemin=20
            ),
            hovertemplate=(
                "<b>%{customdata[1]} %{customdata[0]}</b><br>"
                "📅 %{customdata[5]}<br>"
                "%{customdata[2]} • %{customdata[3]:.1f} miles • %{customdata[6]} min<br>"
                "<a href='%{customdata[4]}' target='_blank' style='color: #FC4C02; font-weight: bold; text-decoration: underline;'>🔗 View on Strava</a>"
                "<extra></extra>"
            ),
            customdata=clean_customdata,
            hoverlabel=dict(
                bgcolor='rgba(255,255,255,0.98)',
                bordercolor='#e0e0e0',
                font_size=13,
                font_family='-apple-system, BlinkMacSystemFont, sans-serif'
            )
        )
        
        # Enable HTML rendering for clickable links
        fig_map.update_layout(
            hoverlabel_namelength=-1,
            hovermode='closest'
        )
        
        # Display map with enhanced interactivity
        st.plotly_chart(
            fig_map,
            width='stretch',
            config={
                'displayModeBar': False,
                'displaylogo': False,
                'scrollZoom': True,
                'doubleClick': 'reset'
            }
        )
        
        # Generic region summary: list first few activity coordinates (no hardcoded region)
        st.markdown("""
        <div style='background:#111;color:#fff;padding:6px 12px;border-radius:6px;margin-top:12px;font-size:12px;font-family:-apple-system,BlinkMacSystemFont,sans-serif;'>
            <strong>Sample Activity Coordinates</strong>
        </div>
        """, unsafe_allow_html=True)
        for _, r in map_df.head(10).iterrows():
            st.markdown(f"<code>{r['activity_type']} | {r['activity_name']} | {r['distance']:.1f} mi | ({r['lat']:.6f}, {r['lon']:.6f})</code>", unsafe_allow_html=True)
        
        # Add instructions for users
        st.markdown("""
        <div style='text-align: center; padding: 10px; background: linear-gradient(90deg, #667eea 0%, #764ba2 100%); 
                    color: white; border-radius: 8px; margin: 10px 0; font-family: -apple-system, BlinkMacSystemFont, sans-serif;'>
            💡 <strong>Tip:</strong> Hover over any marker to see workout details, then click the Strava link in the tooltip!
        </div>
        """, unsafe_allow_html=True)
        
        # Show cluster summary with enhanced styling
        clusters = find_activity_clusters(lats, longs)
        if len(clusters) > 1:
            st.markdown(f"""
            <div style='background: linear-gradient(90deg, #667eea 0%, #764ba2 100%); 
                        color: white; padding: 12px 20px; border-radius: 10px; 
                        font-family: -apple-system, BlinkMacSystemFont, sans-serif; 
                        font-weight: 500; text-align: center; margin: 10px 0;'>
                📍 Found {len(clusters)} activity areas with the main cluster having {max(c[2] for c in clusters)} activities
            </div>
            """, unsafe_allow_html=True)
        
            st.markdown('</div>', unsafe_allow_html=True)
        
    except Exception as e:
        st.error(f"Map creation error: {e}")
        st.write("There was an issue creating the map. The coordinates are valid but there may be a data formatting problem.")
        st.markdown('</div>', unsafe_allow_html=True)