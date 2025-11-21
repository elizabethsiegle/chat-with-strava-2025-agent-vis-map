#!/usr/bin/env python3
"""
Strava Data Analysis Chat Agent

A Streamlit frontend with LangChain chat agent for analyzing Strava activity data.
Requires Gradient API credentials for the chat functionality.
"""

import os
import sys
from pathlib import Path
from typing import Dict, List, Optional
import json
import warnings
import pandas as pd

# Suppress pydantic v1 warnings for Python 3.14 compatibility
warnings.filterwarnings("ignore", message=".*Core Pydantic V1 functionality.*")
warnings.filterwarnings("ignore", message=".*pydantic.v1.*")

import streamlit as st
import csv
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime, timedelta
from utils import km_to_miles
import plotly.express as px
import plotly.graph_objects as go
from folium_map import load_raw_data as folium_load_raw_data, create_folium_map, create_hour_day_heatmap
import subprocess
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Safe isinstance wrapper to avoid TypeError: second argument must be a type
def safe_isinstance(obj, typ):
    try:
        return isinstance(obj, typ)
    except TypeError:
        # Log the problematic type for debugging
        try:
            import streamlit as st
            st.write(f"TypeError in isinstance check: second arg={typ} ({type(typ)})")
        except Exception:
            pass
        return False

# Simple chat functionality without external LLM dependencies

def run_strava_fetch(client_id: str, client_secret: str) -> bool:
    """Fetch Strava data directly (no subprocess or file dependencies)."""
    try:
        # Import the data fetching function
        import sys
        sys.path.append('.')
        from get_data import fetch_strava_data_for_streamlit
        
        # Fetch data directly
        df = fetch_strava_data_for_streamlit(client_id, client_secret)
        
        if not df.empty:
            # Save to temporary CSV for load_strava_data to read
            df.to_csv("strava_data.csv", index=False)
            return True
        else:
            st.error("No 2025 activities found for this account.")
            return False
            
    except Exception as e:
        st.error(f"Error fetching data: {str(e)}")
        return False

# Page configuration
st.set_page_config(
    page_title="Strava 2025 Year-End Wrap-Up",
    page_icon="🏃‍♂️",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        'Get Help': 'https://www.strava.com/settings/api',
        'Report a bug': None,
        'About': "Strava Data Analysis Chat Agent"
    }
)

def load_strava_data() -> Optional[Dict]:
    """Load Strava data from CSV file and convert to imperial units."""
    data_file = Path("strava_data.csv")
    imperial_data_file = Path("strava_data_imperial.csv")
    
    if not data_file.exists():
        return None
    
    try:
        data = {'activities': [], 'columns': []}
        
        # Load original data
        with open(data_file, 'r') as f:
            reader = csv.DictReader(f)
            original_columns = reader.fieldnames
            
            for row in reader:
                # Convert numeric fields and add imperial conversions
                for key in ['distance_km', 'duration_min']:
                    if key in row and row[key]:
                        row[key] = float(row[key])
                
                # Convert distance from km to miles using helper
                if 'distance_km' in row and row['distance_km']:
                    row['distance_miles'] = km_to_miles(row['distance_km'])
                else:
                    row['distance_miles'] = 0
                
                # Convert elevation from meters to feet (if available)
                if 'elevation_m' in row and row['elevation_m']:
                    row['elevation_ft'] = float(row['elevation_m']) * 3.28084
                elif 'total_elevation_gain' in row and row['total_elevation_gain']:
                    row['elevation_ft'] = float(row['total_elevation_gain']) * 3.28084
                else:
                    row['elevation_ft'] = 0
                
                # Calculate speed in mph
                if row.get('distance_miles', 0) > 0 and row.get('duration_min', 0) > 0:
                    row['speed_mph'] = (row['distance_miles'] / (row['duration_min'] / 60))
                else:
                    row['speed_mph'] = 0
                
                # Calculate pace in min/mile for runs
                if row.get('distance_miles', 0) > 0 and 'run' in row.get('type', '').lower():
                    row['pace_min_per_mile'] = row.get('duration_min', 0) / row['distance_miles']
                else:
                    row['pace_min_per_mile'] = 0
                
                # Parse date
                if 'date' in row and row['date']:
                    try:
                        row['date'] = datetime.strptime(row['date'], '%Y-%m-%d')
                    except:
                        try:
                            row['date'] = datetime.strptime(row['date'], '%Y-%m-%d %H:%M:%S')
                        except:
                            row['date'] = row['date']  # Keep as string if parsing fails
                
                # Only include activities from 2025 for year-end wrap-up
                if safe_isinstance(row['date'], datetime) and row['date'].year == 2025:
                    data['activities'].append(row)
                elif safe_isinstance(row['date'], str) and row['date'].startswith('2025'):
                    data['activities'].append(row)
        
        # Update columns to include imperial units
        imperial_columns = list(original_columns) + ['distance_miles', 'elevation_ft', 'speed_mph', 'pace_min_per_mile']
        data['columns'] = imperial_columns
        
        # Save imperial data to new CSV
        with open(imperial_data_file, 'w', newline='') as f:
            if data['activities']:
                writer = csv.DictWriter(f, fieldnames=imperial_columns)
                writer.writeheader()
                for activity in data['activities']:
                    # Convert datetime back to string for CSV
                    row_copy = activity.copy()
                    if safe_isinstance(row_copy.get('date'), datetime):
                        row_copy['date'] = row_copy['date'].strftime('%Y-%m-%d')
                    writer.writerow(row_copy)
        
        st.success(f"✅ Loaded {len(data['activities'])} activities from 2025 and converted to imperial units")
        return data
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return None

def create_summary_stats(data: Dict) -> Dict:
    """Generate summary statistics from the data in imperial units."""
    if not data or not data['activities']:
        return {}
    
    activities = data['activities']
    total_distance = sum(act.get('distance_miles', 0) for act in activities)
    total_duration = sum(act.get('duration_min', 0) for act in activities)
    total_elevation = sum(act.get('elevation_ft', 0) for act in activities)
    
    # Count activity types
    type_counts = {}
    dates = []
    
    for act in activities:
        act_type = act.get('type', 'Unknown')
        type_counts[act_type] = type_counts.get(act_type, 0) + 1
        if 'date' in act and safe_isinstance(act['date'], datetime):
            dates.append(act['date'])
    
    total_minutes_int = int(round(total_duration))
    hours = total_minutes_int // 60
    minutes = total_minutes_int % 60
    stats = {
        'total_activities': len(activities),
        'total_distance': total_distance,
        'total_duration': total_duration,
        'total_duration_hm': f"{hours}h {minutes}m",
        'total_elevation': total_elevation,
        'avg_distance': total_distance / len(activities) if activities else 0,
        'avg_speed': sum(act.get('speed_mph', 0) for act in activities) / len(activities) if activities else 0,
        'activity_types': type_counts,
        'date_range': {
            'start': min(dates) if dates else None,
            'end': max(dates) if dates else None
        }
    }
    
    return stats

def create_visualizations(data: Dict):
    """Create interactive visualizations of the Strava data using plotly."""
    if not data or not data['activities']:
        st.warning("No data available for visualization.")
        return
    
    # Add timestamp to verify reloading (avoid shadowing datetime class)
    current_time = datetime.now().strftime("%H:%M:%S")
    st.markdown(f"<div style='background:red;color:white;padding:5px;text-align:center;'>🔴 APP RELOADED AT: {current_time}</div>", unsafe_allow_html=True)
    
    activities = data['activities']
    col1, col2 = st.columns(2)
    
    with col1:
        # Activity type distribution
        st.subheader("Activity Distribution")
        type_counts = {}
        for act in activities:
            act_type = act.get('type', 'Unknown')
            # Clean up activity type labels (remove 'root=' text and capitalize properly)
            clean_type = act_type.replace('root=', '').replace("'", '').title()
            type_counts[clean_type] = type_counts.get(clean_type, 0) + 1
        
        if type_counts:
            # Enhanced color scheme for activity types
            activity_colors = ['#e74c3c', '#3498db', '#27ae60', '#f39c12', '#9b59b6', '#34495e', '#e67e22', '#95a5a6', '#1abc9c', '#7f8c8d']
            
            fig_pie = px.pie(
                values=list(type_counts.values()),
                names=list(type_counts.keys()),
                title="Activities by Type",
                color_discrete_sequence=activity_colors
            )
            
            fig_pie.update_layout(
                title={
                    'text': "🏃 Activities by Type",
                    'x': 0.5,
                    'xanchor': 'center',
                    'font': {'size': 18, 'family': '-apple-system, BlinkMacSystemFont, sans-serif', 'color': '#2c3e50'}
                },
                font={'family': '-apple-system, BlinkMacSystemFont, sans-serif'},
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                legend={
                    'bgcolor': 'rgba(255,255,255,0.9)',
                    'bordercolor': '#e0e0e0',
                    'borderwidth': 1
                }
            )
            
            fig_pie.update_traces(
                textposition='inside',
                textinfo='percent+label',
                textfont_size=12,
                marker=dict(line=dict(color='white', width=2))
            )
            
            st.plotly_chart(
                fig_pie,
                width='stretch',
                config={'displayModeBar': False, 'displaylogo': False}
            )
        
        # Weekly distance totals
        weekly_distance = {}
        for act in activities:
            if 'date' in act and safe_isinstance(act['date'], datetime):
                # Get week start (Monday)
                week_start = act['date'] - timedelta(days=act['date'].weekday())
                week_key = week_start.strftime('%Y-%m-%d')
                weekly_distance[week_key] = weekly_distance.get(week_key, 0) + act.get('distance_miles', 0)
        
        if weekly_distance:
            st.subheader("Total Distance per Week")
            weeks = sorted(weekly_distance.keys())
            # Round distances to 1 decimal place for cleaner display
            distances = [round(weekly_distance[w], 1) for w in weeks]
            
            fig_bar = px.bar(
                x=weeks,
                y=distances,
                title="Weekly Distance Totals",
                labels={'x': 'Week Starting', 'y': 'Distance (miles)'},
                color=distances,
                color_continuous_scale='viridis'
            )
            
            fig_bar.update_layout(
                title={
                    'text': "📊 Weekly Distance Totals",
                    'x': 0.5,
                    'xanchor': 'center',
                    'font': {'size': 18, 'family': '-apple-system, BlinkMacSystemFont, sans-serif', 'color': '#2c3e50'}
                },
                font={'family': '-apple-system, BlinkMacSystemFont, sans-serif'},
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                xaxis={
                    'title': {'font': {'size': 14, 'color': '#2c3e50'}},
                    'tickfont': {'size': 12, 'color': '#34495e'},
                    'gridcolor': '#ecf0f1'
                },
                yaxis={
                    'title': {'font': {'size': 14, 'color': '#2c3e50'}},
                    'tickfont': {'size': 12, 'color': '#34495e'},
                    'gridcolor': '#ecf0f1'
                },
                showlegend=False
            )
            
            fig_bar.update_xaxes(tickangle=45)
            fig_bar.update_traces(
                marker_line_color='white',
                marker_line_width=1,
                opacity=0.8
            )
            
            st.plotly_chart(fig_bar, width='stretch')
    
    with col2:
        # Distance over time
        dates = []
        distances = []
        durations = []
        types = []
        
        for act in activities:
            if 'date' in act and safe_isinstance(act['date'], datetime):
                dates.append(act['date'])
                distances.append(act.get('distance_miles', 0))
                durations.append(act.get('duration_min', 0))
                types.append(act.get('type', 'Unknown'))
        
        if dates and distances:
            st.subheader("Distance Over Time")
            # Round distances to 1 decimal place for cleaner display
            rounded_distances = [round(d, 1) for d in distances]
            fig_line = px.line(
                x=dates,
                y=rounded_distances,
                title="Distance per Activity",
                labels={'x': 'Date', 'y': 'Distance (miles)'},
                color_discrete_sequence=['#3498db']
            )
            
            fig_line.update_layout(
                title={
                    'text': "📈 Distance Over Time",
                    'x': 0.5,
                    'xanchor': 'center',
                    'font': {'size': 18, 'family': '-apple-system, BlinkMacSystemFont, sans-serif', 'color': '#2c3e50'}
                },
                font={'family': '-apple-system, BlinkMacSystemFont, sans-serif'},
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                xaxis={
                    'title': {'font': {'size': 14, 'color': '#2c3e50'}},
                    'tickfont': {'size': 12, 'color': '#34495e'},
                    'gridcolor': '#ecf0f1'
                },
                yaxis={
                    'title': {'font': {'size': 14, 'color': '#2c3e50'}},
                    'tickfont': {'size': 12, 'color': '#34495e'},
                    'gridcolor': '#ecf0f1'
                },
                hovermode='x unified'
            )
            
            fig_line.update_traces(
                line=dict(width=3, color='#3498db'),
                marker=dict(size=6, color='#2980b9', line=dict(width=2, color='white')),
                hovertemplate='<b>%{x}</b><br>Distance: %{y} miles<extra></extra>'
            )
            
            st.plotly_chart(fig_line, width='stretch')
        
        # Scatter plots: Distance vs Pace (runs) and Distance vs Speed (all) with clickable points
        scatter_tabs = st.tabs(["Distance vs Pace (Runs)", "Distance vs Speed (All)"])
        # Prepare records for scatter plots (rounded + link)
        run_records = []
        speed_records = []
        for act in activities:
            dist = act.get('distance_miles', 0)
            pace = act.get('pace_min_per_mile', 0)
            speed = act.get('speed_mph', 0)
            act_type = act.get('type', 'Unknown')
            act_id = act.get('id')
            link = f"https://www.strava.com/activities/{act_id}" if act_id not in (None, '', 'nan') else None
            if dist and pace and 'run' in str(act_type).lower():
                run_records.append({
                    'Distance_raw': dist,
                    'Pace_raw': pace,
                    'Distance (mi)': round(dist, 2),
                    'Pace (min/mile)': round(pace, 2),
                    'Activity ID': act_id,
                    'Link': link
                })
            if dist and speed:
                clean_type = str(act_type).replace('root=', '').replace("'", '').title()
                speed_records.append({
                    'Distance_raw': dist,
                    'Speed_raw': speed,
                    'Distance (mi)': round(dist, 2),
                    'Speed (mph)': round(speed, 2),
                    'Type': clean_type,
                    'Activity ID': act_id,
                    'Link': link
                })

        import pandas as pd  # correct import
        run_df = pd.DataFrame(run_records)
        speed_df = pd.DataFrame(speed_records)

        with scatter_tabs[0]:
            if not run_df.empty:
                st.caption("Lower pace values mean faster runs. Click a point to open the workout.")
                fig_pace = px.scatter(
                    run_df,
                    x='Distance_raw',
                    y='Pace_raw',
                    hover_data={'Distance (mi)':True,'Pace (min/mile)':True,'Distance_raw':False,'Pace_raw':False},
                    title='Distance vs Pace (Runs)',
                    trendline='ols'
                )
                fig_pace.update_traces(
                    marker=dict(size=8, line=dict(width=1, color='white')),
                    customdata=run_df['Link'],
                    hovertemplate='Distance: %{customdata[0]}<extra></extra>'
                )
                # Custom hovertemplate using rounded columns
                fig_pace.update_traces(hovertemplate='Distance: %{hovertext}<br>Pace: %{y:.2f} min/mile<extra></extra>')
                fig_pace.update_layout(
                    font={'family': '-apple-system, BlinkMacSystemFont, sans-serif'},
                    paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(0,0,0,0)'
                )
                # HTML embedding with click handler
                pace_html = fig_pace.to_html(full_html=False, include_plotlyjs='cdn', div_id='pace_scatter')
                pace_html += "<script>var p=document.getElementById('pace_scatter');p.on('plotly_click',function(d){var url=d.points[0].customdata;if(url){window.open(url,'_blank');}});</script>"
                st.components.v1.html(pace_html, height=450, scrolling=False)
            else:
                st.info('No run data with pace available for scatter plot.')

        with scatter_tabs[1]:
            if not speed_df.empty:
                st.caption("Click any point to open the workout.")
                # Distinct color palette for activity types
                distinct_colors = ['#e6194b','#3cb44b','#0082c8','#f58231','#911eb4','#46f0f0','#fabebe','#008080','#e6beff','#9a6324','#fffac8','#800000']
                fig_speed = px.scatter(
                    speed_df,
                    x='Distance_raw',
                    y='Speed_raw',
                    color='Type',
                    symbol='Type',
                    hover_data={'Distance (mi)':True,'Speed (mph)':True,'Distance_raw':False,'Speed_raw':False},
                    title='Distance vs Speed (All Activities)',
                    color_discrete_sequence=distinct_colors
                )
                fig_speed.update_traces(
                    marker=dict(size=9, line=dict(width=1, color='white')),
                    customdata=speed_df['Link'],
                    hovertemplate='Distance: %{customdata[0]}<extra></extra>'
                )
                fig_speed.update_traces(hovertemplate='Distance: %{x:.2f} mi<br>Speed: %{y:.2f} mph<extra></extra>')
                fig_speed.update_layout(
                    font={'family': '-apple-system, BlinkMacSystemFont, sans-serif'},
                    paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(0,0,0,0)',
                    legend=dict(
                        orientation='h',
                        yanchor='bottom', y=1.02,
                        xanchor='left', x=0,
                        bgcolor='rgba(255,255,255,0.9)',
                        bordercolor='#ccc', borderwidth=1,
                        font=dict(size=11)
                    ),
                    margin=dict(t=80, l=70, r=30, b=50),
                    xaxis=dict(title='Distance (mi)', automargin=True),
                    yaxis=dict(title='Speed (mph)', automargin=True, title_standoff=10)
                )
                # Explicit axis title reinforcement (some embed cases drop it)
                fig_speed.update_yaxes(title_text='Speed (mph)', showline=True, linewidth=1, linecolor='#444', mirror=False, ticks='outside')
                fig_speed.update_xaxes(title_text='Distance (mi)', showline=True, linewidth=1, linecolor='#444', mirror=False, ticks='outside')
                # Final safeguard directly on layout objects
                fig_speed.layout.yaxis.title.text = 'Speed (mph)'
                fig_speed.layout.xaxis.title.text = 'Distance (mi)'
                speed_html = fig_speed.to_html(full_html=False, include_plotlyjs='cdn', div_id='speed_scatter')
                speed_html += "<script>var s=document.getElementById('speed_scatter');s.on('plotly_click',function(d){var url=d.points[0].customdata;if(url){window.open(url,'_blank');}});</script>"
                st.components.v1.html(speed_html, height=520, scrolling=False)
            else:
                st.info('No speed data available for scatter plot.')

        # (Legacy Plotly map section removed; Folium map integrated below.)

    # Personal Bests (full-width, multi-column grid)
    st.subheader("Personal Bests")
    pb_data: Dict[str, Dict] = {}
    for act in activities:
        act_type = act.get('type', 'Unknown')
        distance = act.get('distance_miles', 0)
        duration = act.get('duration_min', 0)
        speed = act.get('speed_mph', 0)
        activity_id = act.get('id', 'unknown')
        if act_type not in pb_data:
            pb_data[act_type] = {
                'max_distance': {'value': 0, 'id': None},
                'max_duration': {'value': 0, 'id': None},
                'best_pace': {'value': float('inf'), 'id': None},
                'max_speed': {'value': 0, 'id': None}
            }
        if distance > pb_data[act_type]['max_distance']['value']:
            pb_data[act_type]['max_distance'] = {'value': distance, 'id': activity_id}
        if duration > pb_data[act_type]['max_duration']['value']:
            pb_data[act_type]['max_duration'] = {'value': duration, 'id': activity_id}
        if speed > pb_data[act_type]['max_speed']['value']:
            pb_data[act_type]['max_speed'] = {'value': speed, 'id': activity_id}
        if distance > 0 and 'run' in act_type.lower():
            pace = duration / distance
            if pace < pb_data[act_type]['best_pace']['value']:
                pb_data[act_type]['best_pace'] = {'value': pace, 'id': activity_id}

    # Render in a grid of 3 columns
    pb_items = [item for item in pb_data.items() if item[1]['max_distance']['value'] > 0]
    if not pb_items:
        st.info("No personal best data available.")
    else:
        cols = st.columns(3)
        for idx, (act_type, bests) in enumerate(pb_items):
            target = cols[idx % 3]
            with target:
                clean_type = act_type.replace('root=', '').replace("'", '').title()
                st.markdown(f"<div class='metric-card'><h4 style='color:#2c3e50;margin-bottom:10px;'>🏆 {clean_type}</h4>", unsafe_allow_html=True)
                if bests['max_distance']['id']:
                    st.metric("📏 Longest Distance", f"{bests['max_distance']['value']:.1f} mi")
                    st.markdown(f"[View](https://www.strava.com/activities/{bests['max_distance']['id']})")
                if bests['max_duration']['id']:
                    st.metric("⏱️ Longest Duration", f"{bests['max_duration']['value']:.0f} min")
                    st.markdown(f"[View](https://www.strava.com/activities/{bests['max_duration']['id']})")
                if bests['max_speed']['id']:
                    st.metric("🚀 Max Speed", f"{bests['max_speed']['value']:.1f} mph")
                    st.markdown(f"[View](https://www.strava.com/activities/{bests['max_speed']['id']})")
                if bests['best_pace']['value'] != float('inf') and 'run' in act_type.lower():
                    pace_min = int(bests['best_pace']['value'])
                    pace_sec = int((bests['best_pace']['value'] - pace_min) * 60)
                    st.metric("⚡ Best Pace", f"{pace_min}:{pace_sec:02d} min/mile")
                    if bests['best_pace']['id']:
                        st.markdown(f"[View](https://www.strava.com/activities/{bests['best_pace']['id']})")
                st.markdown("</div>", unsafe_allow_html=True)


def enhanced_chat_response(query: str, data: Dict) -> str:
    """Enhanced chat responses with detailed activity analysis."""
    return simple_chat_response(query, data)

def simple_chat_response(query: str, data: Dict) -> str:
    """Simple rule-based chat responses about the data."""
    query_lower = query.lower()
    
    if not data or not data['activities']:
        return "No activity data available. Please run get_data.py first."
    
    activities = data['activities']
    # Basic statistics
    total_activities = len(activities)
    total_distance = sum(act.get('distance_miles', 0) for act in activities)
    total_time = sum(act.get('duration_min', 0) for act in activities)
    avg_distance = total_distance / total_activities if total_activities else 0
    
    if any(word in query_lower for word in ['total', 'how many', 'count']):
        if 'activities' in query_lower or 'workouts' in query_lower:
            return f"You have a total of {total_activities} activities in your Strava data."
        elif 'distance' in query_lower:
            return f"Your total distance across all activities is {total_distance:.1f} miles."
        elif 'time' in query_lower:
            hours = total_time // 60
            minutes = total_time % 60
            return f"Your total workout time is {hours} hours and {minutes:.0f} minutes ({total_time:.0f} minutes total)."
    
    elif any(word in query_lower for word in ['average', 'avg', 'mean']):
        if 'distance' in query_lower:
            return f"Your average distance per activity is {avg_distance:.1f} miles."
        elif 'time' in query_lower or 'duration' in query_lower:
            avg_time = total_time / total_activities if total_activities else 0
            return f"Your average workout duration is {avg_time:.1f} minutes."
    
    elif any(word in query_lower for word in ['longest', 'furthest', 'max']):
        if 'distance' in query_lower:
            max_activity = max(activities, key=lambda x: x.get('distance_miles', 0))
            max_distance = max_activity.get('distance_miles', 0)
            date_str = max_activity['date'].strftime('%B %d, %Y') if safe_isinstance(max_activity.get('date'), datetime) else 'Unknown date'
            return f"Your longest activity was {max_distance:.1f} miles ({max_activity.get('type', 'Unknown')} on {date_str})."
        elif 'time' in query_lower or 'duration' in query_lower:
            max_activity = max(activities, key=lambda x: x.get('duration_min', 0))
            max_time = max_activity.get('duration_min', 0)
            date_str = max_activity['date'].strftime('%B %d, %Y') if safe_isinstance(max_activity.get('date'), datetime) else 'Unknown date'
            return f"Your longest workout was {max_time:.1f} minutes ({max_activity.get('type', 'Unknown')} on {date_str})."
    
    elif any(word in query_lower for word in ['recent', 'last', 'latest']):
        if activities:
            recent_activity = activities[-1]
            date_str = recent_activity['date'].strftime('%B %d, %Y') if safe_isinstance(recent_activity.get('date'), datetime) else 'Unknown date'
            return f"Your most recent activity was a {recent_activity.get('type', 'Unknown')} on {date_str}, covering {recent_activity.get('distance_miles', 0):.1f} miles in {recent_activity.get('duration_min', 0):.0f} minutes."
    
    elif 'type' in query_lower or 'sport' in query_lower:
        type_counts = {}
        for act in activities:
            act_type = act.get('type', 'Unknown')
            type_counts[act_type] = type_counts.get(act_type, 0) + 1
        
        if type_counts:
            sorted_types = sorted(type_counts.items(), key=lambda x: x[1], reverse=True)
            top_activity, count = sorted_types[0]
            other_types = [t[0] for t in sorted_types[1:3]]
            return f"Your most frequent activity type is {top_activity} with {count} activities. You also do: {', '.join(other_types)}."
    
    else:
        return f"I can help you analyze your {total_activities} Strava activities! Try asking about: total activities, average distance, longest workout, recent activities, or activity types."

def main():
    """Main Streamlit application."""
    
    # Custom CSS for prettier styling
    st.markdown("""
    <style>
    /* Main app styling */
    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 5rem;
    }
    
    /* Header styling */
    .main-header {
        text-align: center;
        background: linear-gradient(90deg, #FF6B6B, #4ECDC4, #45B7D1);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        font-size: 3rem;
        font-weight: 700;
        margin-bottom: 1rem;
    }
    
    .subtitle {
        text-align: center;
        color: #666;
        font-size: 1.2rem;
        margin-bottom: 2rem;
    }
    
    /* Card styling */
    .metric-card {
        background: white;
        padding: 1.5rem;
        border-radius: 15px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.1);
        border: 1px solid #e0e0e0;
        margin: 0.5rem 0;
    }
    
    /* Info boxes */
    .stInfo {
        border-radius: 12px;
        border-left: 4px solid #4ECDC4;
    }
    
    .stSuccess {
        border-radius: 12px;
        border-left: 4px solid #52C41A;
    }
    
    /* Button styling */
    .stButton > button {
        border-radius: 25px;
        border: none;
        background: linear-gradient(45deg, #FF6B6B, #4ECDC4);
        color: white;
        font-weight: 600;
        padding: 0.75rem 2rem;
        font-size: 1.1rem;
        transition: all 0.3s ease;
        box-shadow: 0 4px 12px rgba(0,0,0,0.15);
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 16px rgba(0,0,0,0.2);
    }
    
    /* Input styling */
    .stTextInput > div > div > input {
        border-radius: 12px;
        border: 2px solid #e0e0e0;
        padding: 0.75rem;
        font-size: 1rem;
    }
    
    .stTextInput > div > div > input:focus {
        border-color: #4ECDC4;
        box-shadow: 0 0 0 3px rgba(78, 205, 196, 0.1);
    }
    
    /* Sidebar styling */
    .css-1d391kg {
        background: linear-gradient(180deg, #f8f9fa, #e9ecef);
    }
    
    /* Footer styling */
    .footer {
        position: fixed;
        left: 0;
        bottom: 0;
        width: 100%;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        text-align: center;
        padding: 12px 0;
        font-size: 14px;
        font-weight: 500;
        z-index: 999;
        border-top: 1px solid rgba(255,255,255,0.1);
        backdrop-filter: blur(10px);
    }
    
    .footer a {
        color: #FFB6C1;
        text-decoration: none;
    }
    
    /* Map container styling */
    .map-container {
        background: white;
        border-radius: 15px;
        padding: 1rem;
        box-shadow: 0 8px 24px rgba(0,0,0,0.1);
        border: 1px solid #e0e0e0;
        margin: 1rem 0;
    }
    
    /* Section headers */
    .section-header {
        color: #2c3e50;
        font-size: 1.8rem;
        font-weight: 600;
        margin: 2rem 0 1rem 0;
        padding-bottom: 0.5rem;
        border-bottom: 3px solid #4ECDC4;
    }
    </style>
    
    <!-- Sticky Footer -->
    <div class="footer">
        made w/ <span style="color: #ff6b6b;">❤️</span> in sf🌉 | code <a href="https://github.com/elizabethsiegle/chat-with-strava-2025-agent-vis-map" target="_blank">here on github</a>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown('<h1 class="main-header">🏃‍♂️ Strava 2025 Year-End Wrap-Up</h1>', unsafe_allow_html=True)
    st.markdown('<p class="subtitle">📅 Analyze ANY athlete\'s complete 2025 fitness journey</p>', unsafe_allow_html=True)
    
    # Add user info section
    with st.expander("ℹ️ For All Athletes - Use Your Own Data!"):
        st.markdown("""
        **This tool works with ANY Strava account!** 🌟
        
        - Enter your own Strava API credentials below
        - Get your personalized 2025 year-end wrap-up
        - View interactive charts and AI insights about YOUR activities
        - All data processing happens locally - your data stays private
        
        Perfect for athletes who want to see their year in review!
        """)
    
    st.markdown("---")
    
    # Chat interface at the top
    st.markdown('<h2 class="section-header">💬 Chat Setup & Data Fetch</h2>', unsafe_allow_html=True)
    
    # Check if we have data
    data_file = Path("strava_data.csv")
    data = load_strava_data()
    
    if data is None or not data.get('activities'):
        st.info("👋 Welcome to the 2025 Strava Year-End Wrap-Up! Anyone can use this tool with their own Strava data.")
        st.markdown("**🔐 Enter YOUR Strava API credentials below to analyze YOUR 2025 fitness journey:**")
        
        st.markdown("### 🔑 Your Strava API Credentials")
        st.markdown("*Don't have API credentials? Follow the instructions below to get them in 2 minutes!*")
        
        col1, col2 = st.columns(2)
        with col1:
            client_id = st.text_input(
                "Your Strava Client ID",
                placeholder="Enter your Client ID here...",
                help="Get this from your Strava API application settings"
            )
        with col2:
            client_secret = st.text_input(
                "Your Strava Client Secret", 
                type="password",
                placeholder="Enter your Client Secret here...",
                help="Get this from your Strava API application settings"
            )
        
        if st.button("🚀 Generate My 2025 Wrap-Up!", type="primary"):
            if client_id and client_secret:
                with st.spinner("Fetching your Strava data..."):
                    success = run_strava_fetch(client_id, client_secret)
                    if success:
                        st.success("✅ Data fetched successfully! Refreshing page...")
                        st.rerun()
                    else:
                        st.error("❌ Failed to fetch data. Please check your credentials.")
            else:
                st.warning("Please enter both Client ID and Client Secret")
        
        # Show detailed instructions
        with st.expander("📋 Step-by-Step: How to get YOUR Strava API credentials (2 minutes)"):
            st.markdown("""
            **Follow these simple steps to get your own API credentials:**
            
            1. **Go to Strava API Settings**: Visit [strava.com/settings/api](https://www.strava.com/settings/api)
            2. **Create Your Application**:
               - Click "Create New App" (if you don't have one)
               - Fill in any name (e.g., "My Year End Wrap-Up")
               - Use `localhost` for website and authorization callback domain
            3. **Copy Your Credentials**:
               - Find your **Client ID** (a number)
               - Find your **Client Secret** (starts with a letter)
            4. **Paste & Go**: Enter them above and click "Fetch My Strava Data"
            
            **✅ That's it! Your data will be processed locally and securely.**
            
            *Note: API credentials are like a key to YOUR data - they're safe to use here as all processing happens in your browser.*
            """)
        return
    
    # Sidebar for configuration
    with st.sidebar:
        st.header("Configuration")
        
        # Data refresh button
        if st.button("🔄 Refresh Data"):
            st.info("💡 To load different athlete data, enter new credentials above")
            # Show credential inputs in sidebar for re-fetching
            client_id = st.text_input("New Client ID", key="sidebar_client_id")
            client_secret = st.text_input("New Client Secret", type="password", key="sidebar_client_secret")
            if st.button("Load New Athlete", key="sidebar_fetch") and client_id and client_secret:
                with st.spinner("Loading new athlete data..."):
                    success = run_strava_fetch(client_id, client_secret)
                    if success:
                        st.rerun()
        
        st.markdown("---")
        
        # Data info
        st.subheader("Current Session")
        if data_file.exists():
            st.success("✅ Athlete data loaded")
            st.info(f"2025 Activities: {len(data['activities'])}")
            
            # Show date range of activities
            if data['activities']:
                dates = [act['date'] for act in data['activities'] if safe_isinstance(act.get('date'), datetime)]
                if dates:
                    min_date = min(dates).strftime('%B %d')
                    max_date = max(dates).strftime('%B %d')
                    st.info(f"Date range: {min_date} - {max_date}")
        else:
            st.info("💡 No athlete data yet")
            st.markdown("*Enter credentials above to load data*")
    
    # Chat interface with data
    st.markdown('<h2 class="section-header">💬 Chat with Your Data</h2>', unsafe_allow_html=True)
    
    # Show chat status
    st.success("🤖 Smart Chat Analysis - Ask me about your 2025 fitness data!")
    
    st.info("Ask me about your activities! Try: 'How many total activities?', 'What's my longest run?', 'Show my average distance'")
    
    # Initialize chat history
    if "messages" not in st.session_state:
        st.session_state.messages = [
            {
                "role": "assistant", 
                "content": f"Hello! Welcome to your 2025 Strava Year-End Wrap-Up! 🎉 I can help you explore your {len(data['activities'])} activities from this year. What would you like to know about your 2025 fitness journey?"
            }
        ]
    
    # Display chat messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    
    # Chat input
    if prompt := st.chat_input("Ask me anything about your Strava data..."):
        # Add user message to chat history
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Generate assistant response
        with st.chat_message("assistant"):
            with st.spinner("Analyzing your data..."):
                try:
                    response = enhanced_chat_response(prompt, data)
                    st.markdown(response)
                    st.session_state.messages.append({"role": "assistant", "content": response})
                except Exception as e:
                    error_msg = f"Sorry, I encountered an error: {str(e)}"
                    st.error(error_msg)
                    st.session_state.messages.append({"role": "assistant", "content": error_msg})
    
    st.markdown("---")
    
    # Display summary statistics
    st.markdown('<h2 class="section-header">📊 Your 2025 Activity Overview</h2>', unsafe_allow_html=True)
    stats = create_summary_stats(data)
    
    if stats:
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Activities", stats['total_activities'])
        with col2:
            st.metric("Total Distance", f"{stats['total_distance']:.1f} miles")
        with col3:
            st.metric("Total Time", stats['total_duration_hm'], help=f"{stats['total_duration']:.0f} min total")
        with col4:
            st.metric("Avg Distance", f"{stats['avg_distance']:.1f} miles")
    
    # Visualizations
    st.markdown('<h2 class="section-header">📈 Your 2025 Fitness Journey Visualized</h2>', unsafe_allow_html=True)
    create_visualizations(data)

    # Folium map integration section
    st.markdown('<h2 class="section-header">🗺 Folium Route & Heat Map</h2>', unsafe_allow_html=True)
    folium_df = folium_load_raw_data('strava_data.csv')
    if folium_df.empty:
        st.info('No data available for Folium map.')
    else:
        st.markdown('#### Map Filters')
        # Activity types
        type_options = sorted([t for t in folium_df.get('type_clean', []).unique().tolist() if isinstance(t, str)]) if 'type_clean' in folium_df.columns else []
        selected_types = st.multiselect('Activity Types', options=type_options, default=type_options) if type_options else []

        # Date range (use start_dt if present else skip)
        start_dt_min = folium_df['start_dt'].min() if 'start_dt' in folium_df.columns else None
        start_dt_max = folium_df['start_dt'].max() if 'start_dt' in folium_df.columns else None
        if start_dt_min is not None and start_dt_max is not None:
            date_range = st.date_input('Date Range', value=(start_dt_min.date(), start_dt_max.date()))
            if isinstance(date_range, tuple) and len(date_range) == 2:
                filter_start, filter_end = pd.to_datetime(date_range[0]), pd.to_datetime(date_range[1])
            else:
                filter_start, filter_end = None, None
        else:
            filter_start, filter_end = None, None

        # Distance range (miles) - derive from km if needed
        if 'distance_km' in folium_df.columns:
            distances_miles = folium_df['distance_km'].apply(km_to_miles).dropna()
        elif 'distance_miles' in folium_df.columns:
            distances_miles = folium_df['distance_miles'].dropna()
        else:
            distances_miles = pd.Series([], dtype=float)
        if not distances_miles.empty:
            dmin, dmax = float(distances_miles.min()), float(distances_miles.max())
            min_max = st.slider('Distance Range (miles)', min_value=0.0, max_value=round(dmax, 2), value=(0.0, round(dmax, 2)))
            min_dist_mi, max_dist_mi = min_max
        else:
            min_dist_mi, max_dist_mi = None, None

        # Color metric
        color_by = st.radio('Color Points By', options=['Type','Distance','Duration','Elevation'], horizontal=True)

        folium_outfile = create_folium_map(
            folium_df,
            output_file='folium_map_embed.html',
            year=2025,
            activity_types=selected_types if selected_types else None,
            start_date=filter_start,
            end_date=filter_end,
            min_distance_miles=min_dist_mi,
            max_distance_miles=max_dist_mi,
            color_by=color_by
        )
        try:
            with open(folium_outfile, 'r', encoding='utf-8') as f_html:
                html_map = f_html.read()
            st.components.v1.html(html_map, height=650, scrolling=False)
        except Exception as e:
            st.error(f'Failed to load Folium map HTML: {e}')

        time_heatmap_fig = create_hour_day_heatmap(folium_df)
        if time_heatmap_fig is not None:
            st.markdown('#### Activity Distribution by Hour & Day')
            st.plotly_chart(time_heatmap_fig, width='stretch')
        else:
            st.caption('Hour/day heatmap unavailable (missing datetime data).')
    
    # Raw data view (optional)
    with st.expander("🔍 View Raw Data"):
        df = pd.DataFrame(data['activities'])
        st.dataframe(df, width='stretch')
    
    # Footer
    st.markdown("---")
    st.markdown(
        """
        <div style='text-align: center; color: #666;'>
            <p>Strava Data Analysis Chat Agent | Powered by Streamlit</p>
        </div>
        """, 
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    main()