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

# Suppress pydantic v1 warnings for Python 3.14 compatibility
warnings.filterwarnings("ignore", message=".*Core Pydantic V1 functionality.*")
warnings.filterwarnings("ignore", message=".*pydantic.v1.*")

import streamlit as st
import csv
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime, timedelta
import plotly.express as px
import plotly.graph_objects as go
import subprocess
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Try to import ChatGradient with better error handling
try:
    from langchain_gradient import ChatGradient
    LANGCHAIN_AVAILABLE = True
except ImportError as e:
    LANGCHAIN_AVAILABLE = False
    ChatGradient = None
    print(f"Warning: Could not import ChatGradient: {e}")
except Exception as e:
    LANGCHAIN_AVAILABLE = False
    ChatGradient = None
    print(f"Warning: Error importing ChatGradient: {e}")

def run_strava_fetch(client_id: str, client_secret: str) -> bool:
    """Run get_data.py with provided credentials."""
    try:
        # Create temporary credentials file
        creds = {
            "client_id": client_id,
            "client_secret": client_secret
        }
        with open("credentials.json", "w") as f:
            json.dump(creds, f)
        
        # Run get_data.py
        result = subprocess.run(
            ["python", "get_data.py"], 
            capture_output=True, 
            text=True, 
            cwd=Path.cwd()
        )
        
        if result.returncode == 0:
            return True
        else:
            st.error(f"Error fetching data: {result.stderr}")
            return False
    except Exception as e:
        st.error(f"Error running data fetch: {e}")
        return False

# Page configuration
st.set_page_config(
    page_title="Strava Data Chat Agent",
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
                
                # Convert distance from km to miles
                if 'distance_km' in row and row['distance_km']:
                    row['distance_miles'] = row['distance_km'] * 0.621371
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
                    if isinstance(row_copy.get('date'), datetime):
                        row_copy['date'] = row_copy['date'].strftime('%Y-%m-%d')
                    writer.writerow(row_copy)
        
        st.success(f"✅ Converted {len(data['activities'])} activities to imperial units and saved to {imperial_data_file}")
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
        if 'date' in act and isinstance(act['date'], datetime):
            dates.append(act['date'])
    
    stats = {
        'total_activities': len(activities),
        'total_distance': total_distance,
        'total_duration': total_duration,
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
            fig_pie = px.pie(
                values=list(type_counts.values()),
                names=list(type_counts.keys()),
                title="Activities by Type"
            )
            st.plotly_chart(fig_pie, width='stretch')
        
        # Weekly distance totals
        weekly_distance = {}
        for act in activities:
            if 'date' in act and isinstance(act['date'], datetime):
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
                labels={'x': 'Week Starting', 'y': 'Distance (miles)'}
            )
            fig_bar.update_xaxes(tickangle=45)
            st.plotly_chart(fig_bar, width='stretch')
    
    with col2:
        # Distance over time
        dates = []
        distances = []
        durations = []
        types = []
        
        for act in activities:
            if 'date' in act and isinstance(act['date'], datetime):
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
                labels={'x': 'Date', 'y': 'Distance (miles)'}
            )
            st.plotly_chart(fig_line, width='stretch')
        
        # Personal Bests
        st.subheader("Personal Bests")
        
        # Group by activity type for personal bests and track which activity achieved each PB
        pb_data = {}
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
            
            # Track longest distance
            if distance > pb_data[act_type]['max_distance']['value']:
                pb_data[act_type]['max_distance'] = {'value': distance, 'id': activity_id}
            
            # Track longest duration
            if duration > pb_data[act_type]['max_duration']['value']:
                pb_data[act_type]['max_duration'] = {'value': duration, 'id': activity_id}
            
            # Track max speed
            if speed > pb_data[act_type]['max_speed']['value']:
                pb_data[act_type]['max_speed'] = {'value': speed, 'id': activity_id}
            
            # Calculate pace (min/mile) for running activities
            if distance > 0 and 'run' in act_type.lower():
                pace = duration / distance
                if pace < pb_data[act_type]['best_pace']['value']:
                    pb_data[act_type]['best_pace'] = {'value': pace, 'id': activity_id}
        
        # Display PBs with links
        for act_type, bests in pb_data.items():
            if bests['max_distance']['value'] > 0:
                # Clean up activity type label (remove 'root=' text and capitalize properly)
                clean_type = act_type.replace('root=', '').replace("'", '').title()
                
                col_pb1, col_pb2, col_pb3 = st.columns(3)
                with col_pb1:
                    if bests['max_distance']['id']:
                        st.metric(
                            f"{clean_type} - Longest Distance", 
                            f"{bests['max_distance']['value']:.1f} mi",
                            help=f"[View on Strava](https://www.strava.com/activities/{bests['max_distance']['id']})"
                        )
                        st.markdown(f"[🔗 View Activity](https://www.strava.com/activities/{bests['max_distance']['id']})")
                    else:
                        st.metric(f"{clean_type} - Longest Distance", f"{bests['max_distance']['value']:.1f} mi")
                
                with col_pb2:
                    if bests['max_duration']['id']:
                        st.metric(
                            f"{clean_type} - Longest Duration", 
                            f"{bests['max_duration']['value']:.0f} min",
                            help=f"[View on Strava](https://www.strava.com/activities/{bests['max_duration']['id']})"
                        )
                        st.markdown(f"[🔗 View Activity](https://www.strava.com/activities/{bests['max_duration']['id']})")
                    else:
                        st.metric(f"{clean_type} - Longest Duration", f"{bests['max_duration']['value']:.0f} min")
                
                with col_pb3:
                    if bests['max_speed']['id']:
                        st.metric(
                            f"{clean_type} - Max Speed", 
                            f"{bests['max_speed']['value']:.1f} mph",
                            help=f"[View on Strava](https://www.strava.com/activities/{bests['max_speed']['id']})"
                        )
                        st.markdown(f"[🔗 View Activity](https://www.strava.com/activities/{bests['max_speed']['id']})")
                    else:
                        st.metric(f"{clean_type} - Max Speed", f"{bests['max_speed']['value']:.1f} mph")
                
                # Show best pace for running activities
                if bests['best_pace']['value'] != float('inf') and 'run' in act_type.lower():
                    pace_min = int(bests['best_pace']['value'])
                    pace_sec = int((bests['best_pace']['value'] - pace_min) * 60)
                    if bests['best_pace']['id']:
                        st.metric(
                            f"{clean_type} - Best Pace", 
                            f"{pace_min}:{pace_sec:02d} min/mile",
                            help=f"[View on Strava](https://www.strava.com/activities/{bests['best_pace']['id']})"
                        )
                        st.markdown(f"[🔗 View Best Pace Activity](https://www.strava.com/activities/{bests['best_pace']['id']})")
                    else:
                        st.metric(f"{clean_type} - Best Pace", f"{pace_min}:{pace_sec:02d} min/mile")
        
        # Spatial concentration (if coordinates available)
        if any('start_lat' in act and 'start_lng' in act for act in activities):
            st.subheader("Activity Start Locations")
            
            # Collect coordinates
            lats = []
            longs = []
            activity_names = []
            
            for act in activities:
                if 'start_lat' in act and 'start_lng' in act:
                    try:
                        lat = float(act['start_lat'])
                        lng = float(act['start_lng'])
                        if -90 <= lat <= 90 and -180 <= lng <= 180:  # Valid coordinates
                            lats.append(lat)
                            longs.append(lng)
                            activity_names.append(f"{act.get('type', 'Activity')} - {act.get('distance_miles', 0):.1f}mi")
                    except (ValueError, TypeError):
                        continue
            
            if lats and longs:
                # Create map
                fig_map = px.scatter_mapbox(
                    lat=lats,
                    lon=longs,
                    hover_name=activity_names,
                    zoom=10,
                    height=400,
                    title="Activity Start Points"
                )
                fig_map.update_layout(mapbox_style="open-street-map")
                fig_map.update_layout(margin={"r":0,"t":0,"l":0,"b":0})
                st.plotly_chart(fig_map, width='stretch')
            else:
                st.info("No valid coordinate data found for mapping")
        else:
            st.info("No coordinate data available for spatial visualization")

def enhanced_chat_response(query: str, data: Dict) -> str:
    """Enhanced chat responses using ChatGradient LLM."""
    # Check if ChatGradient is available
    if not LANGCHAIN_AVAILABLE or ChatGradient is None:
        return simple_chat_response(query, data)
    
    try:
        # Initialize the ChatGradient LLM
        llm = ChatGradient(
            model="llama3.3-70b-instruct",
            api_key=os.environ.get("DIGITALOCEAN_INFERENCE_KEY")
        )
        
        # Prepare detailed context about the user's data
        activities = data.get('activities', [])
        total_activities = len(activities)
        total_distance = sum(act.get('distance_km', 0) for act in activities)
        total_time = sum(act.get('duration_min', 0) for act in activities)
        
        # Count activity types
        type_counts = {}
        runs = []
        all_activities_by_distance = []
        
        for act in activities:
            act_type = act.get('type', 'Unknown')
            type_counts[act_type] = type_counts.get(act_type, 0) + 1
            
            # Collect running activities
            if 'run' in act_type.lower():
                runs.append(act)
            
            # Collect all activities for sorting
            if act.get('distance_miles', 0) > 0:
                all_activities_by_distance.append(act)
        
        # Sort activities by distance to find longest
        all_activities_by_distance.sort(key=lambda x: x.get('distance_miles', 0), reverse=True)
        runs.sort(key=lambda x: x.get('distance_miles', 0), reverse=True)
        
        # Get top activities and runs
        longest_activity = all_activities_by_distance[0] if all_activities_by_distance else None
        longest_run = runs[0] if runs else None
        
        # Recent activities
        recent_activities = activities[-5:] if len(activities) >= 5 else activities
        
        # Create detailed context string
        context = f"""
        User's Detailed Strava Data (Imperial Units):
        
        SUMMARY:
        - Total activities: {total_activities}
        - Total distance: {total_distance:.1f} miles
        - Total time: {total_time:.0f} minutes ({total_time/60:.1f} hours)
        - Activity types: {', '.join([f'{t}: {c}' for t, c in type_counts.items()])}
        
        LONGEST ACTIVITIES:
        """
        
        if longest_activity:
            date_str = longest_activity['date'].strftime('%B %d, %Y') if isinstance(longest_activity.get('date'), datetime) else 'Unknown date'
            speed = f", avg speed: {longest_activity.get('speed_mph', 0):.1f} mph" if longest_activity.get('speed_mph', 0) > 0 else ""
            context += f"- Longest overall: {longest_activity.get('distance_miles', 0):.1f} miles ({longest_activity.get('type', 'Unknown')}) on {date_str}, duration: {longest_activity.get('duration_min', 0):.0f} minutes{speed}\n"
        
        if longest_run and longest_run != longest_activity:
            date_str = longest_run['date'].strftime('%B %d, %Y') if isinstance(longest_run.get('date'), datetime) else 'Unknown date'
            pace = f", pace: {longest_run.get('pace_min_per_mile', 0):.1f} min/mile" if longest_run.get('pace_min_per_mile', 0) > 0 else ""
            context += f"- Longest run: {longest_run.get('distance_miles', 0):.1f} miles on {date_str}, duration: {longest_run.get('duration_min', 0):.0f} minutes{pace}\n"
        
        # Add top 5 longest activities
        context += "\nTOP 5 LONGEST ACTIVITIES:\n"
        for i, act in enumerate(all_activities_by_distance[:5], 1):
            date_str = act['date'].strftime('%B %d, %Y') if isinstance(act.get('date'), datetime) else 'Unknown date'
            if 'run' in act.get('type', '').lower() and act.get('pace_min_per_mile', 0) > 0:
                pace = f", pace: {act.get('pace_min_per_mile', 0):.1f} min/mile"
            elif act.get('speed_mph', 0) > 0:
                pace = f", avg speed: {act.get('speed_mph', 0):.1f} mph"
            else:
                pace = ""
            context += f"{i}. {act.get('distance_miles', 0):.1f} miles - {act.get('type', 'Unknown')} on {date_str} ({act.get('duration_min', 0):.0f} min{pace})\n"
        
        # Add recent activities
        context += "\nRECENT ACTIVITIES:\n"
        for act in reversed(recent_activities):
            date_str = act['date'].strftime('%B %d, %Y') if isinstance(act.get('date'), datetime) else 'Unknown date'
            if 'run' in act.get('type', '').lower() and act.get('pace_min_per_mile', 0) > 0:
                pace = f", pace: {act.get('pace_min_per_mile', 0):.1f} min/mile"
            elif act.get('speed_mph', 0) > 0:
                pace = f", avg speed: {act.get('speed_mph', 0):.1f} mph"
            else:
                pace = ""
            context += f"- {act.get('distance_miles', 0):.1f} miles - {act.get('type', 'Unknown')} on {date_str} ({act.get('duration_min', 0):.0f} min{pace})\n"
        
        # Prepare messages for the LLM
        messages = [
            (
                "system",
                f"You are a helpful Strava data analyst assistant. You help users understand their fitness data and provide insights. You have access to their complete activity history and can answer specific questions about their workouts.\n\nHere is the user's detailed data:\n{context}\n\nYou can see their longest runs, recent activities, and complete statistics. Answer questions about their specific activities, provide insights, and be encouraging about their fitness journey. When they ask about 'longest run' or similar, refer to the specific data provided above."
            ),
            ("human", query)
        ]
        
        # Get response from LLM
        ai_msg = llm.invoke(messages)
        print(ai_msg)
        return ai_msg.content
        
    except Exception as e:
        # Fallback to simple responses if LLM fails
        st.warning(f"LLM unavailable ({str(e)}), using basic responses.")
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
            date_str = max_activity['date'].strftime('%B %d, %Y') if isinstance(max_activity.get('date'), datetime) else 'Unknown date'
            return f"Your longest activity was {max_distance:.1f} miles ({max_activity.get('type', 'Unknown')} on {date_str})."
        elif 'time' in query_lower or 'duration' in query_lower:
            max_activity = max(activities, key=lambda x: x.get('duration_min', 0))
            max_time = max_activity.get('duration_min', 0)
            date_str = max_activity['date'].strftime('%B %d, %Y') if isinstance(max_activity.get('date'), datetime) else 'Unknown date'
            return f"Your longest workout was {max_time:.1f} minutes ({max_activity.get('type', 'Unknown')} on {date_str})."
    
    elif any(word in query_lower for word in ['recent', 'last', 'latest']):
        if activities:
            recent_activity = activities[-1]
            date_str = recent_activity['date'].strftime('%B %d, %Y') if isinstance(recent_activity.get('date'), datetime) else 'Unknown date'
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
    st.title("🏃‍♂️ Strava Data Analysis Chat Agent")
    st.markdown("---")
    
    # Chat interface at the top
    st.header("💬 Chat Setup & Data Fetch")
    
    # Check if we have data
    data_file = Path("strava_data.csv")
    data = load_strava_data()
    
    if data is None or not data.get('activities'):
        st.info("👋 Welcome! To get started, please enter your Strava API credentials below to fetch your activity data.")
        
        col1, col2 = st.columns(2)
        with col1:
            client_id = st.text_input(
                "Strava Client ID",
                help="Get this from your Strava API application settings"
            )
        with col2:
            client_secret = st.text_input(
                "Strava Client Secret", 
                type="password",
                help="Get this from your Strava API application settings"
            )
        
        if st.button("🔄 Fetch My Strava Data", type="primary"):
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
        
        # Show instructions
        with st.expander("ℹ️ How to get Strava API credentials"):
            st.markdown("""
            1. Go to [Strava API Settings](https://www.strava.com/settings/api)
            2. Create a new application if you don't have one
            3. Copy your Client ID and Client Secret
            4. Paste them above and click "Fetch My Strava Data"
            """)
        return
    
    # Sidebar for configuration
    with st.sidebar:
        st.header("Configuration")
        
        # Data refresh button
        if st.button("🔄 Re-fetch Data"):
            # Show credential inputs in sidebar for re-fetching
            client_id = st.text_input("Client ID", key="sidebar_client_id")
            client_secret = st.text_input("Client Secret", type="password", key="sidebar_client_secret")
            if st.button("Fetch", key="sidebar_fetch") and client_id and client_secret:
                with st.spinner("Re-fetching data..."):
                    success = run_strava_fetch(client_id, client_secret)
                    if success:
                        st.rerun()
        
        st.markdown("---")
        
        # Data info
        st.subheader("Data Info")
        if data_file.exists():
            st.success("✅ Strava data found")
            file_size = data_file.stat().st_size / 1024  # KB
            st.info(f"File size: {file_size:.1f} KB")
            st.info(f"Activities: {len(data['activities'])}")
        else:
            st.error("❌ No Strava data found")
    
    # Chat interface with data
    st.header("💬 Chat with Your Data")
    
    # Show chat status
    if LANGCHAIN_AVAILABLE and ChatGradient is not None and os.environ.get("DIGITALOCEAN_INFERENCE_KEY"):
        st.success("🤖 AI Chat powered by ChatGradient (llama3.3-70b-instruct)")
    elif not LANGCHAIN_AVAILABLE:
        st.error("❌ ChatGradient not available - using basic responses. Check langchain-gradient installation.")
    elif not os.environ.get("DIGITALOCEAN_INFERENCE_KEY"):
        st.warning("⚠️ No DIGITALOCEAN_INFERENCE_KEY found - using basic responses. Add your key to enable AI chat.")
    else:
        st.warning("⚠️ AI Chat unavailable - using basic responses.")
    
    st.info("Ask me about your activities! Try: 'How many total activities?', 'What's my longest run?', 'Show my average distance'")
    
    # Initialize chat history
    if "messages" not in st.session_state:
        st.session_state.messages = [
            {
                "role": "assistant", 
                "content": f"Hello! I'm your Strava data analyst. I can help you explore your {len(data['activities'])} activities. What would you like to know about your training data?"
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
    st.header("📊 Activity Overview")
    stats = create_summary_stats(data)
    
    if stats:
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Activities", stats['total_activities'])
        with col2:
            st.metric("Total Distance", f"{stats['total_distance']:.1f} miles")
        with col3:
            st.metric("Total Time", f"{stats['total_duration']:.0f} min")
        with col4:
            st.metric("Avg Distance", f"{stats['avg_distance']:.1f} miles")
    
    # Visualizations
    st.header("📈 Interactive Data Visualizations")
    create_visualizations(data)
    
    # Raw data view (optional)
    with st.expander("🔍 View Raw Data"):
        import pandas as pd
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