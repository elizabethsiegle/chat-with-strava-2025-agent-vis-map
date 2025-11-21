#!/usr/bin/env python3
"""
Strava Activity Data Fetcher

Fetches activity data from Strava API and saves to CSV files.
Calories data requires detailed activity fetching due to API limitations.

Install dependencies: pip install -r requirements.txt
"""

import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

try:
    import pandas as pd
    from stravalib.client import Client
    from stravalib.exc import RateLimitExceeded
except ImportError:
    print("Missing required packages. Please run: pip install -r requirements.txt")
    sys.exit(1)


def get_credentials() -> Tuple[str, str]:
    """Get Strava API credentials from file or user input.
    
    Returns:
        Tuple of (client_id, client_secret)
    """
    credentials_file = Path("credentials.json")
    
    if credentials_file.exists():
        try:
            with open(credentials_file, "r") as f:
                credentials = json.load(f)
                return credentials["client_id"], credentials["client_secret"]
        except (KeyError, json.JSONDecodeError) as e:
            print(f"Error reading credentials file: {e}")
    
    # Prompt for credentials if file doesn't exist or is invalid
    print("Please provide your Strava API credentials:")
    client_id = input("Client ID: ").strip()
    client_secret = input("Client Secret: ").strip()
    
    # Save credentials for future use
    try:
        with open(credentials_file, "w") as f:
            json.dump({"client_id": client_id, "client_secret": client_secret}, f, indent=2)
        print(f"Credentials saved to {credentials_file}")
    except IOError as e:
        print(f"Warning: Could not save credentials: {e}")
    
    return client_id, client_secret


def get_authorized_client(client_id: str, client_secret: str, redirect_uri: str) -> Client:
    """Get an authorized Strava client.
    
    Args:
        client_id: Strava application client ID
        client_secret: Strava application client secret  
        redirect_uri: OAuth redirect URI
        
    Returns:
        Authenticated Strava client
    """
    client = Client()
    
    # Generate authorization URL
    auth_url = client.authorization_url(
        client_id=client_id,
        redirect_uri=redirect_uri,
        scope=["read", "activity:read_all"]
    )
    
    print(f"\n1. Open this URL in your browser:\n{auth_url}")
    print("2. Authorize the application")
    print("3. Copy the authorization code from the redirected URL\n")
    
    code = input("Enter the authorization code: ").strip()
    
    if not code:
        print("Error: No authorization code provided")
        sys.exit(1)
    
    try:
        token_response = client.exchange_code_for_token(
            client_id=client_id,
            client_secret=client_secret,
            code=code
        )
        client.access_token = token_response["access_token"]
        print("✓ Authorization successful!")
        return client
        
    except Exception as e:
        print(f"Error during authorization: {e}")
        print("Please check your credentials and authorization code.")
        sys.exit(1)


def fetch_activities(client: Client, limit: Optional[int] = None) -> pd.DataFrame:
    """Fetch activities from Strava API.
    
    Args:
        client: Authenticated Strava client
        limit: Maximum number of activities to fetch (None for all)
        
    Returns:
        DataFrame containing activity data
    """
    print("Fetching activities from Strava...")
    
    try:
        activities = client.get_activities(limit=limit)
        data = []
        
        for i, activity in enumerate(activities, 1):
            if activity is None:
                continue
                
            # Convert duration to minutes immediately
            duration_min = 0
            if activity.moving_time:
                if hasattr(activity.moving_time, 'total_seconds'):
                    # Python timedelta object
                    duration_min = activity.moving_time.total_seconds() / 60
                elif hasattr(activity.moving_time, 'seconds'):
                    # Strava Duration object - convert to seconds then minutes
                    duration_min = float(activity.moving_time.seconds) / 60
                else:
                    # Try to convert to float (in case it's already in seconds)
                    try:
                        duration_min = float(activity.moving_time) / 60
                    except (ValueError, TypeError):
                        duration_min = 0
            
            # Format location as string
            location = None
            if activity.start_latlng:
                try:
                    # Handle LatLon object with .lat and .lon attributes
                    if hasattr(activity.start_latlng, 'lat') and hasattr(activity.start_latlng, 'lon'):
                        location = f"({activity.start_latlng.lat:.6f}, {activity.start_latlng.lon:.6f})"
                    # Handle list/tuple format [lat, lon]
                    elif len(activity.start_latlng) >= 2:
                        location = f"({activity.start_latlng[0]:.6f}, {activity.start_latlng[1]:.6f})"
                except (AttributeError, TypeError, IndexError):
                    location = str(activity.start_latlng)
            
            row = {
                "id": activity.id,
                "date": activity.start_date_local.date(),
                "time_of_day": activity.start_date_local.time(),
                "type": str(activity.sport_type) if activity.sport_type else "Unknown",
                "distance_km": round(float(activity.distance) / 1000, 2) if activity.distance else 0,
                "average_speed_ms": float(activity.average_speed) if activity.average_speed else 0,
                "duration_min": round(duration_min, 2),
                "elevation_gain_m": float(activity.total_elevation_gain) if activity.total_elevation_gain else 0,
                "avg_heart_rate_bpm": activity.average_heartrate,
                "start_location": location,
                "kudos_count": activity.kudos_count or 0,
            }
            data.append(row)
            
            if i % 50 == 0:
                print(f"Processed {i} activities...")
                
    except RateLimitExceeded:
        print("\nAPI rate limit exceeded. Please wait 15 minutes before retrying.")
        print("Limits: 200 requests per 15 minutes, 2000 requests per day")
        sys.exit(1)
    except Exception as e:
        print(f"Error fetching activities: {e}")
        sys.exit(1)
        
    if not data:
        print("No activities found.")
        return pd.DataFrame()
        
    df = pd.DataFrame(data)
    print(f"Successfully fetched {len(df)} activities")

    # Convert speed to pace (min/km) for running activities
    if not df.empty:
        running_mask = df["type"].str.contains("Run", case=False, na=False)
        speed_mask = (df["average_speed_ms"] > 0) & df["average_speed_ms"].notna()
        
        df["average_pace_min_km"] = None
        pace_mask = running_mask & speed_mask
        
        if pace_mask.any():
            # Convert m/s to min/km: (1000 / speed_ms) / 60
            df.loc[pace_mask, "average_pace_min_km"] = (
                1000 / (df.loc[pace_mask, "average_speed_ms"] * 60)
            ).round(2)

    return df


def fetch_calories(client: Client, df: pd.DataFrame) -> pd.DataFrame:
    """Fetch detailed calories data for activities.
    
    Args:
        client: Authenticated Strava client
        df: DataFrame with basic activity data
        
    Returns:
        DataFrame with calories data merged
    """
    if df.empty:
        return df
        
    calories_file = Path("strava_data_calories.csv")
    
    # Load existing calories data
    if calories_file.exists():
        try:
            df_calories = pd.read_csv(calories_file)
        except Exception as e:
            print(f"Warning: Could not read calories file: {e}")
            df_calories = pd.DataFrame(columns=["id", "calories_kcal"])
    else:
        df_calories = pd.DataFrame(columns=["id", "calories_kcal"])
    
    # Filter activities that support calories (Run, Ride, etc.)
    calorie_activities = df[df["type"].isin(["Run", "Ride", "VirtualRide", "Swim"])].copy()
    
    if calorie_activities.empty:
        print("No activities found that support calories data.")
        return df.merge(df_calories, on="id", how="left")
    
    # Find activities that need calories data
    existing_ids = set(df_calories["id"].values) if not df_calories.empty else set()
    missing_ids = calorie_activities[~calorie_activities["id"].isin(existing_ids)]["id"].tolist()
    
    if not missing_ids:
        print("All activities already have calories data.")
        return df.merge(df_calories, on="id", how="left")
    
    print(f"\nFound {len(missing_ids)} activities missing calories data.")
    print("Warning: This will make additional API calls (rate limit: 200/15min, 2000/day)")
    
    fetch_calories = input("Fetch calories data? [y/N]: ").lower().strip()
    if fetch_calories not in ['y', 'yes']:
        return df.merge(df_calories, on="id", how="left")
    
    new_calories_data = []
    
    for i, activity_id in enumerate(missing_ids, 1):
        try:
            print(f"Fetching calories for activity {activity_id} ({i}/{len(missing_ids)})...")
            detailed_activity = client.get_activity(activity_id)
            
            calories = getattr(detailed_activity, 'calories', None)
            new_calories_data.append({
                "id": activity_id,
                "calories_kcal": calories
            })
            
        except RateLimitExceeded:
            print(f"\nRate limit exceeded after {i-1} requests.")
            print("Saving progress and exiting...")
            break
        except Exception as e:
            print(f"Error fetching activity {activity_id}: {e}")
            new_calories_data.append({"id": activity_id, "calories_kcal": None})
    
    # Save new calories data
    if new_calories_data:
        df_new_calories = pd.DataFrame(new_calories_data)
        df_calories = pd.concat([df_calories, df_new_calories], ignore_index=True)
        df_calories = df_calories.drop_duplicates(subset=["id"], keep="last")
        
        try:
            df_calories.to_csv(calories_file, index=False)
            print(f"Saved calories data to {calories_file}")
        except Exception as e:
            print(f"Warning: Could not save calories data: {e}")
    
    return df.merge(df_calories, on="id", how="left")


def main():
    """Main function to orchestrate Strava data fetching."""
    print("Strava Activity Data Fetcher")
    print("===========================\n")
    
    # Get credentials and authenticate
    client_id, client_secret = get_credentials()
    redirect_uri = "http://localhost"
    client = get_authorized_client(client_id, client_secret, redirect_uri)
    
    # Fetch activity data
    df = fetch_activities(client)
    
    if df.empty:
        print("No activities to process. Exiting.")
        return
    
    # Save basic activity data
    output_file = Path("strava_data.csv")
    try:
        df.to_csv(output_file, index=False)
        print(f"\n✓ Basic activity data saved to {output_file}")
    except Exception as e:
        print(f"Error saving basic data: {e}")
        return
    
    # Fetch and merge calories data
    print("\nProcessing calories data...")
    df_with_calories = fetch_calories(client, df)
    
    # Save complete data
    try:
        df_with_calories.to_csv(output_file, index=False)
        print(f"\n✓ Complete data saved to {output_file}")
        print(f"✓ Total activities: {len(df_with_calories)}")
        
        # Display summary statistics
        if not df_with_calories.empty:
            print("\nActivity Summary:")
            print("-" * 20)
            activity_counts = df_with_calories["type"].value_counts()
            for activity_type, count in activity_counts.head().items():
                print(f"{activity_type}: {count}")
                
    except PermissionError:
        print(f"\nError: Cannot write to {output_file}")
        print("Please close the file if it's open in another application.")
    except Exception as e:
        print(f"Error saving complete data: {e}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nOperation cancelled by user.")
    except Exception as e:
        print(f"\nUnexpected error: {e}")
        sys.exit(1)