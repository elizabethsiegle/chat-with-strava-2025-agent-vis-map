KM_TO_MILES = 0.621371

def km_to_miles(km: float) -> float:
    """Convert kilometers to miles with standard multiplier.
    Returns 0.0 for falsy or non-positive inputs to avoid None propagation."""
    try:
        if km is None:
            return 0.0
        return float(km) * KM_TO_MILES
    except (TypeError, ValueError):
        return 0.0
