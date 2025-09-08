# backend/utils.py

from datetime import datetime

def month_bucket(date_str: str | None) -> str:
    if not date_str:
        return "Unknown"
    # try multiple formats
    for fmt in ("%B %d, %Y", "%B %Y", "%b %d, %Y", "%d %B %Y", "%Y-%m-%d"):
        try:
            dt = datetime.strptime(date_str, fmt)
            return dt.strftime("%Y-%m")
        except Exception:
            continue
    return "Unknown"