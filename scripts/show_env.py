"""Print the detected compute environment. CPU-safe, no torch required.

Usage: python scripts/show_env.py
"""
import json
from esp_dti.common.device import describe_compute

if __name__ == "__main__":
    print(json.dumps(describe_compute(), indent=2))
