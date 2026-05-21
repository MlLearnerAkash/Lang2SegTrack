#!/bin/bash
# Setup script for running Lang2SegTrack with live camera capture
# Usage: ./run_with_cameras.sh [python args]

set -e

# Source conda
eval "$(conda shell.bash hook)"

# Activate py311 environment
conda activate py311

# Source StApi environment setup (required for Sentech camera access)
if [ -f "/opt/sentech/.stprofile" ]; then
    echo "Loading StApi environment from /opt/sentech/.stprofile"
    source /opt/sentech/.stprofile
else
    echo "Warning: /opt/sentech/.stprofile not found. Camera support may fail."
fi

# Run the script
cd "$(dirname "$0")"
python main.py "$@"
