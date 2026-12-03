#!/bin/sh
cd "$(dirname "$0")" || exit 1
if command -v python3 >/dev/null 2>&1; then
    python3 start.py
else
    echo "Python 3.9 or newer is required. Install Python from python.org, then reopen this launcher."
fi
printf '\nPress Return to close this window.'
read -r answer
