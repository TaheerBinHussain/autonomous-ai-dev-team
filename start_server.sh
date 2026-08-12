#!/bin/bash
# start_server.sh — Starts the DigitalSofts AI team server and keeps it alive
cd /home/taheer-bin-hussain/digitalSofts-ai-team
source venv/bin/activate
exec uvicorn app.main:app --port 8000
