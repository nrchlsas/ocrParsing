#!/bin/bash

DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$DIR"

exec ./venv312/bin/python -m uvicorn app:app 
--host 0.0.0.0 
--port 8000 
--reload
