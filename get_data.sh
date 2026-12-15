#!/usr/bin/env bash
# Download the Intel Berkeley Research Lab data (official host).
set -e
mkdir -p data/raw && cd data/raw
curl -L -o data.txt.gz http://db.csail.mit.edu/labdata/data.txt.gz && gunzip -f data.txt.gz
curl -L -o connectivity.txt http://db.csail.mit.edu/labdata/connectivity.txt
curl -L -o mote_locs.txt http://db.csail.mit.edu/labdata/mote_locs.txt
cd ../.. && python src/check_data.py
