#!/bin/bash
# Detached launcher for the Seed-VC API.
cd /mnt/seedvc
nohup python svc_api.py > /mnt/seedvc/svc.log 2>&1 &
echo $! > /mnt/seedvc/svc.pid
