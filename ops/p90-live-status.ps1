# Read the prospective comparison on the EMS research VM using the existing SSH key.
ssh -o BatchMode=yes -o StrictHostKeyChecking=yes root@192.168.20.50 'cd /srv/ems-dk1-lab/chronos-annual && ../.venv/bin/python -B -m scripts.live_p90_shadow status'
exit $LASTEXITCODE

