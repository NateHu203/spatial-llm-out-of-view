"""Team release R0 (INSTRUCTIONS_v2): one shared runner for the four question domains, small domain tools, and the
records that make every result traceable. Importing this package loads nothing heavy (no torch, no models).

Plain: schema.py says what a question, a tool call and a result row look like; scoring.py marks answers; data.py
reads a question bundle; artifacts.py and approvals.py record exactly what ran and under which permission; tools/
holds the domain tools; runner.py, worker.py and models.py run the models one at a time; tools/team_run.py (repo
root) is the command line.
"""
SCHEMA_VERSION = 'team-v1'
