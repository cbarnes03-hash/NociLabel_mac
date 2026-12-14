"""`python -m vitaldb_explorer.labelling` starts the labelling app; `... labelling.cli` is the researcher CLI."""
import sys

from .app import main

sys.exit(main())
