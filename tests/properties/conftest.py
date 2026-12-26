"""Settings of the property tests in this folder, which `make test-properties` runs.

Hypothesis draws the inputs. It belongs to the dev extra, so without it pytest skips the test
files of this folder and runs the other tests as before.

The profile `gate` is the default. It draws the same inputs in every run, so a failure never
depends on chance. The profile `search` draws new inputs in every run, ten times as many, and is
meant for the time before a release:

    python -m pytest tests/properties --hypothesis-profile=search

Once the cause of a failure found there is fixed, its input is pinned in the test with
``@example``, so that the profile `gate` runs it from then on.

The profile `mutation` is for `make mutation`. It draws the inputs of `gate` and stops at the first
that fails, while the other two then look for a smaller one, which can take a minute.
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    from hypothesis import HealthCheck, Phase, settings
except ImportError:
    pass
else:
    # A busy machine or a slow file system must not fail a test, so neither the time of one input
    # nor the time it takes to draw the inputs is limited.
    untimed = settings(
        settings.get_profile("default"),
        deadline=None,
        suppress_health_check=[HealthCheck.too_slow],
    )
    settings.register_profile("gate", untimed, derandomize=True, database=None)
    settings.register_profile("search", untimed, max_examples=1000, print_blob=True)
    settings.register_profile(
        "mutation", settings.get_profile("gate"), phases=(Phase.explicit, Phase.generate)
    )
    settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE") or "gate")
