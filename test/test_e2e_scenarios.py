#!/usr/bin/env python3

"""
Author: Rajib Dash
The end-to-end verification scenarios of the package, collected by pytest.

The scenarios are defined in `fault_handling_agent.train_and_test` so that they can
also be run on an installed package (`fha-verify`). Importing the functions here makes
pytest run them with the rest of the test suite:

* BTS transport alarm storm prevention           (Appendix B)
* AI Framework training and cable correlation    (Sections 5.5 and 5.8.2)
* self-healing and assisted recovery             (Sections 5.4.6 and 5.9.3)
* O-RAN alarm raise, cease and reporting         (O-RAN.WG4.TS.MP.0 clause 11)
"""

from fault_handling_agent.train_and_test import (  # noqa: F401 - imported for pytest collection
    test_ai_framework_and_inter_ne_correlation,
    test_bts_transport_alarm_storm,
    test_oran_alarm_raise_cease_and_reporting,
    test_self_healing_and_assisted_recovery,
)
