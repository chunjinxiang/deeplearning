# Court Registration and Homography

This package provides the geometry and guarded homography tracking used by the current CourtVision backend, alongside retained annotation and model research code. The `court_registration_v2` directory is the established **internal import identifier**, not another final model.

For the user workflow, open [13 — CourtVision Backend Integration Walkthrough](../../notebooks/backend/13_CourtVision_Backend_Integration_Walkthrough.ipynb). For annotation and geometry research, read [12 — Court Calibration and Homography Validation](../../notebooks/court_registration/12_Court_Calibration_and_Homography_Validation.ipynb).

| Module | Function and scope |
|---|---|
| [core.py](core.py) | Source identity, native-pixel annotation validation, explicit templates and checked homography fitting |
| [video_tracking.py](video_tracking.py) | Shared `RegistrationTracker`: camera motion, support/geometry checks, failure latch and explicit reinitialization |
| [workflow_policy.py](workflow_policy.py) | Research exclusions and protections, including source/derived identity checks |
| [half_court.py](half_court.py) | Selected-basket views and reviewed metric calibration research; does not give the backend measured venue dimensions |
| [gui.py](gui.py), [suggestions.py](suggestions.py) | Research annotation interface and unverified proposals |
| [learning.py](learning.py), [phase4.py](phase4.py), [augmentation.py](augmentation.py) | Separate learning/readiness/augmentation experiments; opening the backend does not train these models |

Research bundle locks in `phase4.py` record exact source paths and digests; historical tools and snapshots import this namespace. Keeping it preserves those interfaces without compatibility aliases or duplicate tracker implementations. The public imports, schema values, cell IDs, data paths and safety thresholds are unchanged. The [archived naming review](../../archives/documentation/development/COURTVISION_FINAL_NAMING_REVIEW.md) records the deferred package migration.

Related locations retain their distinct roles:

- `tools/court_registration_v2/`: annotation, research runners, reports and the step-12 notebook builder. Phase names identify actual experiments.
- `tests/court_registration_v2/`: regression coverage for those APIs and research gates.
- `data/court_registration_v2/`: templates, annotations, provenance, policies and manifests; preserve identifiers and permissions.
- `outputs/court_registration_v2/`: historical results, executed notebooks, source snapshots and locked bundles; preserve original paths and hashes.

The backend uses unitless local paint coordinates, manual corner confirmation and null mappings on failure. The research notebook's verified-dimension requirements do not imply that the backend measures an entire physical court. Neither the package name nor a successful geometric fit establishes model accuracy.
