```text
kyoto-bus-intelligence/
│
├── README.md
├── pyproject.toml
├── uv.lock
├── .python-version
├── .gitignore
│
├── data/
│   ├── raw/
│   │   └── static_gtfs/
│   │       ├── snapshot_2026-10-28/
│   │       ├── snapshot_2026-10-31/
│   │       └── ...
│   │
│   ├── processed/
│   │   ├── vehicle_positions/
│   │   └── trip_updates/
│   │
│   ├── staging/
│   └── analytics/
│
├── src/
│   └── kyoto_bus/
│       ├── __init__.py
│       ├── config/
│       ├── ingestion/
│       ├── gtfs/
│       ├── validation/
│       ├── transformations/
│       ├── analytics/
│       └── schemas/
│
├── tests/
│   ├── unit/
│   ├── integration/
│   └── fixtures/
│
├── scripts/
│
├── backend/
│   └── api/
│
├── flutter_app/
│
└── docs/
    ├── specification.md
    ├── data_audit.md
    └── architecture.md
```