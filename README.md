# Credit Risk

Existing project workflows remain in `src/credit_risk`; Airflow orchestrates them.
See [Airflow orchestration](docs/airflow_orchestration.md) for prerequisites,
DAG graphs, outcome timing, failures, idempotency and verification evidence.

From the repository root in PowerShell, with Docker Desktop running:

```powershell
./scripts/airflow.ps1 start
./scripts/airflow.ps1 smoke
./scripts/airflow.ps1 scoring -Week 73 -Wait
./scripts/airflow.ps1 evaluation -Week 73 -Wait
./scripts/airflow.ps1 logs
./scripts/airflow.ps1 stop
```

UI: http://localhost:8080. Startup may take about a minute; run smoke after
containers are healthy. Scoring/evaluation are manual historical replay DAGs.
Evaluation uses already released outcomes unless you explicitly add
`-ReleaseOutcome` to simulate historical release. An unreleased outcome skips
performance evaluation. `stop` preserves Airflow metadata and project artifacts.

## Project map

- [Project status](PROJECT_STATE.md): current workstreams, blockers and evidence links.
- [Product brief](docs/product/PRODUCT.md): intended users and product capabilities.
- [Operations documents](docs/operations/): operational and migration handoffs.
- [Business Feature research](research/business_features/README.md): D01–D08, V2, audit specifications and checkpoints.
- [Repository restructuring plan](docs/architecture/repository_restructuring_plan.md) and [current migration map](docs/architecture/repository_migration_map_phase1.md).