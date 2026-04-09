# Workspace

## Overview

Intelligent Business Analytics Web App built with Python/Streamlit. Upload CSV or Excel datasets to get automated insights, trend analysis, anomaly detection, and actionable recommendations — all without external API keys.

## Stack

- **Monorepo tool**: pnpm workspaces
- **Node.js version**: 24
- **Package manager**: pnpm
- **Python version**: 3.12
- **Analytics App**: Streamlit + Pandas + Plotly + SciPy
- **API framework**: Express 5
- **Database**: PostgreSQL + Drizzle ORM
- **Validation**: Zod (`zod/v4`), `drizzle-zod`
- **API codegen**: Orval (from OpenAPI spec)
- **Build**: esbuild (CJS bundle)

## Analytics App Features

- File upload (CSV/Excel)
- Auto-detection of numeric, categorical, and date columns
- KPI metrics and summary statistics
- Trend detection with growth percentage
- Category comparison charts
- Correlation heatmap and scatter plot explorer
- Anomaly detection using IQR method
- Rule-based AI Insights Engine
- Business recommendations
- Downloadable reports (TXT and Excel)

## Key Files

- `app.py` — Main Streamlit application
- `.streamlit/config.toml` — Streamlit server configuration

## Key Commands

- `streamlit run app.py --server.port 5000` — run the analytics app
- `pnpm run typecheck` — full typecheck across all packages
- `pnpm run build` — typecheck + build all packages
- `pnpm --filter @workspace/api-spec run codegen` — regenerate API hooks and Zod schemas from OpenAPI spec
- `pnpm --filter @workspace/db run push` — push DB schema changes (dev only)
- `pnpm --filter @workspace/api-server run dev` — run API server locally

See the `pnpm-workspace` skill for workspace structure, TypeScript setup, and package details.
