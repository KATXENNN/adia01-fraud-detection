"""Automated Locust Load Test Runner & Markdown Report Generator (Task A4 — Fatimazahra).

Checks live service reachability, executes Locust against Kafka (`transactions.raw`)
and/or the NEXORA Streamlit Dashboard (`http://localhost:8502`), exports CSV + HTML
reports, and generates a clean Markdown summary (`docs/load_test_fatimazahra.md`).

Usage (Windows PowerShell):
  python -m scripts.run_load_test --users 10 --spawn-rate 2 --duration 30s
  python -m scripts.run_load_test --mode kafka --users 20 --spawn-rate 5 --duration 30s
  python -m scripts.run_load_test --mode dashboard --users 10 --duration 20s --host http://localhost:8502
"""
from __future__ import annotations

import argparse
import csv
import socket
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

from common.config import KAFKA_BOOTSTRAP

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "data" / "monitoring"
REPORT_MD = REPO_ROOT / "docs" / "load_test_fatimazahra.md"


def _tcp_open(host: str, port: int, timeout: float = 1.5) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _generate_markdown_report(
    stats_csv: Path,
    args: argparse.Namespace,
    html_report: Path,
) -> Path:
    rows = []
    if stats_csv.exists():
        with stats_csv.open("r", encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))

    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    lines = [
        "# Rapport de Test de Charge — Locust (Task A4 · Fatimazahra)",
        "",
        f"- **Date d'exécution :** {now}",
        f"- **Mode :** `{args.mode}`",
        f"- **Utilisateurs virtuels :** `{args.users}` (montée en charge : `{args.spawn_rate}/s`)",
        f"- **Durée :** `{args.duration}`",
        f"- **Cible Dashboard :** `{args.host}`",
        f"- **Broker Kafka/Redpanda :** `{KAFKA_BOOTSTRAP}`",
        f"- **Rapport HTML interactif :** `{html_report.relative_to(REPO_ROOT)}`",
        "",
        "## Résultats mesurés",
        "",
        "| Type | Endpoint / Opération | Requêtes | Échecs | Débit (req/s) | Médiane (ms) | P95 (ms) | P99 (ms) | Max (ms) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r.get('Type', '')} | `{r.get('Name', '')}` | "
            f"{r.get('Request Count', '0')} | {r.get('Failure Count', '0')} | "
            f"{float(r.get('Requests/s', 0) or 0):.2f} | "
            f"{r.get('Median Response Time', '0')} | "
            f"{r.get('95%', '0')} | {r.get('99%', '0')} | "
            f"{r.get('Max Response Time', '0')} |"
        )

    lines += [
        "",
        "## Limites & observations",
        "",
        "- Ce test est exécuté sur une machine locale Windows (Docker Desktop, broker Redpanda 1 nœud, 1 Go RAM).",
        "- `kafka_produce_valid` et `kafka_produce_corrupt` (1 % de messages corrompus vers la DLQ) mesurent le débit d'ingestion côté producer `confluent-kafka`.",
        "- `dashboard_health` et `dashboard_home` mesurent la réactivité HTTP de NEXORA (Streamlit) sous accès concurrents sans blocage par Kafka.",
    ]

    REPORT_MD.parent.mkdir(parents=True, exist_ok=True)
    REPORT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return REPORT_MD


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ADIA-01/NEXORA Locust load test and generate report.")
    parser.add_argument("--mode", choices=["all", "kafka", "dashboard"], default="all")
    parser.add_argument("-u", "--users", type=int, default=10, help="Concurrent virtual users (default: 10).")
    parser.add_argument("-r", "--spawn-rate", type=int, default=2, help="Users spawned per second (default: 2).")
    parser.add_argument("-t", "--duration", default="30s", help="Test duration, e.g. 30s, 1m (default: 30s).")
    parser.add_argument("--host", default="http://localhost:8502", help="NEXORA dashboard URL.")
    args = parser.parse_args()

    # Pre-flight reachability checks
    k_host, _, k_port_s = KAFKA_BOOTSTRAP.partition(":")
    kafka_up = _tcp_open(k_host, int(k_port_s or 19092))
    parsed_host = urlparse(args.host)
    dash_up = _tcp_open(parsed_host.hostname or "127.0.0.1", parsed_host.port or 8502)

    if args.mode in {"all", "kafka"} and not kafka_up:
        print(f"[ERREUR] Redpanda/Kafka injoignable sur {KAFKA_BOOTSTRAP}. Lancez d'abord : docker compose up -d")
        sys.exit(1)
    if args.mode in {"all", "dashboard"} and not dash_up:
        print(f"[ERREUR] Dashboard NEXORA injoignable sur {args.host}. Lancez d'abord : docker compose up -d --build dashboard")
        sys.exit(1)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_prefix = OUT_DIR / "load_test"
    html_report = OUT_DIR / "load_test_report.html"

    cmd = [
        sys.executable,
        "-m",
        "locust",
        "-f",
        str(REPO_ROOT / "tests" / "locustfile.py"),
        "--headless",
        "-u",
        str(args.users),
        "-r",
        str(args.spawn_rate),
        "-t",
        args.duration,
        "--host",
        args.host,
        "--csv",
        str(csv_prefix),
        "--html",
        str(html_report),
    ]
    if args.mode == "kafka":
        cmd.append("KafkaTransactionLoadUser")
    elif args.mode == "dashboard":
        cmd.append("DashboardLoadUser")

    print("Lancement Locust :", " ".join(cmd))
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT))
    stats_csv = Path(f"{csv_prefix}_stats.csv")
    report = _generate_markdown_report(stats_csv, args, html_report)
    print(f"\nRapport Markdown généré : {report}")
    print(f"Rapport HTML Locust     : {html_report}")
    sys.exit(proc.returncode)


if __name__ == "__main__":
    main()
