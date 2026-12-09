"""Launch Leolani, the day agent (src/cltl/llm/day_agent.py), using existing tenant settings."""

import argparse
import configparser
import logging
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tenant-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--conversation", action="store_true",
                        help="Accepted for the old start command; the day agent is always used")
    args = parser.parse_args()
    project = Path(__file__).resolve().parents[1]
    settings = configparser.ConfigParser(interpolation=None)
    with args.tenant_config.open(encoding="utf-8-sig") as stream:
        settings.read_file(stream)
    tenant = settings.get("cltl.event.kombu", "tenant").strip()
    broker = settings.get("cltl.event.kombu", "server").strip()
    if not tenant or not broker or "$" in tenant or "$" in broker:
        parser.error("Tenant configuration must contain resolved tenant and server values")
    os.environ["CLTL_TENANT"] = tenant
    os.environ["CLTL_AMQP_URL"] = broker
    os.environ["CLTL_DAY_MEMORY_DIR"] = str(args.output.resolve())
    os.chdir(project)
    sys.path.insert(0, str(project / "src"))
    from main import main as run_module
    # The upstream config logger logs the complete configuration at INFO.
    logging.getLogger("cltl.combot.infra.config.local").setLevel(logging.WARNING)
    print("Starting Leolani, DAY AGENT, for tenant:", tenant)
    print("Memory output:", args.output.resolve())
    print("Stop with Ctrl+C.")
    profiles = ["config/custom.config", "config/credentials.config", "config/memory-preview.config",
                "config/day-agent.config"]
    run_module(profiles)


if __name__ == "__main__":
    main()
