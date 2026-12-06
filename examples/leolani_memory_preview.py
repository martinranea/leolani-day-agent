"""Launch the opt-in Leolani text memory preview using existing tenant settings."""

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
    parser.add_argument("--conversation", action="store_true", help="Use the day interviewer instead of the review preview")
    parser.add_argument("--agent", choices=["v2", "v1"], default="v2",
                        help="With --conversation: v2 = new agent (day_agent.py, default), v1 = previous (day_dialogue.py)")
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
    print("Starting Leolani", f"DAY AGENT {args.agent}" if args.conversation else "MEMORY PREVIEW", "for tenant:", tenant)
    print("Memory output:", args.output.resolve())
    print("ChatUI commands:", "/start, /next, /finish, /memory, /help" if args.conversation else "/save, /discard, /memory, /help", ". Stop with Ctrl+C.")
    profiles = ["config/custom.config", "config/credentials.config", "config/memory-preview.config"]
    if args.conversation:
        profiles.append("config/day-agent.config" if args.agent == "v2" else "config/day-dialogue.config")
    run_module(profiles)


if __name__ == "__main__":
    main()
