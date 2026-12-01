"""March-only probabilistic forecasting and inventory experiment commands."""

import argparse

from demand_inventory.freshretail_phase3 import connection
from demand_inventory.freshretail_phase3_data import save_json
from demand_inventory.freshretail_phase4_data import ROOT, load_config, prepare
from demand_inventory.freshretail_phase4_decisions import evaluate
from demand_inventory.freshretail_phase4_forecasts import generate
from demand_inventory.freshretail_phase4_models import train_models


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=(
        "prepare", "train", "forecast", "decide", "verify-forecast", "verify-decision",
        "validate-final",
    ))
    args = parser.parse_args()
    config, config_id = load_config()
    ROOT.mkdir(parents=True, exist_ok=True)
    if args.stage == "validate-final":
        from demand_inventory.final_protocol import validate_final

        print(validate_final(config, config_id))
        return
    runners = {
        "prepare": prepare, "train": train_models, "forecast": generate, "decide": evaluate,
        "verify-forecast": lambda db, c, k: generate(db, c, k, reload=True),
        "verify-decision": lambda db, c, k: evaluate(db, c, k, reload=True),
    }
    resources = config["resources"]
    options = {"resources": {"duckdb_threads": resources["threads"],
                             "duckdb_memory": resources["duckdb_memory"]}}
    with connection(options) as db:
        result = runners[args.stage](db, config, config_id)
    path = ROOT / f"{args.stage}.json"
    save_json(path, result)
    print(path)


if __name__ == "__main__":
    main()
