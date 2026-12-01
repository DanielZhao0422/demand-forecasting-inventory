"""Write the Phase 5 executable registry and lock using the local checked environment."""

from demand_inventory.freshretail_phase3_data import digest
from demand_inventory.phase5 import FREEZE, LOCK, PROPOSAL, REGISTRY, freeze_definition
from demand_inventory.phase5_access import canonical, read_json
from demand_inventory.phase5_scoring import contrasts


def main():
    entries = contrasts(read_json(PROPOSAL))
    rows = [canonical(entry).decode().strip() for entry in entries]
    REGISTRY.write_text("[\n" + ",\n".join(rows) + "\n]\n", encoding="utf-8")
    FREEZE.write_bytes(canonical(freeze_definition()))
    LOCK.write_text(f"{digest(FREEZE)}  {FREEZE.name}\n", encoding="ascii")
    print(digest(FREEZE))


if __name__ == "__main__":
    main()
