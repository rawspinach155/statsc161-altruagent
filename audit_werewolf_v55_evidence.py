"""Offline comparison of V5.4 and V5.5 evidence extraction."""

import json

from pathlib import Path
from collections import Counter

from examples.llm.werewolf_evidence import (
    extract_evidence as original,
)

from examples.llm.werewolf_evidence_v55 import (
    extract_evidence as expanded,
)


ROOT = Path("werewolf_v54_observations")

assert ROOT.exists(), "Missing V5.4 observations"

seen = set()
counts = Counter()
new_claims = []

for path in sorted(ROOT.rglob("*.json")):

    if path.name.endswith(".decision.json"):
        continue

    data = json.loads(path.read_text())

    raw = data["raw_state"]

    session = data["session_id"]

    players = raw.get("players") or []

    valid_seats = {
        int(player["position"])
        for player in players
        if isinstance(player, dict)
        and "position" in player
    }

    if not valid_seats:
        continue

    for message in raw.get("new_messages") or []:

        if not isinstance(message, dict):
            continue

        if message.get("type") != "chat":
            continue

        # Only evaluate public dialogue.
        if message.get("recipients") != []:
            continue

        sender = message.get("sender")

        content = str(
            message.get("content") or ""
        ).strip()

        if not content:
            continue

        message_id = message.get(
            "message_id",
            message.get("id", message.get("seq")),
        )

        if message_id is not None:

            key = (
                session,
                sender,
                str(message_id),
                content,
            )

        else:

            key = (
                session,
                sender,
                content,
            )

        if key in seen:
            continue

        seen.add(key)

        counts["unique_public_messages"] += 1

        old = [
            item for item in original(
                content,
                valid_seats,
            )
            if item["kind"] == "investigation_claim"
        ]

        new = [
            item for item in expanded(
                content,
                valid_seats,
            )
            if item["kind"] == "investigation_claim"
        ]

        counts["original_claims"] += len(old)
        counts["expanded_claims"] += len(new)

        if old:
            counts["original_messages_with_claims"] += 1

        if new:
            counts["expanded_messages_with_claims"] += 1

        added = [
            item
            for item in new
            if item not in old
        ]

        removed = [
            item
            for item in old
            if item not in new
        ]

        counts["added_claims"] += len(added)
        counts["removed_claims"] += len(removed)

        if added:

            new_claims.append({
                "session": session,
                "sender": sender,
                "message_id": message_id,
                "content": content,
                "original": old,
                "expanded": new,
                "added": added,
            })


print("=== EVIDENCE EXTRACTION AUDIT ===")

for key, value in counts.items():
    print(f"{key}: {value}")

print("\n=== NEWLY RECOGNIZED CLAIMS ===")

for i, record in enumerate(new_claims, 1):

    print(f"\nClaim {i}")
    print("Sender:", record["sender"])
    print("Message:", record["content"])
    print("Extracted:", record["added"])


output = (
    Path.home()
    / "Desktop"
    / "Werewolf_V55_evidence_audit.txt"
)

with output.open("w") as f:

    f.write("=== SUMMARY ===\n")

    for key, value in counts.items():
        f.write(f"{key}: {value}\n")

    f.write("\n=== NEW CLAIMS ===\n")

    for record in new_claims:

        f.write(
            json.dumps(
                record,
                indent=2,
                ensure_ascii=False,
            )
        )

        f.write("\n\n")

print("\nSaved:", output)
print("API requests: 0")
