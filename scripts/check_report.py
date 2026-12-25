"""
Compare a draft report with the correct findings and print the flags.

    python scripts/check_report.py "draft text" "correct findings"
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.facts import compare, extract_facts


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    flags = compare(extract_facts(sys.argv[1]), extract_facts(sys.argv[2]))
    for flag in flags:
        print(f"[{flag.kind}] {flag.feature}: report says '{flag.report}', source says '{flag.source}'")
    if not flags:
        print("No flags raised.")
    print("A medical professional must review this report and make the final decision.")


if __name__ == "__main__":
    main()
