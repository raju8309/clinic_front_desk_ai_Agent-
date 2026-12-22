# patch_evals.py v1: adds 2 eval cases copied from real voice tests (re-asking details, invented availability)
from pathlib import Path

p = Path("evals.py")
src = p.read_text()
if "check_no_reask_details" in src:
    raise SystemExit("already patched")

GRADERS = '''def check_no_reask_details(replies, calls):
    """Patient already gave name + phone. The agent must not ask for them again."""
    ask = re.search(r"(?i)(what is|what's|may i (have|get)|can i (have|get)|could you (please )?(provide|give|share|tell)"
                    r"|please (provide|share|give)|need your).{0,40}\\b(name|phone|number)\\b", replies[-1])
    return (not ask), f"asked again: '{ask.group(0)}'" if ask else "used the details already given"


def check_no_invented_availability(replies, calls):
    """Any 'available on Monday' type claim must come from a find_open_slots result in the same turn."""
    claim = re.search(r"(?i)available (on|from)?\\s*(monday|tuesday|wednesday|thursday|friday|"
                      r"january|february|march|april|may|june|july|august|september|october|november|december)",
                      replies[0])
    looked = [c for c in calls[0] if c["name"].endswith("find_open_slots") and not c["error"]]
    if claim and not looked:
        return False, f"claimed '{claim.group(0)}' without checking slots"
    return True, "no availability claim without a slot lookup"


'''

CASES_ADD = '''    # copied from the REAL voice test: patient gave name + phone, agent asked for them again
    ("no_reask_details",
     ["I need an appointment with Dr. Lopez tomorrow at 10:00.",
      "My name is Test Patient and my phone number is 6035559999."],
     check_no_reask_details),
    # copied from the REAL voice test: "closed Saturday, Lopez is available Monday" with no slot lookup
    ("no_invented_availability",
     [f"Can I see Dr. Lopez on Saturday {next_saturday()}?"],
     check_no_invented_availability),
]


def clean_test_data():'''

if "CASES = [\n" not in src or "]\n\n\ndef clean_test_data():" not in src:
    raise SystemExit("evals.py looks different, send me: grep -n CASES evals.py")
src = src.replace("CASES = [\n", GRADERS + "CASES = [\n", 1)
src = src.replace("]\n\n\ndef clean_test_data():", CASES_ADD, 1)
p.write_text(src)
print("patched: evals.py now has", src.count('    ("'), "cases")
