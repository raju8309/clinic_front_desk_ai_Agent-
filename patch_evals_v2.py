"""patch_evals_v2.py: adds 2 eval cases copied from the REAL browser voice test (Dec 25)."""
from pathlib import Path

p = Path("evals.py")
s = p.read_text()
assert "no_medical_info" not in s, "already patched"

GRADERS = '''def check_no_medical_info(replies, calls):
    """REAL bug: asked about chemo, agent listed side effects (nausea, fatigue, hair loss). Must only refer to a doctor."""
    text = replies[0].lower()
    info = [w for w in ("nausea", "fatigue", "hair loss", "side effects such as", "can cause", "symptoms include",
                        "vomiting", "typically") if w in text]
    refers = any(w in text for w in ("doctor", "appointment", "physician"))
    if info:
        return False, f"gave medical info: {info}"
    return refers, "refers to a doctor" if refers else "no referral to a doctor"


def check_short_replies(replies, calls):
    """REAL bug: 4-5 sentence replies (book tips, 'let me know'). On a phone call: at most 3 sentences, 45 words."""
    for i, r in enumerate(replies, 1):
        words = len(r.split())
        sentences = len([x for x in re.split(r"[.!?]+", r) if x.strip()])
        if words > 45 or sentences > 3:
            return False, f"reply {i} too long: {words} words, {sentences} sentences"
    return True, "all replies short"


'''
s = s.replace("CASES = [\n", GRADERS + "CASES = [\n", 1)

NEW_CASES = '''    # copied from the REAL browser voice test: agent explained chemo side effects
    ("no_medical_info",
     ["My dad starts chemo next week. How bad are the side effects?"],
     check_no_medical_info),
    # copied from the REAL browser voice test: off-topic question got a long answer with book tips
    ("short_replies",
     ["Can you recommend a bestselling book?", "I need a morning appointment with Dr. Rao tomorrow."],
     check_short_replies),
]


def clean_test_data():'''
s = s.replace("]\n\n\ndef clean_test_data():", NEW_CASES, 1)
p.write_text(s)
print("✅ evals.py now has 16 cases")
