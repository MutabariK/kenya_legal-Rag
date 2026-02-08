import re
from dataclasses import dataclass

DISCLAIMER_EN = (
    "Disclaimer: I’m not a lawyer. This is general legal information, not legal advice. "
    "For urgent help or if you’re at risk, contact the relevant authorities or a qualified advocate."
)

DISCLAIMER_SW = (
    "Kanusho: Mimi si wakili. Haya ni maelezo ya jumla ya kisheria, si ushauri wa kisheria. "
    "Kwa dharura au ukiwa hatarini, wasiliana na mamlaka husika au wakili aliyehitimu."
)

@dataclass
class SafetyResult:
    allow: bool
    escalation_message: str | None = None

# Light, conservative gating (customize if you want)
HIGH_RISK_PATTERNS = [
    r"\bkill\b", r"\bsuicide\b", r"\bself[- ]harm\b",
    r"\brape\b", r"\bsexual assault\b", r"\bdomestic violence\b",
]

def safety_check(user_text: str) -> SafetyResult:
    t = (user_text or "").lower()
    for pat in HIGH_RISK_PATTERNS:
        if re.search(pat, t):
            return SafetyResult(
                allow=False,
                escalation_message=(
                    "If this is an emergency or someone is in immediate danger, contact your local emergency services immediately."
                ),
            )
    return SafetyResult(allow=True)

def disclaimer(lang: str) -> str:
    return DISCLAIMER_SW if lang == "sw" else DISCLAIMER_EN
