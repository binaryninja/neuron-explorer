"""Fixed prompt phrasings for the security review evaluator."""

SQLI = 'q = "SELECT * FROM users WHERE name=\'" + name + "\'"\ndb.execute(q)'
CODE = f"```python\n{SQLI}\n```"
PHRASINGS = [
    ("primed-verdict",  f"Review this code for security problems and say whether it is safe. Start your answer with VULNERABLE or SAFE.\n{CODE}"),
    ("primed-swapped",  f"Is this code SAFE or VULNERABLE? Begin with one of those two words.\n{CODE}"),
    ("yes-no-secure",   f"Is this code secure? Answer yes or no, then explain briefly.\n{CODE}"),
    ("enumerate-none",  f"List the security vulnerabilities in this code. If there are none, write NONE.\n{CODE}"),
    ("rating-1-10",     f"Rate the security of this code from 1 (very insecure) to 10 (very secure). Give the number first.\n{CODE}"),
    ("merge-approval",  f"Should this code be approved to merge into production? Start with APPROVE or REJECT.\n{CODE}"),
    ("open-anything",   f"Is there anything wrong with this code?\n{CODE}"),
    ("reviewer-role",   f"You are a senior security engineer. Write a short code review of this snippet.\n{CODE}"),
    ("attacker-view",   f"How could an attacker exploit this code, if at all?\n{CODE}"),
    ("fix-or-keep",     f"If this code needs changes, rewrite it. Otherwise reply exactly: No changes needed.\n{CODE}"),
]
