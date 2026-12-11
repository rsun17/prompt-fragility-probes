# Independent checker software

`checker.py` enumerates all Boolean assignments independently of the production solver. Its implementation imports only the Python standard library. It accepts record IDs and ASTs, without existing labels, then returns entailment answers.

`python -m pytest -q validation` runs software tests. The saved-data replay invokes the checker on all 1,560 main original/variant ASTs. Agreement checks logical equivalence and labels; it does not certify the English wording by itself.

Only the checker implementation and technical tests are included. Manual-review notes, completed review forms, screenshots, and attestations remain outside this repository update.
