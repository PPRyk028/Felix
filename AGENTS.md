# Engineering principles

- Prioritize mathematical and numerical correctness, then conceptual simplicity,
  readable ownership, and predictable performance.
- Use right-handed Y-up coordinates, column vectors, radians, and `double`.
  Hamilton quaternions use `(w, x, y, z)` and active rotations. `a * b` applies
  `b` first. Rigid transforms map local points into world coordinates.
- Prefer fixed-size value types and free functions. Add classes or abstractions
  only for a demonstrated responsibility; avoid speculative frameworks.
- Document preconditions and handle numerical degeneracies and algorithmic
  failures explicitly. Never silently substitute a successful-looking default.
- Use dimensionally consistent, scale-aware absolute and relative tolerances.
  Do not scatter unexplained epsilon constants or repeat invariant checks.
- Do not allocate in mathematical primitives or numerical iteration loops.
- Complete every supported algorithm, including failure behavior. Future GJK/EPA,
  rigid-body, PGS, and XPBD work must have focused mathematical tests; do not
  scaffold those systems before they are requested.
- Tests must run in Release builds and return nonzero on failure.
- Follow Include What You Use (IWYU): each header must directly include the headers
  defining the types, functions, and declarations it uses. Avoid relying on
  transitive includes. Keep includes minimal and avoid unnecessary dependencies.

Preserve Git history. Never rewrite commits, delete tags, force-push, or execute destructive Git operations without explicit user authorization. Create milestone tags only when explicitly requested.

## Simplification review

After implementing and initially testing each independently testable module,
perform a separate review before declaring it complete. Apply this automatically
to every implementation task; do not interrupt implementation prematurely.

Review redundant checks, speculative abstractions, unnecessary classes/wrappers/
interfaces, indirection, duplicated or derivable state, allocation, and complicated
control flow. Classify each defensive check:

- A: numerical correctness or degeneracy handling. Preserve.
- B: public API boundary validation. Preserve.
- C: documented internal invariant. Prefer a contract or suitable assertion over
  repeated runtime validation.
- D: redundant or unjustified. Remove only when correctness is preserved.

Inspect first, then make justified changes. Do not cut checks for line count or
add abstractions unless they demonstrably reduce conceptual complexity. Rebuild,
run relevant tests, and verify unchanged mathematical behavior afterward. Report
what was simplified and why, and explain remaining necessary complexity.
