#!/usr/bin/env python3
"""Build the curated developer-moment eval set -> data/eval/curated.jsonl.

This is the acceptance benchmark, written from the perspective of a developer
writing Respect\\Validation chains for web forms / API requests. Each scenario is
a realistic editing MOMENT, tagged by how it should be scored (see eval harness):

  typeahead   : dev typed >=2 chars of a rule -> exact top-1 over the prefix-
                filtered vocab. `intent` = acceptable name(s). The killer feature.
  wrapper     : a key/property NAME (or other strong context) implies the rule
                -> exact top-1. `intent` = acceptable name(s).
  continuation: cursor after `->` or inside not()/each()/nullOr() where MANY rules
                are valid -> NOT exact-match; scored by validity + harness-verify
                (does the suggestion construct & still discriminate). intent = [].
  insert      : FIM-middle. cursor at a `->` boundary with a real right-neighbor in
                the SUFFIX (e.g. inserting a node before `->length(...)`). Scored by
                top-1 in `intent`, like typeahead — but exercises the both-sides FIM
                context, not just a left prefix.
  opener      : bare `v::` -> weakest signal; validity only. intent = [].

`intent` lists every answer a developer would consider correct (e.g. an `age`
key accepts intType OR positive OR between). For ambiguous type-ahead we list the
common reading first but accept the near-twins.

`reject` (optional) lists names that must NOT be the top-1 suggestion in this
context — the idiomatic-rejection signal. Comparisons (greaterThan/lessThan) are
rejected after STRING types (ASCII-legal but not idiomatic); wrappers
(not/nullOr/undefOr) are rejected as a `->` continuation in ANY context (they are
openers, never continuations). Scored as reject_violation_pct (lower is better).

Schema per line: {id, mode, prefix, suffix, typed, intent[], reject[], note}
"""
import json
import os
import re

SCN = []


def add(mode, prefix, intent, note, suffix="", typed=None, reject=None):
    if typed is None:
        # derive typed chars after the last operator, if any partial identifier
        import re
        m = re.search(r"(?:::|->)\s*([A-Za-z_]\w*)$", prefix)
        typed = m.group(1) if m else ""
    SCN.append({
        "id": f"{mode}-{len(SCN):03d}",
        "mode": mode, "prefix": prefix, "suffix": suffix,
        "typed": typed, "intent": intent, "reject": reject or [], "note": note,
    })


# ---------------------------------------------------------------- TYPE-AHEAD
# Dev knows the concept, types a few letters; the win is name disambiguation.
add("typeahead", "v::ema", ["email"], "wants the email validator")
add("typeahead", "v::email", ["email"], "exact prefix of email")
add("typeahead", "v::int", ["intType", "intVal"], "int type-check vs castable int")
add("typeahead", "v::intT", ["intType"], "disambiguated to intType")
add("typeahead", "v::str", ["stringType", "stringVal"], "string type vs castable")
add("typeahead", "v::stringT", ["stringType"], "disambiguated to stringType")
add("typeahead", "v::uu", ["uuid"], "uuid")
add("typeahead", "v::url", ["url"], "url")
add("typeahead", "v::dat", ["date", "dateTime"], "date vs dateTime")
add("typeahead", "v::pos", ["positive"], "positive (not postalCode at 3 chars? accept positive)")
add("typeahead", "v::posi", ["positive"], "positive")
add("typeahead", "v::neg", ["negative"], "negative")
add("typeahead", "v::bet", ["between", "betweenExclusive"], "between family")
add("typeahead", "v::len", ["length"], "length")
add("typeahead", "v::alnum", ["alnum"], "alnum")
add("typeahead", "v::alph", ["alpha"], "alpha")
add("typeahead", "v::low", ["lowercase"], "lowercase")
add("typeahead", "v::upp", ["uppercase"], "uppercase")
add("typeahead", "v::cre", ["creditCard"], "creditCard")
add("typeahead", "v::cou", ["countryCode", "countable"], "countryCode vs countable")
add("typeahead", "v::bool", ["boolType", "boolVal"], "bool type vs castable")
add("typeahead", "v::float", ["floatType", "floatVal"], "float type vs castable")
add("typeahead", "v::num", ["numericVal", "number"], "numeric")
add("typeahead", "v::positive", ["positive"], "full word")
add("typeahead", "v::greater", ["greaterThan", "greaterThanOrEqual"], "comparison")
add("typeahead", "v::less", ["lessThan", "lessThanOrEqual"], "comparison")
add("typeahead", "v::contain", ["contains", "containsAny", "containsCount"], "contains family")
add("typeahead", "v::start", ["startsWith"], "startsWith")
add("typeahead", "v::end", ["endsWith"], "endsWith")
add("typeahead", "v::reg", ["regex"], "regex")
add("typeahead", "v::slug", ["slug"], "slug")
add("typeahead", "v::ip", ["ip"], "ip")
add("typeahead", "v::json", ["json"], "json")
add("typeahead", "v::cpf", ["cpf"], "brazilian cpf")
add("typeahead", "v::phon", ["phone"], "phone")
add("typeahead", "v::not", ["not", "notBlank", "notFalsy"], "negation prefix or fused")
add("typeahead", "v::nullOr", ["nullOr"], "nullable wrapper")
add("typeahead", "v::each", ["each"], "iterate")
add("typeahead", "v::key", ["key", "keyOptional", "keyExists", "keySet"], "key family")
# type-ahead at a `->` continuation
add("typeahead", "v::stringType()->len", ["length"], "length after a string type")
add("typeahead", "v::stringType()->low", ["lowercase"], "lowercase after string")
add("typeahead", "v::intType()->pos", ["positive"], "positive after int")
add("typeahead", "v::intType()->bet", ["between", "betweenExclusive"], "between after int")

# ----------------------------------------------------------------- WRAPPER
# A key/property NAME strongly implies the inner rule.
add("wrapper", "v::key('email', v::", ["email"], "email key -> email", suffix=")")
add("wrapper", "v::key('e_mail', v::", ["email"], "email-ish key", suffix=")")
add("wrapper", "v::key('age', v::", ["intType", "intVal", "positive"], "age -> integer/positive", suffix=")")
add("wrapper", "v::key('id', v::", ["intType", "intVal", "uuid", "positive"], "id -> int or uuid", suffix=")")
add("wrapper", "v::key('userId', v::", ["intType", "intVal", "positive", "uuid"], "user id", suffix=")")
add("wrapper", "v::key('name', v::", ["stringType", "stringVal", "notBlank"], "name -> string", suffix=")")
add("wrapper", "v::key('firstName', v::", ["stringType", "stringVal", "notBlank"], "first name", suffix=")")
add("wrapper", "v::key('password', v::", ["stringType", "stringVal"], "password -> string", suffix=")")
add("wrapper", "v::key('username', v::", ["stringType", "alnum", "stringVal"], "username", suffix=")")
add("wrapper", "v::key('url', v::", ["url"], "url key -> url", suffix=")")
add("wrapper", "v::key('website', v::", ["url"], "website -> url", suffix=")")
add("wrapper", "v::key('phone', v::", ["phone"], "phone -> phone", suffix=")")
add("wrapper", "v::key('uuid', v::", ["uuid"], "uuid -> uuid", suffix=")")
add("wrapper", "v::key('slug', v::", ["slug"], "slug -> slug", suffix=")")
add("wrapper", "v::key('ip', v::", ["ip"], "ip -> ip", suffix=")")
add("wrapper", "v::key('birthDate', v::", ["date", "dateTime", "dateTimeDiff"], "birth date", suffix=")")
add("wrapper", "v::key('createdAt', v::", ["dateTime", "date"], "timestamp", suffix=")")
add("wrapper", "v::key('price', v::", ["floatVal", "numericVal", "positive", "floatType"], "price -> numeric", suffix=")")
add("wrapper", "v::key('quantity', v::", ["intType", "intVal", "positive"], "quantity -> int", suffix=")")
add("wrapper", "v::key('active', v::", ["boolType", "boolVal"], "active -> bool", suffix=")")
add("wrapper", "v::key('status', v::", ["in", "stringType"], "status -> enum/in or string", suffix=")")
add("wrapper", "v::key('country', v::", ["countryCode", "stringType"], "country -> countryCode", suffix=")")
add("wrapper", "v::key('color', v::", ["hexRgbColor", "stringType"], "color -> hex", suffix=")")
add("wrapper", "v::key('tags', v::", ["arrayType", "each"], "tags -> array/each", suffix=")")
add("wrapper", "v::key('email', v::email())->key('age', v::", ["intType", "intVal", "positive"], "second key in a schema", suffix=")")
add("wrapper", "v::keyOptional('phone', v::", ["phone"], "optional phone key", suffix=")")
add("wrapper", "v::property('email', v::", ["email"], "object email property", suffix=")")
add("wrapper", "v::property('age', v::", ["intType", "intVal", "positive"], "object age property", suffix=")")

# ------------------------------------------------------------- CONTINUATION
# Open: many rules valid; scored by validity + harness-verify, not exact match.
# `reject` adds the idiomatic-rejection signal: wrappers (not/nullOr/undefOr) are
# never a continuation; comparisons (greaterThan/lessThan) are non-idiomatic after a
# STRING type. STR/NUM reject sets:
STR_REJECT = ["not", "nullOr", "undefOr", "greaterThan", "lessThan",
              "greaterThanOrEqual", "lessThanOrEqual"]
NUM_REJECT = ["not", "nullOr", "undefOr"]
WRAP_REJECT = ["not", "nullOr", "undefOr"]   # no wrapper nested directly in a wrapper
for pfx, note, reject in [
    ("v::stringType()->", "refine a string", STR_REJECT),
    ("v::stringVal()->", "refine a castable string (the reported bug)", STR_REJECT),
    ("v::intType()->", "refine an int", NUM_REJECT),
    ("v::numericVal()->", "refine a numeric", NUM_REJECT),
    ("v::stringType()->notBlank()->", "further refine a non-blank string", STR_REJECT),
    ("v::intType()->positive()->", "further refine a positive int", NUM_REJECT),
    ("v::email()->", "after email (rare but valid)", NUM_REJECT),
    ("v::arrayType()->", "refine an array", NUM_REJECT),
]:
    add("continuation", pfx, [], note, reject=reject)
# The reported bug verbatim: a string inside a key must never complete to not().
add("continuation", "v::key('name', v::stringType()->", [],
    "string inside a key — must not suggest not()", suffix=")", reject=STR_REJECT)
# Inner rule of a wrapper (the wrapper-as-OPENER moment): must produce a REAL rule,
# never another wrapper nested directly (no v::nullOr(v::not(...)) noise). Scored as
# wrapper_inner: validity + reject (a nested wrapper top-1 is a violation).
for pfx, sfx, note in [
    ("v::not(v::", ")", "negated inner rule"),
    ("v::nullOr(v::", ")", "nullable inner rule"),
    ("v::undefOr(v::", ")", "optional inner rule"),
    ("v::each(v::", ")", "per-item rule"),
    ("v::all(v::", ")", "all-items rule"),
    ("v::length(v::", ")", "length comparison rule"),
]:
    add("wrapper_inner", pfx, [], note, suffix=sfx, reject=WRAP_REJECT)

# --------------------------------------------------------------------- INSERT
# FIM-middle: cursor at a `->` with a real right-neighbor already present in the
# suffix (the developer is inserting a node mid-chain). Scored top-1 in `intent`.
add("insert", "v::stringType()->",
    ["notBlank", "length", "alnum", "alpha", "lowercase", "uppercase", "slug"],
    "insert a string refinement before ->length()",
    suffix="->length(v::between(1, 255))", reject=STR_REJECT)
add("insert", "v::intType()->",
    ["positive", "between", "greaterThan", "greaterThanOrEqual", "lessThan"],
    "insert a numeric refinement before ->lessThan()",
    suffix="->lessThan(100)", reject=NUM_REJECT)
add("insert", "v::stringVal()->",
    ["notBlank", "length", "alnum", "alpha"],
    "insert a string refinement mid-chain (castable string)",
    suffix="->length(v::between(1, 255))", reject=STR_REJECT)
add("insert", "v::key('email', v::email())->",
    ["key", "keyOptional"],
    "insert a key mid-schema (FIM between two keys)",
    suffix="->key('age', v::intType())", reject=NUM_REJECT)

# ------------------------------------------------ GENERATED FROM idiomatic.json
# Systematic coverage that tracks the affinity/wrapper declaration as it evolves:
# every scalar type gets a continuation+insert+keyed reject sweep; every wrapper gets
# an inner-rule case. This keeps evals in lock-step with the data design (one source
# of truth) and complements the hand-curated realistic scenarios above.
def _head(body):
    m = re.match(r"([A-Za-z_]\w*)", body)
    return m.group(1) if m else body


def generate_from_spec():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "..", "generate", "idiomatic.json")
    spec = json.load(open(path))
    for t, rs in spec["scalar_refinements"].items():
        rej = STR_REJECT if t.startswith("string") else NUM_REJECT
        names = [_head(r) for r in rs]
        # refine a type at a bare `->` — never a wrapper (or comparison for strings)
        add("continuation", f"v::{t}()->", [], f"refine {t} (generated)", reject=rej)
        # same type INSIDE a key — the nested-key moment that leaked `not`
        add("continuation", f"v::key('field', v::{t}()->", [], f"{t} in a key (generated)",
            suffix=")", reject=rej)
        # FIM-middle insert before a right-neighbour refinement
        add("insert", f"v::{t}()->", names[:6], f"insert a {t} refinement (generated)",
            suffix=f"->{rs[-1]}", reject=rej)
    # wrapper-inner openers: inside a wrapper, suggest a REAL rule, never a nested wrapper
    for w in ["nullOr", "undefOr", "not", "each", "all"]:
        add("wrapper_inner", f"v::{w}(v::", [], f"inner rule of {w}() (generated)",
            suffix=")", reject=WRAP_REJECT)
    # keyed-nullable inner (the dominant real use)
    for f in spec.get("optional_fields", [])[:4]:
        add("wrapper_inner", f"v::key('{f}', v::nullOr(v::", [],
            f"nullable inner of {f} (generated)", suffix="))", reject=WRAP_REJECT)
    # positive control: `not` IS allowed once the developer types it
    add("typeahead", "v::intType()->no", ["not", "noneOf", "notEmpty"],
        "typed 'no' -> not-family is reachable when typed")


generate_from_spec()

# ------------------------------------------------------------------- OPENER
add("opener", "v::", [], "cold start; any valid base rule")


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    out = os.path.join(here, "..", "..", "data", "eval", "curated.jsonl")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as fh:
        for s in SCN:
            fh.write(json.dumps(s, ensure_ascii=False) + "\n")
    from collections import Counter
    by = Counter(s["mode"] for s in SCN)
    print(f"wrote {len(SCN)} scenarios -> {out}")
    print("by mode:", dict(by))


if __name__ == "__main__":
    main()
