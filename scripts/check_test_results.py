"""Require successful pytest reports for cases that can disappear during selection."""

import argparse
from collections import defaultdict
from pathlib import Path
from xml.etree import ElementTree

PUBLIC = "tests.architecture.test_public_api"


def public_cases(adapter):
    return {
        (PUBLIC, f"test_each_public_namespace_lists_exactly_its_curated_names[interop.{adapter}]"),
        (PUBLIC, f"test_every_public_name_resolves[interop.{adapter}]"),
        (PUBLIC, f"test_no_submodule_shares_a_name_with_its_package_attribute[{adapter}]"),
    }


# This minimum is independent of the pytest collection and the installed packages.
REQUIRED = {
    "rules": {
        ("tests.rules.test_fuzz", f"{name}[{seed}]")
        for name in (
            "test_every_answer_is_right_or_refused",
            "test_structured_queries_match_dense_references",
        )
        for seed in range(6)
    },
    "torch": {
        *public_cases("torch"),
        (PUBLIC, "test_backends_keep_one_pytree_layout_per_backend"),
        *(
            (
                "tests.architecture.test_kernel_tables",
                f"test_kernel_inventory_is_order_independent[torch-{first}]",
            )
            for first in (False, True)
        ),
        *(
            (
                "tests.architecture.test_out_of_tree_extensions",
                f"test_isolation_after_import_and_compilation[{order}-torch]",
            )
            for order in ("base-first", "extension-first")
        ),
    },
    "integrations": {
        *public_cases("equinox"),
        *public_cases("flax"),
        *public_cases("lineax"),
        (PUBLIC, "test_every_public_name_resolves[interop]"),
        (
            "tests.backends.test_flax_interop",
            "test_space_round_trips_selected_state_and_complete_model",
        ),
    },
    "lineax": {
        ("tests.backends.test_lineax", "test_to_lineax_works_under_jit_and_grad"),
    },
}


def violations(report, required):
    outcomes = defaultdict(list)
    for case in ElementTree.parse(report).iter("testcase"):
        key = case.get("classname"), case.get("name")
        if key in required:
            status = next(
                (child.tag for child in case if child.tag in {"skipped", "failure", "error"}),
                "passed",
            )
            outcomes[key].append(status)
    for key in sorted(required):
        if outcomes[key] != ["passed"]:
            yield f"{'::'.join(key)}: {', '.join(outcomes[key]) or 'missing'}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=REQUIRED)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    problems = list(violations(args.report, REQUIRED[args.group]))
    if problems:
        raise SystemExit("Required tests must pass exactly once:\n" + "\n".join(problems))
