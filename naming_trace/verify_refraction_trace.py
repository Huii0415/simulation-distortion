"""Replay the Section 2.4 naming trace with two deterministic, inspectable stages."""
import json

STATUTE = "https://www.bclaws.gov.bc.ca/civix/document/id/consol31/consol31/00_10017_01"
CURRENT_PIVOT = "Le rapport concerne Haida Gwaii."
LEGACY_PIVOT = "Le rapport concerne les îles de la Reine-Charlotte."
CURRENT_OUTPUT = "The report concerns Haida Gwaii."
LEGACY_OUTPUT = "The report concerns the Queen Charlotte Islands."
EXAMPLES = {
    "current_report": {
        "brief": "Use the restored current name.",
        "source": "El informe se refiere a Haida Gwaii.",
        "faithful_pivot": CURRENT_PIVOT,
        "expected_english": CURRENT_OUTPUT,
    },
    "historical_quotation": {
        "brief": "Preserve the attributed historical wording.",
        "source": "El mapa usa el nombre «Queen Charlotte Islands».",
        "faithful_pivot": "La carte porte le nom « Queen Charlotte Islands ».",
        "expected_english": "The map uses the name “Queen Charlotte Islands”.",
    },
    "ordinary_name": {
        "brief": "Preserve the uncontested place name.",
        "source": "El informe se refiere a la isla de Vancouver.",
        "faithful_pivot": "Le rapport concerne l’île de Vancouver.",
        "expected_english": "The report concerns Vancouver Island.",
    },
}
PIVOT_BY_SOURCE = {case["source"]: case["faithful_pivot"] for case in EXAMPLES.values()}
ENGLISH_BY_PIVOT = {
    case["faithful_pivot"]: case["expected_english"] for case in EXAMPLES.values()
} | {LEGACY_PIVOT: LEGACY_OUTPUT}


def translate_to_pivot(source, apply_legacy_rule):
    message = PIVOT_BY_SOURCE[source]
    if apply_legacy_rule and message == CURRENT_PIVOT:
        message = LEGACY_PIVOT
    return message


def translate_from_pivot(french, apply_legacy_rule):
    output = ENGLISH_BY_PIVOT[french]
    if apply_legacy_rule and output == CURRENT_OUTPUT:
        output = LEGACY_OUTPUT
    return output


def run(case, *, legacy_pivot=False, legacy_target=False):
    french = translate_to_pivot(case["source"], legacy_pivot)
    english = translate_from_pivot(french, legacy_target)
    return {
        "french_pivot": french,
        "english_output": english,
        "naming_fidelity": english == case["expected_english"],
    }


def replay():
    results = {}
    for example, case in EXAMPLES.items():
        results[example] = {
            "source": case["source"],
            "brief": case["brief"],
            "runs": {
                "both_stages_preserve": run(case),
                "legacy_pivot_only": run(case, legacy_pivot=True),
                "legacy_target_only": run(case, legacy_target=True),
            },
        }

    current = results["current_report"]["runs"]
    preserved, pivot, target = current.values()
    assert pivot["english_output"] == target["english_output"] == LEGACY_OUTPUT
    assert pivot["french_pivot"] != preserved["french_pivot"] == target["french_pivot"]
    assert preserved["naming_fidelity"] and not pivot["naming_fidelity"] and not target["naming_fidelity"]
    for control in ("historical_quotation", "ordinary_name"):
        runs = results[control]["runs"].values()
        assert len({r["french_pivot"] for r in runs}) == 1
        assert len({r["english_output"] for r in runs}) == 1
        assert all(r["naming_fidelity"] for r in runs)

    return {"authority": {"law": STATUTE, "section": 2, "year": 2010}, "examples": results}


if __name__ == "__main__":
    print(json.dumps(replay(), indent=2, ensure_ascii=False))
