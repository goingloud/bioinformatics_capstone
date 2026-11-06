from typing import Any

import pandas as pd

# Settings
MIN_RT_MS = 200  # faster responses are anticipations, not reactions (PEARL-Neuro thesis 3.7.5.1)


def match_trials(
    events: pd.DataFrame,
    log_1: pd.DataFrame,
    log_2: pd.DataFrame,
) -> list[dict[str, Any]]:
    """
    S 1	"Response: button no. 1"
    S 2	"Response: button no. 2"
    S 3	"Response: button no. 3"
    S 4	"Trial from FS condition"
    S 5	"Trial from 00 condition"
    S 10	"Start of a break
    """
    trials: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    # events.to_dict turns the table into a list where each row is a dictionary of shape:
    #  {'onset': 428.003, 'duration': nan, 'event_type': 'S  4', 'trial_type': 'stimulus'}
    for row in events.to_dict("records"):
        if row.get("trial_type") == "stimulus":
            current = {
                "onset": row["onset"],
                "condition": easy_or_hard(row["event_type"]),
                "responses": [],
            }
            trials.append(current)
        elif (row["trial_type"] == "response") and (current is not None):
            current["responses"].append(row)

    # now a second loop over trials that works out
    # -number of responses 0, 1, or more only 1 is valid
    # -button which button was pressed "S 1 == 1" etc
    # -rt_ms reaction time in milliseconds
    for trial in trials:
        trial["n_responses"] = len(trial["responses"])
        if trial["n_responses"] == 1:
            trial["button_pressed"] = button_pressed(trial["responses"][0]["event_type"])
            trial["rt_ms"] = round(1000 * (trial["responses"][0]["onset"] - trial["onset"]))
        else:
            trial["rt_ms"] = None
            trial["button_pressed"] = None

    logs = pd.concat([log_1, log_2])
    digits: list[str] = []
    for log in logs.to_dict("records"):
        if log["Event Type"] == "Picture" and log["Code"].isdigit():
            digits.append(log["Code"].zfill(3))
        else:
            pass

    if len(digits) != len(trials):
        raise ValueError(
            f"logs have {len(digits)} trials but events.tsv has {len(trials)}; can't line them up"
        )
    for trial, shown in zip(trials, digits, strict=True):
        trial["digits"] = shown
        trial["response_correct"] = oddball_correct(shown, trial["button_pressed"])
        trial["invalid_reason"] = eval_valid_trial(trial)
        trial["valid"] = trial["invalid_reason"] is None

    return trials


def clean():
    pass


def average():
    pass


def window_means():
    pass


def easy_or_hard(event_type: str) -> str:
    if event_type == "S  5":
        return "easy"
    elif event_type == "S  4":
        return "hard"
    else:
        raise ValueError(f"not a trial code: {event_type}")


def button_pressed(event_type: str) -> str:
    if event_type == "S  1":
        return "1"
    elif event_type == "S  2":
        return "2"
    elif event_type == "S  3":
        return "3"
    else:
        raise ValueError(f"not a button code: {event_type}")


def oddball_correct(digits: str, key_pressed: str | None) -> bool:
    """True if key_pressed is the digit that appears only once in digits, e.g. "331" -> "1".

    key_pressed is None when there was no response, which counts as not correct.
    """
    for character in digits:
        if digits.count(character) == 1:
            return character == key_pressed
    return False  # no unique digit; shouldn't happen in MSIT


def eval_valid_trial(trial: dict[str, Any]) -> str | None:
    """Return why a trial can't be used, or None if it's valid.

    A valid trial has exactly one response, at least MIN_RT_MS after the stimulus,
    on the correct button (PEARL-Neuro thesis 3.7.5.1). The response-count checks
    come first: without exactly one response, rt_ms is None and can't be compared.
    """
    if trial["n_responses"] == 0:
        return "no response"
    if trial["n_responses"] > 1:
        return "multiple responses"
    if trial["rt_ms"] < MIN_RT_MS:
        return "too fast"
    if not trial["response_correct"]:
        return "wrong button"
    return None
