import pandas as pd


def match_trials(
    events: pd.DataFrame,
    # log_1: pd.DataFrame,
    # log_2: pd.DataFrame,
) -> list:
    """
    S 1	"Response: button no. 1"
    S 2	"Response: button no. 2"
    S 3	"Response: button no. 3"
    S 4	"Trial from FS condition"
    S 5	"Trial from 00 condition"
    S 10	"Start of a break
    """
    trials = []
    current = None
    # events.to_dict turns the table into a list where each row is a dictionary of shape:
    #  {'onset': 428.003, 'duration': nan, 'event_type': 'S  4', 'trial_type': 'stimulus'}
    for row in events.to_dict("records"):
        if row.get("trial_type") == "stimulus":
            current = {
                "onset": row["onset"],
                "condition": easy_or_hard(row["event_type"]),
                "responses": [],
                "valid": False,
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
        print(trial)
        if trial["n_responses"] != 1:
            trial["valid"] = False
        else:
            print(trial.keys())
            trial["button_presed"] = button_pressed(trial["event_type"])
            # if button pressed is not the correct one mark invalid
            trial["rt_ms"] = trial["responses"]["onset"] - trial["onset"]
        print(trial, "this is the print statement\n")

    return trials
    # calculate response time from events.tsv
    # classify easy|hard|break|
    # calculate correct response T/F from log_1 and log_2
    # can be wrong if they are:
    # no response
    # more than one response
    # reaction time < 200 ms
    # wrong response


def clean():
    pass


def average():
    pass


def window_means():
    pass


def easy_or_hard(event_type):
    if event_type == "S  5":
        return "easy"
    elif event_type == "S  4":
        return "hard"
    else:
        raise ValueError(f"not a trial code: {event_type}")


def button_pressed(event_type):
    if event_type == "S  1":
        return "1"
    elif event_type == "S  2":
        return "2"
    elif event_type == "S  3":
        return "3"
    else:
        raise ValueError(f"not a button code: {event_type}")
