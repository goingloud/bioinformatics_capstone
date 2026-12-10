from typing import Any

import mne
import pandas as pd
from autoreject import AutoReject, RejectLog
from mne_icalabel import label_components
from pyprep import NoisyChannels

# Settings
MIN_RT_MS = 200  # faster responses are anticipations, not reactions (PEARL-Neuro thesis)

SFREQ = 250.0  # resample to this first; ERPs are slow, and everything after runs ~4x faster
LINE_FREQS = [50.0, 100.0]  # Polish mains and its harmonic below the new Nyquist (125 Hz)
ERP_L_FREQ, ERP_H_FREQ = 0.1, 40.0  # band for the ERP data (thesis used 0.1-40 Hz)
ICA_L_FREQ, ICA_H_FREQ = 1.0, 100.0  # band for the copy ICA is fitted on (what ICLabel expects)
ICA_N_COMPONENTS = 30
ICLABEL_REMOVE = ["eye blink", "muscle artifact", "heart beat", "line noise", "channel noise"]
# Only remove a component when ICLabel is at least this sure of its label; below it the
# component likely still carries brain signal (0.9 is the best pipeline in Delorme 2023).
ICLABEL_MIN_PROBABILITY = 0.9
TMIN, TMAX = -0.2, 1.2  # epoch window in seconds (thesis)
BASELINE = (-0.2, 0.0)
# Trial labels written by annotate(); "/" makes them tags, so epochs["easy"] or
# epochs["valid"] each select every matching label.
EVENT_ID = {"easy/valid": 1, "hard/valid": 2, "easy/invalid": 3, "hard/invalid": 4}
CONDITIONS = ("easy", "hard")  # the tags shared by those labels; averaged and measured separately

# ERP measures: mean voltage over a group of channels and a time window (seconds).
# Windows and centre electrodes are the thesis's (Dzianok 2023: N2 at Cz, P3 and LSP at
# Pz). Each centre is widened to it and its 6 nearest neighbours (20-29 mm away), which
# averages out noise and any one interpolated channel. Use ["Cz"] / ["Pz"] to match the
# thesis exactly.
CZ_ROI = ["Cz", "FCC1h", "FCC2h", "CCP1h", "CCP2h", "C1", "C2"]
PZ_ROI = ["Pz", "CPP1h", "CPP2h", "PPO1h", "PPO2h", "P1", "P2"]
MEASURES = {
    "n2": (CZ_ROI, 0.200, 0.400),  # conflict detection
    "p3": (PZ_ROI, 0.400, 0.700),  # stimulus evaluation
    "lsp": (PZ_ROI, 0.800, 0.900),  # late sustained potential
}

# Breaks: a gap between stimuli longer than BREAK_GAP_S is marked "BAD_break", leaving
# room around the neighbouring trials so no epoch overlaps it (must exceed TMAX and -TMIN).
BREAK_GAP_S = 10.0  # normal gaps reach ~9 s (1 s digits + up to 8.14 s blank); breaks are longer
BREAK_AFTER_TRIAL_S = 2.0  # break starts this long after the previous stimulus
BREAK_BEFORE_TRIAL_S = 1.0  # and ends this long before the next one

MIN_TRIALS = 30  # per condition; fewer and the person is excluded
RANDOM_STATE = 466171092  # RANSAC, ICA and autoreject are random; fixed = identical reruns


# Event codes in events.tsv (from task-msit_events.json). Note the padding spaces.
#   "S  1", "S  2", "S  3"  button 1, 2 or 3 pressed
#   "S  4"                  hard trial (FS: flanker + Simon interference)
#   "S  5"                  easy trial (00: control)
#   "S 10"                  start of a break; has no trial_type, so it's ignored

# Columns of the table match_trials() returns, in order.
TRIAL_COLUMNS = [
    "trial",  # 1-166, in the order shown
    "onset",  # stimulus time in seconds from the start of the EEG recording
    "condition",  # "easy" or "hard"
    "digits",  # the three digits shown, e.g. "331"
    "button_pressed",  # "1", "2" or "3"; empty if not exactly one response
    "n_responses",  # how many buttons were pressed before the next stimulus
    "rt_ms",  # reaction time in milliseconds; empty if not exactly one response
    "response_correct",  # True if the odd digit's button was pressed
    "valid",  # True if the trial passes every rule in eval_valid_trial()
    "invalid_reason",  # why it failed, e.g. "wrong button"; empty if valid
]


def match_trials(
    events: pd.DataFrame,
    log_1: pd.DataFrame,
    log_2: pd.DataFrame,
) -> pd.DataFrame:
    """Turn a person's event markers and task logs into one row per trial.

    events comes from events.tsv (stimulus and response times on the EEG clock);
    log_1 and log_2 are the two task-block logs (the digits shown). The two sources
    are lined up by trial order, raising Excluded if their trial counts differ.
    Columns are listed in TRIAL_COLUMNS.
    """
    # 1. Group the events into trials: each stimulus owns every response that
    #    comes after it, up to the next stimulus.
    trials: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    for row in events.to_dict("records"):
        if row["trial_type"] == "stimulus":
            current = {
                "trial": len(trials) + 1,
                "onset": row["onset"],
                "condition": easy_or_hard(row["event_type"]),
                "responses": [],
            }
            trials.append(current)
        elif row["trial_type"] == "response" and current is not None:
            current["responses"].append(row)

    # 2. Work out the response facts. Button and reaction time only make sense
    #    when there was exactly one response.
    for trial in trials:
        trial["n_responses"] = len(trial["responses"])
        if trial["n_responses"] == 1:
            response = trial["responses"][0]
            trial["button_pressed"] = button_pressed(response["event_type"])
            trial["rt_ms"] = round(1000 * (response["onset"] - trial["onset"]))
        else:
            trial["button_pressed"] = None
            trial["rt_ms"] = None

    # 3. Get the digits shown on each trial from the logs. Trial screens are the
    #    "Picture" rows with a numeric code ("INT" and "break" screens aren't trials),
    #    and zfill(3) restores the leading zeros the log dropped ("20" -> "020").
    logs = pd.concat([log_1, log_2])  # block 1 then block 2, the order they were run
    digits: list[str] = []
    for row in logs.to_dict("records"):
        if row["Event Type"] == "Picture" and row["Code"].isdigit():
            digits.append(row["Code"].zfill(3))

    # 4. Pair each trial with its digits by order, then score and judge it.
    if len(digits) != len(trials):
        raise Excluded(
            f"logs have {len(digits)} trials but events.tsv has {len(trials)}; can't line them up"
        )
    for trial, shown in zip(trials, digits, strict=True):
        trial["digits"] = shown
        trial["response_correct"] = oddball_correct(shown, trial["button_pressed"])
        trial["invalid_reason"] = eval_valid_trial(trial)
        trial["valid"] = trial["invalid_reason"] is None

    # 5. Build the table. Listing the columns drops the raw "responses" lists and
    #    fixes the column order; "Int64" keeps reaction times as whole numbers even
    #    though some are missing (plain int columns can't hold an empty value).
    table = pd.DataFrame(trials, columns=TRIAL_COLUMNS)
    table["rt_ms"] = table["rt_ms"].astype("Int64")
    return table


class Excluded(Exception):
    """A person fails one of the study's inclusion rules (e.g. too few clean trials).

    Raised for deliberate exclusions only, so the cohort loop can record the reason and
    move on, while real bugs (KeyError, a typo) still stop the run.
    """


def clean(
    raw: mne.io.BaseRaw,
    trials: pd.DataFrame,
    montage: mne.channels.DigMontage,
) -> tuple[mne.Epochs, dict[str, int]]:
    """Clean one person's recording and return epochs around the valid trials.

    montage is the person's scanned electrode positions (subject.load_montage()).
    Also returns quality-control counts for the methods section (see Subject.qc).
    Raises Excluded if either condition ends up with fewer than MIN_TRIALS epochs.
    notebooks/demo.ipynb runs these same steps one at a time, with figures.
    """
    bad_channels = preprocess(raw, trials, montage)
    ica, _ = fit_ica(raw)
    apply_ica(raw, ica)
    epochs = make_epochs(raw, trials)
    n_valid = len(epochs)
    epochs, _ = reject_bad_epochs(epochs)

    qc = quality_counts(bad_channels, ica, n_valid, epochs)
    for condition in CONDITIONS:
        n = qc[f"n_epochs_{condition}"]
        if n < MIN_TRIALS:
            raise Excluded(f"only {n} {condition} epochs left after cleaning (need {MIN_TRIALS})")
    return epochs, qc


def quality_counts(
    bad_channels: list[str], ica: mne.preprocessing.ICA, n_valid: int, epochs: mne.Epochs
) -> dict[str, int]:
    """How much each cleaning step changed: the numbers a methods section reports."""
    counts = {
        "n_bad_channels": len(bad_channels),
        "n_ica_removed": len(ica.exclude),
        "n_epochs_valid": n_valid,
        "n_epochs_rejected": n_valid - len(epochs),
    }
    for condition in CONDITIONS:  # n_epochs_easy, n_epochs_hard
        counts[f"n_epochs_{condition}"] = len(epochs[condition])
    return counts


def preprocess(
    raw: mne.io.BaseRaw, trials: pd.DataFrame, montage: mne.channels.DigMontage
) -> list[str]:
    """Resample, annotate, re-reference and repair broken channels (edits raw).

    Returns the names of the channels that were found bad and interpolated.
    """
    # 1. Downsample to SFREQ. MNE low-passes below the new Nyquist (125 Hz) first,
    #    so nothing aliases. Trial onsets are in seconds, so they still line up.
    raw.resample(SFREQ)

    # 2. Label every trial and mark the breaks.
    annotate(raw, trials)

    # 3. Restore FCz, the recording reference, and switch to an average reference.
    #    FCz is added as a flat channel; averaging gives it its real signal. This has to
    #    happen before the bad-channel checks, which would flag a flat FCz as broken.
    mne.add_reference_channels(raw, "FCz", copy=False)
    raw.set_montage(montage)  # the scanned positions include FCz
    raw.set_eeg_reference("average")

    # 4. Remove line noise, then find and repair broken channels (see find_bad_channels()).
    #    Interpolating rebuilds each bad channel from its neighbours; the average reference
    #    is then redone, because the first one (step 3) included the bad channels.
    raw.notch_filter(LINE_FREQS)  # pyright: ignore[reportArgumentType] (MNE hint omits lists)
    bad_channels = find_bad_channels(raw)
    print(f"Bad channels, interpolated: {bad_channels}")
    raw.info["bads"] = bad_channels
    raw.interpolate_bads()
    raw.set_eeg_reference("average")
    return bad_channels


def fit_ica(raw: mne.io.BaseRaw) -> tuple[mne.preprocessing.ICA, mne.io.BaseRaw]:
    """Fit ICA and mark the artifact components ICLabel is sure about (raw is not changed).

    ICA is fitted on a 1-100 Hz copy, the band ICLabel was trained on. Components
    labelled as one of ICLABEL_REMOVE with at least ICLABEL_MIN_PROBABILITY are put in
    ica.exclude. Also returns that filtered copy with the breaks cut out, which is what
    ICLabel classified and what the ICA plots should be drawn from.
    """
    raw_ica = raw.copy().filter(l_freq=ICA_L_FREQ, h_freq=ICA_H_FREQ)

    ica = mne.preprocessing.ICA(
        n_components=ICA_N_COMPONENTS,
        method="infomax",
        fit_params=dict(extended=True),
        max_iter="auto",
        random_state=RANDOM_STATE,
    )
    ica.fit(raw_ica)  # skips the BAD_break spans by default

    # ICLabel reads the whole recording, breaks included (blinks, movement), which skews
    # its features towards artifact. Hand it a copy with the BAD_break spans cut out.
    task_data = raw_ica.get_data(reject_by_annotation="omit")
    # get_data only returns a tuple with return_times=True, which isn't used here
    raw_ica_task = mne.io.RawArray(task_data, raw_ica.info)  # pyright: ignore[reportArgumentType]
    result = label_components(raw_ica_task, ica, method="iclabel")
    labels = result["labels"]  # label per component e.g., eye blink
    probabilities = result["y_pred_proba"]  # how sure ICLabel is of each label (0-1)

    exclude = []
    removed_labels = []
    for index, label in enumerate(labels):
        if label in ICLABEL_REMOVE and probabilities[index] >= ICLABEL_MIN_PROBABILITY:
            exclude.append(index)
            removed_labels.append(label)
    ica.exclude = exclude
    print(f"ICA removing {len(exclude)} of {ica.n_components_}: {removed_labels}")
    return ica, raw_ica_task


def apply_ica(raw: mne.io.BaseRaw, ica: mne.preprocessing.ICA) -> None:
    """Filter raw to the ERP band, then remove the components in ica.exclude (edits raw)."""
    raw.filter(l_freq=ERP_L_FREQ, h_freq=ERP_H_FREQ)
    ica.apply(raw)


def make_epochs(raw: mne.io.BaseRaw, trials: pd.DataFrame) -> mne.Epochs:
    """Cut raw into baseline-corrected epochs around the valid trials, with trials as metadata."""
    # MNE's hint says str, but a dict is the documented way to pick event codes
    events, event_id = mne.events_from_annotations(raw, event_id=EVENT_ID)  # pyright: ignore[reportArgumentType]
    assert len(events) == len(trials), f"{len(events)} events vs {len(trials)} trials"

    epochs = mne.Epochs(
        raw,
        events,
        event_id=event_id,
        tmin=TMIN,
        tmax=TMAX,
        baseline=BASELINE,
        # attaches one row of trials table to each epoch so if an epoch is dropped its row
        # goes with it; lets me do things like select epochs['condition == "hard"']
        metadata=trials.reset_index(drop=True),
        reject_by_annotation=True,  # drop any epoch that overlaps a BAD_break span
        preload=True,  # put the data in memory for autoreject
    )
    return epochs["valid"]  # keeps both easy/valid and hard/valid


def reject_bad_epochs(epochs: mne.Epochs) -> tuple[mne.Epochs, RejectLog]:
    """Repair or drop the remaining noisy epochs with autoreject.

    Also returns autoreject's log of which channels it interpolated or rejected per epoch.
    """
    ar = AutoReject(random_state=RANDOM_STATE, n_jobs=-1)
    metadata_before = epochs.metadata  # only the metadata is needed, not a copy of the data
    assert metadata_before is not None  # make_epochs() always attaches the trials table
    epochs, reject_log = ar.fit_transform(epochs, return_log=True)

    dropped = metadata_before.loc[reject_log.bad_epochs, "condition"].value_counts()
    n_dropped, n_total = reject_log.bad_epochs.sum(), len(reject_log.bad_epochs)
    print(f"autoreject dropped {n_dropped} of {n_total}: {dict(dropped)}")
    return epochs, reject_log


def find_bad_channels(raw: mne.io.BaseRaw) -> list[str]:
    """Find broken channels with pyprep, using the same kinds of check as the thesis.

    The thesis used EEGLAB's clean_rawdata: flat signal, poor correlation with other
    channels, and line noise. The pyprep equivalents are run here. pyprep's deviation
    (overall amplitude) and PSD (band power) checks are left out on purpose: blinks make
    the frontal channels large and slow, so those checks flag healthy frontal channels.
    RANSAC handles blinks correctly, since neighbouring channels share them.
    BAD_ spans (the breaks) are ignored.
    """
    noisy = NoisyChannels(raw, random_state=RANDOM_STATE, reject_by_annotation="omit")
    noisy.find_bad_by_nan_flat()  # dead channels: flat or missing signal
    noisy.find_bad_by_correlation()  # out of step with the others (also catches dropouts)
    noisy.find_bad_by_hfnoise()  # unusually much high-frequency noise
    noisy.find_bad_by_SNR()  # both of the above at once; needs them run first
    noisy.find_bad_by_ransac()  # can't be predicted from its neighbours' signals
    bad_channels = []
    for name in noisy.get_bads():
        bad_channels.append(str(name))  # pyprep gives numpy strings
    return bad_channels


def annotate(raw: mne.io.BaseRaw, trials: pd.DataFrame) -> None:
    """Label each trial on the recording and mark the breaks as bad spans (edits raw).

    Each stimulus marker becomes "<condition>/<valid|invalid>", e.g. "hard/valid",
    replacing mne-bids' plain "stimulus". The "response" markers are kept. Stretches
    with no trials (before the first, after the last, and any gap over BREAK_GAP_S)
    become "BAD_break", which the bad-channel checks, ICA and plots know to skip.
    """
    # Annotation times count from orig_time, so shift by the recording's first sample
    # (0 for this dataset, but this keeps it correct in general).
    orig_time = raw.annotations.orig_time
    if orig_time is not None:
        offset = raw.first_time
    else:
        offset = 0.0
    onsets = list(trials["onset"])
    recording_end = raw.times[-1]

    # Trial labels
    trial_onsets = []
    for onset in onsets:
        trial_onsets.append(onset + offset)
    trial_labels = []
    for row in trials.to_dict("records"):
        if row["valid"]:
            validity = "valid"
        else:
            validity = "invalid"
        trial_labels.append(f"{row['condition']}/{validity}")
    trial_annotations = mne.Annotations(
        onset=trial_onsets,
        duration=0.0,
        description=trial_labels,
        orig_time=orig_time,
    )

    # Breaks: from the start to the first trial, every long gap, and the last trial to the end
    spans = [(0.0, onsets[0] - BREAK_BEFORE_TRIAL_S)]
    for previous, following in zip(onsets[:-1], onsets[1:], strict=True):
        if following - previous > BREAK_GAP_S:
            spans.append((previous + BREAK_AFTER_TRIAL_S, following - BREAK_BEFORE_TRIAL_S))
    spans.append((onsets[-1] + BREAK_AFTER_TRIAL_S, recording_end))

    break_onsets = []
    break_durations = []
    for start, end in spans:
        if end > start:  # skip a span that has no length (e.g. a trial right at the start)
            break_onsets.append(start + offset)
            break_durations.append(end - start)
    break_annotations = mne.Annotations(
        onset=break_onsets,
        duration=break_durations,
        description="BAD_break",
        orig_time=orig_time,
    )

    # Keep mne-bids' response markers; the trial labels replace its "stimulus" markers.
    # (Copy and delete the rest rather than index)

    responses = raw.annotations.copy()
    not_responses = []
    for index, description in enumerate(responses.description):
        if description != "response":
            not_responses.append(index)
    responses.delete(not_responses)

    raw.set_annotations(responses + trial_annotations + break_annotations)


def average(epochs: mne.BaseEpochs) -> list[mne.Evoked]:
    """Average each condition's epochs into one ERP, labelled by its comment ("easy", "hard")."""
    evokeds = []
    for condition in CONDITIONS:
        evoked = epochs[condition].average()
        if not isinstance(evoked, mne.Evoked):  # a list only with by_event_type=True
            raise TypeError(f"expected one Evoked for {condition}, got {type(evoked).__name__}")
        evoked.comment = condition
        evokeds.append(evoked)
    return evokeds


def window_means(evokeds: list[mne.Evoked]) -> dict[str, float]:
    """Mean voltage (µV) of each MEASURES window, per condition, e.g. {"p3_easy": 4.6, ...}.

    Each value averages over the measure's channels and time window. Keys combine the
    measure and the Evoked's comment, which become the erp_ columns in cohort.tsv.
    """
    erp_measures: dict[str, float] = {}
    for evoked in evokeds:
        for measure, (channels, tmin, tmax) in MEASURES.items():
            # MNE's hint leaves out a list of channel names, which its docs allow
            data = evoked.get_data(picks=channels, tmin=tmin, tmax=tmax)  # pyright: ignore[reportArgumentType]
            erp_measures[f"{measure}_{evoked.comment}"] = float(data.mean() * 1e6)  # V -> µV
    return erp_measures


def easy_or_hard(event_type: str) -> str:
    """Condition of a stimulus code: "S  5" is easy, "S  4" is hard."""
    if event_type == "S  5":
        return "easy"
    elif event_type == "S  4":
        return "hard"
    else:
        raise ValueError(f"not a trial code: {event_type}")


def button_pressed(event_type: str) -> str:
    """Button of a response code: "S  1" -> "1", and so on."""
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
    on the correct button (PEARL-Neuro thesis). The response-count checks
    come first: without one response, rt_ms is None and can't be compared.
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
