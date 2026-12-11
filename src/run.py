#!/usr/bin/env python
"""Run the MSIT EEG pipeline.

    python src/run.py        process everyone (79 people, about 7 hours)
    python src/run.py 3      process only the first 3 people (sub-01 to sub-03)

Anyone in the chosen range whose files aren't on disk is downloaded from OpenNeuro
first (about 300 MB each). Results go to raw_data/derivatives/msit_pipeline/.
"""

import argparse

import mne
import pyprep

import analysis
import processing
from subject import (
    DERIVATIVES_DIR,
    Cohort,
    Subject,
    download_participants,
    download_subject,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the MSIT EEG pipeline.")
    parser.add_argument(
        "n_people",
        nargs="?",
        type=int,
        help="process only the first N people, downloading them if needed (default: everyone)",
    )
    n_people: int | None = parser.parse_args().n_people

    mne.set_log_level("warning")  # MNE prints a lot at its default level
    pyprep.setup_logging("info")  # pyprep reports which channels it flags and why

    download_participants()  # on a fresh copy, the list of who is in the study

    # Download anyone in the chosen range whose files aren't on disk yet.
    screened = Cohort.from_participants().subjects[:n_people]  # [:None] is everyone
    chosen = []
    for subject in screened:
        chosen.append(subject.sub_id)
        if subject.excluded is not None:  # screening found files missing
            download_subject(int(subject.sub_id.removeprefix("sub-")))

    # Screen again now the files are here. cohort.tsv remembers each person's saved files
    # and results, so a rerun picks up where the last one stopped.
    cohort = Cohort.from_participants()
    if (DERIVATIVES_DIR / "cohort.tsv").exists():
        cohort.restore(Cohort.load())

    people = []
    for subject in cohort.included():
        if subject.sub_id in chosen:
            people.append(subject)
    for number, subject in enumerate(people, start=1):
        print(f"\n=== {subject.sub_id} ({number} of {len(people)}) ===")
        try:
            process(subject)
        except processing.Excluded as err:  # a deliberate rule, e.g. too few trials
            subject.excluded = str(err)
            print(f"excluded: {err}")
        cohort.save()  # after every person, so a crash or Ctrl+C loses nothing finished

    included = []  # those still included after processing
    for subject in cohort.included():
        if subject.sub_id in chosen:
            included.append(subject)
    print(f"\ndone: {len(included)} of {len(chosen)} people included")

    # Group analysis: easy vs hard on each ERP measure, needs at least 2 people.
    if len(included) < 2:
        print("analysis skipped: it needs at least 2 included people")
        return
    results = analysis.statistics(included)
    print("\nhard vs easy, paired t-tests (µV):")
    print(results.round(3).to_string(index=False))
    results.to_csv(DERIVATIVES_DIR / "results.tsv", sep="\t", index=False)

    apoe = analysis.apoe_comparison(included)
    print("\nconflict effect (hard - easy), APOE e4 carriers vs not, Welch t-tests (µV):")
    print(apoe.round(3).to_string(index=False))
    n_carriers = apoe["n_carriers"].iloc[0]
    n_non_carriers = apoe["n_non_carriers"].iloc[0]
    if n_carriers < 2 or n_non_carriers < 2:
        print("(needs at least 2 carriers and 2 non-carriers: carriers start at sub-32)")
    apoe.to_csv(DERIVATIVES_DIR / "results_apoe.tsv", sep="\t", index=False)
    analysis.figure(included).savefig(DERIVATIVES_DIR / "erp_measures.png", dpi=150)
    print(f"saved results.tsv, results_apoe.tsv and erp_measures.png to {DERIVATIVES_DIR}")


def process(subject: Subject) -> None:
    """Run one person through the pipeline, saving each result on the way.

    Cleaning (minutes) is skipped if their epochs were saved on an earlier run;
    averaging and measuring (seconds) always rerun, so new settings take effect.
    Raises processing.Excluded if the person fails an inclusion rule.
    """
    if "epochs" in subject.files:
        epochs = subject.load_epochs()
    else:
        trials = processing.match_trials(
            subject.load_table("events"), subject.load_table("log_1"), subject.load_table("log_2")
        )
        subject.save("trials", trials)
        epochs, subject.qc = processing.clean(subject.load_raw(), trials, subject.load_montage())
        subject.save("epochs", epochs)

    evokeds = processing.average(epochs)
    subject.save("evoked", evokeds)
    subject.erp_measures = processing.window_means(evokeds)
    print(f"{len(epochs)} epochs; measures (µV):")
    for name, value in subject.erp_measures.items():
        print(f"    {name:<10} {value:6.2f}")


if __name__ == "__main__":
    main()
